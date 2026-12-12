"""抓碗筛选工作量统计与严格同请求复用；不跨进程信任旧规划。"""
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from gene_agent.motion.model import motion_request_from_dict, motion_result_from_dict
from gene_agent.skills.library.pick.pregrasp_search import PregraspRequestCache


def collision_geometry_identity(snapshot):
    """精确比较规划障碍/夹爪；导出路径和活动臂的旧 qpos 不属于静态 world。"""
    scene = {}
    for kind, obstacles in snapshot["scene_model"].items():
        scene[kind] = {}
        for name, obstacle in obstacles.items():
            geometry = dict(obstacle)
            if "file_path" in geometry:
                path = Path(geometry.pop("file_path"))
                geometry["mesh_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            scene[kind][name] = geometry
    payload = {key: snapshot.get(key) for key in (
        "active_group", "world_frame", "base_from_world", "gripper_snapshot",
        "mounting_contact_policy", "static_internal_contact_pairs", "transferred_objects",
        "moving_body_names", "disabled_body_names", "scope",
    )}
    payload["scene_model"] = scene
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def selected_motion_request(row):
    """组合接近用完整合同起点，不能把平移子段的起点当成整段起点。"""
    if row.get("request") is not None:
        return motion_request_from_dict(row["request"])
    details = row.get("details") or {}
    segments = details.get("segments") or ()
    translations = [part["request"] for part in segments
                    if part.get("phase") == "approach_translate"]
    if len(translations) != 1:
        raise ValueError("组合 approach 缺少唯一的直线平移请求")
    raw = {**translations[0], "request_id": row["result"]["request_id"],
           "start": details["contract_start"], "target": details["contract_target"]}
    return motion_request_from_dict(raw)


def summarize_selection(plan):
    stages = {}
    seen = set()
    for row in plan.get("attempts", ()):
        request, result = row.get("request"), row.get("result")
        if not request or not isinstance(result, dict) or "operation" not in result:
            continue
        group = stages.setdefault(row["stage"], Counter())
        key = PregraspRequestCache.key(motion_request_from_dict(request))
        reused = bool((result.get("metrics") or {}).get("request_reuse"))
        group["requests"] += 1
        group["cache_hits"] += int(reused)
        group["backend_calls_or_batch_items"] += int(not reused)
        group["success"] += int(bool(result.get("success")))
        group["failure"] += int(not result.get("success"))
        group["repeated_exact_requests"] += int(key in seen)
        seen.add(key)
    return {"stages": {k: dict(v) for k, v in stages.items()},
            "unique_request_count": len(seen),
            "claim": "批IK计数为真实目标条目，不等于GPU调用次数；失败不是重复的证据"}


def reuse_selected_motion(selection, stage_name, request, *, identity, strict_snapshot_sha256,
                         geometry_identities=None, max_start_error_rad=0.):
    """同次运行、相同合同复用成功轨迹；起点沿用执行器已有容差。"""
    from os import getpid
    if (selection.get("reuse_process_id") != getpid()
            or not identity or selection.get("planning_reuse_identity") != identity):
        return None, {}, "planning_identity_changed_or_unavailable"
    rows = [r for r in selection.get("plan", {}).get("stages", ()) if r["name"] == stage_name]
    if len(rows) != 1 or rows[0].get("status") != "planned":
        return None, {}, "selected_stage_unavailable"
    row = rows[0]
    composition = (row.get("details") or {}) if row.get("request") is None else {}
    previous = selected_motion_request(row)
    comparable = replace(request, scene=replace(request.scene, revision=previous.scene.revision))
    # SDK 的到位反馈通常不与规划终点逐位相同。按已有发令容差比较，
    # 不修改轨迹或其规划起点；执行器仍会在发令前核对真实关节。
    start_error = None
    if request.start.joint_names == previous.start.joint_names:
        start_error = float(np.max(np.abs(np.asarray(request.start.positions_rad)
                                         - previous.start.positions_rad)))
        if start_error <= max_start_error_rad:
            comparable = replace(comparable, start=previous.start)
    saved_geometry = selection.get("stage_collision_geometry_sha256")
    geometry_matches = (saved_geometry is not None and geometry_identities is not None
                        and saved_geometry == geometry_identities)
    if saved_geometry is not None and geometry_identities is not None and not geometry_matches:
        return None, {}, "collision_geometry_changed"
    if geometry_matches:
        # 仅忽略包含旧活动臂 qpos 的快照编号，实际碰撞几何仍须一致。
        comparable = replace(comparable, scene=previous.scene)
    if PregraspRequestCache.key(previous) != PregraspRequestCache.key(comparable):
        return None, {}, "exact_request_changed"
    if (not geometry_matches and
            selection.get("stage_collision_snapshot_sha256", {}).get("pregrasp") != strict_snapshot_sha256):
        return None, {}, "strict_scene_changed"
    result = motion_result_from_dict(row["result"])
    if (not result.success or result.trajectory is None or result.goal_state is None
            or result.request_id != previous.request_id or result.operation != previous.operation):
        return None, {}, "successful_result_unavailable"
    reused = PregraspRequestCache.reuse(request, result)
    scope = ("selection_to_execution_exact_state" if start_error == 0.
             else "selection_to_execution_start_tolerance")
    reused = replace(reused, metrics={**reused.metrics, "request_reuse": {
        **reused.metrics["request_reuse"], "scope": scope,
        "observed_start_error_rad": start_error,
        "max_start_error_rad": max_start_error_rad,
        "source_scene_snapshot_sha256": previous.scene.snapshot_sha256}})
    if composition:
        # 只重绑追踪 ID 和等价场景引用；父轨迹与所有子轨迹逐点原样保留。
        segments = []
        for part in composition["segments"]:
            child = motion_request_from_dict(part["request"])
            pivot = part["phase"] == "approach_align"
            scene = (replace(child.scene, revision=request.scene.revision,
                             snapshot_sha256=strict_snapshot_sha256) if pivot else request.scene)
            current = replace(child, request_id=request.request_id + (":align" if pivot else ":translate"),
                              scene=scene)
            child_result = PregraspRequestCache.reuse(current, motion_result_from_dict(part["result"]))
            child_result = replace(child_result, metrics={**child_result.metrics,
                "scene_snapshot_sha256": scene.snapshot_sha256,
                "request_reuse": {**child_result.metrics["request_reuse"],
                    "scope": scope,
                    "source_scene_snapshot_sha256": child.scene.snapshot_sha256}})
            segments.append({**part, "request": current.to_dict(), "result": child_result.to_dict()})
        composition = {**composition, "segments": segments}
        reused = replace(reused, metrics={**reused.metrics,
            "segment_scene_sha256": [part["request"]["scene"]["snapshot_sha256"] for part in segments]})
    return reused, composition, ("exact_request_reused" if start_error == 0.
                                 else "start_tolerance_request_reused")
