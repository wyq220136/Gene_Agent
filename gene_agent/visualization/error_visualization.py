"""统一错误索引到 Viser 的只读接线；重绘永远不冒充现场相机。"""
from __future__ import annotations

import json
from pathlib import Path

from gene_agent.feedback.failure_archive import read_json, read_reference, write_json
from gene_agent.feedback.failure_contract import raw_motion_result


def normalized_viewer_failures(root, known):
    root = Path(root)
    rows = list(known)
    by_source = {row.get("plan_ref"): row for row in rows}
    index = read_json(root / "failure_index.json")
    for error in index.get("errors", []):
        if error.get("failure_owner") not in {"curobo_ik", "curobo_trajectory", "collision_postcheck"}:
            continue
        reference = error.get("result_ref") or error.get("source_ref")
        original = read_reference(root, reference) or {}
        raw = raw_motion_result(original)
        ik = raw.get("ik_diagnostic") or ((raw.get("failure_evidence") or {}).get("goal") or {}).get("ik") or {}
        selected = next((s for s in ik.get("seeds", []) if s.get("index") == ik.get("selected_seed_index")), {})
        phase_snapshot = {}
        context = read_reference(root, error.get('request_ref')) or {}
        context_snapshot = context.get('snapshot') or context.get('collision_snapshot') or {}
        if error.get('snapshot_sha256') and context_snapshot.get('snapshot_sha256') == error['snapshot_sha256']:
            phase_snapshot = context_snapshot
        if reference:
            candidate_path = (root / str(reference).split('#', 1)[0]).parent / 'collision/collision_snapshot.json'
            if candidate_path.resolve().is_relative_to(root.resolve()):
                candidate_snapshot = read_json(candidate_path)
                if (error.get('snapshot_sha256') and
                        candidate_snapshot.get('snapshot_sha256') == error['snapshot_sha256']):
                    phase_snapshot = candidate_snapshot
        row = by_source.get(reference)
        values = {
            "error_id": error["error_id"], "phase_id": error.get("native_phase") or error.get("phase") or "unknown",
            "plan_ref": reference, "result_ref": reference or "failure_index.json",
            "target_tcp_pose_world": error.get("target_world_tcp"),
            "start_joint_names": error.get("start_joint_names"),
            "start_joint_positions_rad": error.get("start_joint_positions_rad"),
            "summary": {**error.get("summary", {}), "conclusion": error.get("summary", {}).get("conclusion") or error.get("raw_failure", {}).get("message")},
            "selected_fk_tcp_pose_world": selected.get("fk_tcp_pose_world"),
            "selected_joint_positions_rad": selected.get("joint_positions_rad"),
            "target_kinematics": raw.get("target_kinematics"),
            "stage_snapshot_sha256": error.get("snapshot_sha256"),
            "qpos_snapshot": phase_snapshot.get("qpos_snapshot"),
            "terminal": error.get("terminal"), "normalized_error": error, "raw_motion_result": raw,
            "missing_evidence": [] if raw else ["仅有轻量请求索引；未保存完整 IK 种子/碰撞诊断"],
        }
        if row is not None:
            row.update({k: v for k, v in values.items() if v is not None})
        else:
            rows.append(values)
    return rows


def link_viser_capture(root, record, image_path):
    """截图确实存在后再关联 error_id；不改写原始操作/规划报告。"""
    root, image_path = Path(root).resolve(), Path(image_path).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    path = root / "failure_index.json"
    index = read_json(path)
    error_id = record.get("error_id")
    if not error_id or not index:
        return
    reference = str(image_path.relative_to(root)) if image_path.is_relative_to(root) else str(image_path)
    for row in index.get("errors", []):
        if row["error_id"] == error_id:
            visual = row["visualization"]
            artifact = {"ref": reference, "metadata_ref": str(Path(reference).with_suffix(".json")),
                        "source": "viser_reconstruction", "camera_view": record.get("camera_view"),
                        "claim": "保存状态的 Viser 重绘；不是现场照片或真实执行视频"}
            visual.setdefault("artifacts", []).append(artifact)
            visual["status"] = "available"
    index.setdefault("visualization", {})["status"] = "available"
    write_json(path, index)
