"""仿真策略的现场规划适配；预测只用于筛选，不作为已执行或夹持证据。"""
from __future__ import annotations
from .macro_planning import approved_plan
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import mujoco
import numpy as np
from gene_agent.feedback.runtime_timing import timed_runtime_call
from gene_agent.motion.model import (CollisionPolicy, JointState, MotionOperation,
    MotionRequest, PoseTarget)
from gene_agent.realworld.planning import prepare_plan_only_context, trajectory_end_state
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.tasks.policies.microwave_task.operations.transfer_scene import (
    FrozenGeometry, InsufficientRetreatClearance,
    raise_retreat_for_released_pad_clearance, released_ceiling_clearance_snapshot)

ROOT = Path(__file__).resolve().parents[3]
RETREAT_FRACTIONS = (0., .25, .5, .75)

def strategy_settings():
    return json.loads((ROOT / "data/task_1/realworld/operation_strategy.json").read_text())

def write_report(path, value):
    from gene_agent.realworld.reporting import save_optional_json
    save_optional_json(path, value, allow_nan=False)

def frozen_geometry(scene):
    """仅把已感知/SDK记录装入几何模型；绝不调用 mj_step。"""
    model = mujoco.MjModel.from_xml_path(str(scene["scene_xml_path"]))
    data = mujoco.MjData(model)
    qpos = np.asarray(scene["snapshot"]["qpos_snapshot"], dtype=float)
    if qpos.shape != (model.nq,) or not np.isfinite(qpos).all():
        raise ValueError("当前观测 qpos 与冻结场景不一致")
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    return FrozenGeometry(model, data, scene["robot_metadata"])

def predicted_scene(scene, frozen, output):
    """显式标记松爪预测，不允许作为任何真机成功证据。"""
    from gene_agent.motion.curobo.scene import export_collision_scene
    data, robot = frozen.data, frozen.robot_metadata
    group = scene["snapshot"]["active_group"]
    snapshot = export_collision_scene(frozen.model, data, robot, group, Path(output))
    snapshot["qpos_snapshot"] = data.qpos.tolist()
    source = dict(scene["provenance"])
    source.update(state_source="microwave_plan_only",
        prediction_origin_sha256=source.get("prediction_origin_sha256",
            scene["snapshot"]["snapshot_sha256"]),
        prediction_step=int(source.get("prediction_step", 0)) + 1,
        collision_snapshot_sha256=snapshot["snapshot_sha256"],
        physics_stepped=False)
    source["joint_positions_by_group_rad"] = {
        g: [float(data.qpos[frozen.model.joint(n).qposadr[0]]) for n in names]
        for g, names in robot["joint_groups"].items()}
    source["gripper_widths_m"] = {
        g: float(sum(data.qpos[frozen.model.joint(n).qposadr[0]]
                     for n in grip["joint_names"]))
        for g, grip in robot["grippers"].items()}
    aligned = dict(source["aligned_object_poses_world"])
    bowl = np.eye(4); bowl[:3, :3] = data.body("bowl").xmat.reshape(3, 3)
    bowl[:3, 3] = data.body("bowl").xpos
    aligned["Bowl/Bowl_0"] = bowl.tolist()
    source["aligned_object_poses_world"] = aligned
    return {**scene, "snapshot": snapshot, "provenance": source}

def held_orientation(tcp_bowl):
    up_frame = np.eye(4)
    up_frame[:3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
    return {"T_tcp_frame": (np.asarray(tcp_bowl) @ up_frame).tolist(),
            "up_world": [0., 0., 1.], "non_terminal_weight": 1.}

@timed_runtime_call("planning", "aligned_strategy", name_parameter="name")
@approved_plan
def plan_stage(scene, name, target, *, planner_pool, output, seed=123,
        start=None, spheres=None, tcp_bowl=None, linear=False, hold_orientation=False, orientation=None,
        max_tilt_deg=15., preferred=None, max_attempts=1, optimizer_clearance=None,
        geometry_check=None, joint_target=None):
    """同一运动合同筛选、复核与执行；相同候选轨迹仅在当前场景复核通过后复用。"""
    from .plan_only_world import report_preview_progress
    report_preview_progress(stage=name, stage_status="planning", failure=None)
    output = Path(output); started = perf_counter()
    context = prepare_plan_only_context(scene, group="right", planner_pool=planner_pool,
        seed=seed, attachment_spheres_tool=spheres,
        path_orientation_constraint=orientation,
        optimizer_collision_activation_distance=optimizer_clearance)
    start = context["start"] if start is None else start
    operation = MotionOperation.LINEAR_TCP if linear else MotionOperation.PLAN
    request = MotionRequest(f"{name}:observed_{scene['provenance']['source_frame_number']}",
        operation, "right", start, PoseTarget("world_tcp", target),
        context["scene"], CollisionPolicy(), seed=seed, joint_target=joint_target)
    adapter = context["planner"]; raw_planner = adapter.planner
    cached = None
    if preferred is not None:
        from gene_agent.motion.curobo.runtime_bridge import CuroboRuntimeBridge
        proxy = SimpleNamespace(preferred_trajectory_by_stage={name: preferred},
            endpoint_tolerance_rad=.03, linear_tcp_stages={name} if linear else set())
        cached = CuroboRuntimeBridge._preferred_plan(proxy, name, raw_planner, {
            "joint_names": list(start.joint_names), "joint_positions_rad": list(start.positions_rad),
            "T_world_tcp": raw_planner.fk(start.joint_names, start.positions_rad)}, np.asarray(target))
    if joint_target is not None:
        normalized = adapter.plan(request)
        raw = None
    elif cached is not None and (cached["success"] or
            cached.get("preferred_trajectory_validation", {}).get("source") == "replanned_by_curobo"):
        raw = cached
    else:
        method = (raw_planner.plan_linear_tcp if linear else
                  raw_planner.plan_with_orientation if orientation else raw_planner.plan)
        options = {"hold_orientation": True} if linear and hold_orientation else {}
        raw = method(start.joint_names, start.positions_rad, np.asarray(target),
            target_frame="world_tcp", max_attempts=max_attempts, **options)
        if cached is not None:
            raw["rejected_cached_trajectory_validation"] = cached["preferred_trajectory_validation"]
    if raw is not None:
        raw["reconstructed_geometry_postcheck"] = {
            "checked": False, "source": "curobo_solver_only"}
    result = normalized if raw is None else adapter._record((request,), (adapter._convert(request, raw),))[0]
    stage = SkillStage(name, "planned" if result.success else "failed",
        request.target, request, result, {"strategy_source": "Gene_Agent_new_simulation",
        "trajectory_reused": bool(cached and cached.get("success") and
            cached.get("preferred_trajectory_validation", {}).get("source") != "replanned_by_curobo"),
        "preferred_trajectory_replanned": bool(cached and
            cached.get("preferred_trajectory_validation", {}).get("source") == "replanned_by_curobo"),
        "failure_domain": ("geometry_postcheck" if raw is not None and
            raw.get("status")=="reconstructed_geometry_rejected" else
            "curobo" if not result.success else None),
        "geometry_evidence": "prediction_not_measured_contact"})
    report = {"success": result.success, "stage": stage.to_dict(),
        "stage_collision_snapshot_sha256": scene["snapshot"]["snapshot_sha256"],
        "planner_cache_hit": context["planner_cache_hit"],
        "planning_wall_s": perf_counter()-started}
    saved = ({k:v for k,v in report.items() if k!="stage"} |
        {"stage_name": name, "target_world_tcp": np.asarray(target).tolist(),
         "failure_domain": stage.details["failure_domain"]})
    if not result.success:
        saved["stage"] = stage.to_dict()
    write_report(output / "stage.json", saved)
    report_preview_progress(stage=name, stage_status="planned" if result.success else "failed",
        failure=None if result.success else {"result": result.to_dict(),
            "target_tcp_pose_world": np.asarray(target).tolist(),
            "start_joint_names": list(start.joint_names),
            "start_joint_positions_rad": list(start.positions_rad)})
    return {**report, "stage": stage}

def plan_sequence(scene, sequence, *, planner_pool, output, seed=123, spheres=None,
                  tcp_bowl=None, max_tilt_deg=15., held=False, geometry_check=None):
    start = None; stages = {}; rows = []
    for name, target in sequence:
        row = plan_stage(scene, name, target, planner_pool=planner_pool,
            output=Path(output)/name, seed=seed, start=start, spheres=spheres,
            tcp_bowl=tcp_bowl, max_tilt_deg=max_tilt_deg,
            # 持碗 insert 允许非直线路径；撤离、抓取等阶段仍沿用各自合同。
            linear=name in {"retreat_lift", "pre_extract_2", "grasp",
                            "post_extract_1", "post_extract_2", "place", "retreat"},
            orientation=held_orientation(tcp_bowl) if held and name in {"held_turn", "preplace"} else None,
            geometry_check=geometry_check)
        stages[name] = row["stage"]; rows.append({**row, "stage": row["stage"].to_dict()})
        if not row["success"]:
            return {"success": False, "failure_stage": name, "rows": rows, "stages": stages}
        start = trajectory_end_state(row["stage"])
    return {"success": True, "rows": rows, "stages": stages}

def released_planning_geometry(frozen, end, tcp_bowl, width):
    """由原求解器终点 FK 和当前持物关系构造开爪规划状态，仅用于撤出前瞻。"""
    model = frozen.model
    data = frozen.copy_data()
    for name, value in zip(end.joint_names, end.positions_rad):
        data.qpos[model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    tcp = data.site(frozen.robot_metadata["tcp_sites"]["right"])
    tcp_pose = np.eye(4)
    tcp_pose[:3, :3] = tcp.xmat.reshape(3, 3)
    tcp_pose[:3, 3] = tcp.xpos
    bowl = tcp_pose @ tcp_bowl
    addr = model.joint("bowl_free").qposadr[0]
    data.qpos[addr:addr+3] = bowl[:3, 3]
    mujoco.mju_mat2Quat(data.qpos[addr+3:addr+7], bowl[:3, :3].flatten())
    for name in frozen.robot_metadata["grippers"]["right"]["joint_names"]:
        data.qpos[model.joint(name).qposadr[0]] = width / 2
    mujoco.mj_forward(model, data)
    return FrozenGeometry(model, data, frozen.robot_metadata)


def release_width(robot):
    from gene_agent.realworld.devices.grippers.realman.adapter import bounded_opening_width
    maximum = robot["grippers"]["right"]["width_range_m"][1]
    return bounded_opening_width(maximum, maximum)


def check_release_start(scene, *, planner_pool, seed):
    """所有外撤方向共享松爪后的同一关节状态和完整碰撞场景，只检查一次。"""
    context = prepare_plan_only_context(scene, group="right", planner_pool=planner_pool, seed=seed)
    start = context["start"]
    check = context["planner"].planner.validate_start_configuration(
        start.joint_names, start.positions_rad)
    return {**check, "snapshot_sha256": scene["snapshot"]["snapshot_sha256"],
            "start_joint_positions_rad": list(start.positions_rad)}


def preflight_released_scene(scene, margin, *, planner_pool, seed, output):
    snapshot = released_ceiling_clearance_snapshot(scene["snapshot"], margin)
    expanded = {**scene, "snapshot": snapshot, "provenance": {
        **scene["provenance"], "collision_snapshot_sha256": snapshot["snapshot_sha256"]}}
    from gene_agent.motion.curobo.scene import write_collision_snapshot
    output.mkdir(parents=True, exist_ok=True)
    write_collision_snapshot(output, snapshot)
    check = check_release_start(expanded, planner_pool=planner_pool, seed=seed)
    write_report(output/"start_check.json", check)
    return expanded, check


def invalid_retreat_start(plan):
    # 只有第一段起点是各方向共用的。后续两段起点会随方向变化。
    if plan.get("failure_stage") != "retreat_lift":
        return False
    metrics = plan["rows"][-1]["stage"]["result"].get("metrics") or {}
    return (metrics.get("failure_evidence") or {}).get("classification") == "confirmed_invalid_start"


def _screen_summary(row):
    attempts = [*row["held"], *(stage for candidate in row.get("retreat_candidates", ())
                                  for stage in candidate["result"])]
    failures = [{"name": stage["stage"]["name"], "failure": stage["stage"]["result"].get("failure")}
                for stage in attempts if not stage["success"]]
    if "rejection" in row:
        failures.append(row["rejection"])
    return {"index": row["index"], "success": row["success"], "failure_stages": failures,
            "held_stages": [{"name": stage["stage"]["name"], "success": stage["success"],
                             "duration_s": stage.get("planning_wall_s")} for stage in row["held"]],
            "release_state_source": row.get("release_state_source"),
            "retreat_candidate_count": len(row.get("retreat_candidates", ()))}


def screen_insert(scene, attachment, families, *, planner_pool, output, seed=123):
    """采纳首个持物进入与开爪撤出全序列均由 cuRobo 规划成功的候选。"""
    settings = strategy_settings(); rows = []
    frozen = frozen_geometry(scene)
    width = release_width(frozen.robot_metadata)
    from gene_agent.realworld.scene import observed_tcp_pose
    tcp_bowl = np.linalg.inv(observed_tcp_pose(scene)) @ np.asarray(
        scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    # 目标净空仅用于排序。IK 终点有误差，必须以实际轨迹末帧为准。
    ordered = sorted(enumerate(families),
                     key=lambda item: not item[1].get("clearance_policy", {}).get("feasible", True))
    for index, family in ordered:
        from .plan_only_world import report_preview_progress
        report_preview_progress(candidate_index=index, candidate_count=len(families),
                                stage=None, stage_status="screening", failure=None)
        folder = Path(output)/f"candidate_{index:03d}"
        sequence = ([("held_turn", family["held_turn"])] if "held_turn" in family else [])
        sequence += [(name, family["targets"][name]) for name in ("preplace", "insert")]
        held = plan_sequence(attachment, sequence, planner_pool=planner_pool,
            output=folder/"held", seed=seed, spheres=attachment["spheres_tool_m"],
            tcp_bowl=tcp_bowl, held=True)
        row = {"index": index, "held": held["rows"], "success": False}
        if not held["success"]:
            rows.append(row); continue
        endpoint = trajectory_end_state(held["stages"]["insert"])
        released = released_planning_geometry(frozen, endpoint, tcp_bowl, width)
        row["release_state_source"] = "insert_endpoint_fk_and_observed_attachment"
        release_scene = predicted_scene(scene, released, folder/"release_scene")
        from .insert_lookahead import stage_anchor
        release_anchor = stage_anchor(release_scene)
        release_scene, check = preflight_released_scene(
            release_scene, settings["retreat_clearance_margin_m"], planner_pool=planner_pool,
            seed=seed, output=folder/"release_clearance")
        if not check["valid"]:
            detail = check.get("collision_diagnostic", {})
            row["rejection"] = {"name": "retreat_lift", "failure": {
                "kind": "confirmed_invalid_start", "colliding_obstacles": detail.get("colliding_obstacles"),
                "evidence_ref": str(folder/"release_clearance/start_check.json")}}
            rows.append(row)
            continue
        retreat_rows = []
        for fraction in RETREAT_FRACTIONS:
            try:
                targets, evidence = raise_retreat_for_released_pad_clearance(
                    released.model, released.data, released.robot_metadata,
                    family["targets"], np.asarray(scene["provenance"]["aligned_object_poses_world"][
                        "Microwave/Microwave_0"])[:3, 1],
                    clearance_margin_m=settings["retreat_clearance_margin_m"],
                    minimum_lift_m=settings["retreat_minimum_lift_m"], outward_fraction=fraction)
            except InsufficientRetreatClearance as error:
                row["rejection"] = {"name": "retreat_lift", "failure": {
                    "kind": "insufficient_retreat_clearance", "message": str(error)}}
                break
            retreat = plan_sequence(release_scene, [(n, targets[n]) for n in
                ("retreat_lift", "retreat_1", "retreat_2")],
                planner_pool=planner_pool, output=folder/f"retreat_{fraction}", seed=seed)
            retreat_rows.append({"adjustment": evidence, "result": retreat["rows"]})
            if invalid_retreat_start(retreat):
                break
            if retreat["success"]:
                for stage in retreat["stages"].values():
                    stage.details.update(exact_screened_plan=True, screened_anchor=release_anchor)
                row.update(success=True, retreat_candidates=retreat_rows)
                rows.append(row)
                summary = [_screen_summary(r) for r in rows]
                write_report(Path(output)/"insert_sequence_screen.json",
                    {"success": True, "selected_candidate_index": index, "candidate_screen": summary})
                return {"success": True, "index": index, "family": family,
                    "held_stages": held["stages"], "retreat_targets": targets,
                    "retreat_stages": retreat["stages"],
                    "release_snapshot_sha256": release_scene["snapshot"]["snapshot_sha256"],
                    "release_snapshot_ref": folder/"release_clearance/collision_snapshot.json",
                    "retreat_evidence": evidence, "candidate_screen": summary}
        row["retreat_candidates"] = retreat_rows; rows.append(row)
    failed_stages = [s for r in rows for s in r["held"] if not s["success"]]
    failed_stages += [s for r in rows for c in r.get("retreat_candidates",())
                     for s in c["result"] if not s["success"]]
    domain = ("curobo" if any(s["stage"]["details"].get("failure_domain")=="curobo"
                             for s in failed_stages) else "geometry_postcheck")
    summary = [_screen_summary(r) for r in rows]
    write_report(Path(output)/"insert_sequence_screen.json",
        {"success": False, "failure_domain":domain, "candidate_screen":summary})
    return {"success": False, "failure_domain":domain, "candidate_screen":summary}

def without_bowl(scene, output):
    from gene_agent.tasks.policies.microwave_task.planning.extract import allow_placed_object_snapshot
    base = scene["snapshot"]
    snapshot = allow_placed_object_snapshot(base, Path(output), object_body_name="bowl")
    return {**scene, "snapshot": {**base, **snapshot}, "provenance": {
        **scene["provenance"], "collision_snapshot_sha256": snapshot["snapshot_sha256"],
        "derived_from_collision_snapshot_sha256": base["snapshot_sha256"]}}
