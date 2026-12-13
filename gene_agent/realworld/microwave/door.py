"""现场状态适配；操作几何与规划算法复用现有 Knowledge、Skill 和 motion。"""

from __future__ import annotations

import json
import math
import traceback
from pathlib import Path
from dataclasses import replace
from typing import Callable

import numpy as np

from gene_agent.motion.curobo.session import CuroboPlannerPool
from gene_agent.motion.model import JointState, PlannerMode
from gene_agent.realworld.microwave.door_planning import (
    observed_door_sequence,
    load_planned_door_skill_stage,
    plan_observed_door_stage,
    rebase_observed_door_skill_targets,
    select_observed_door_phase_candidate,
)
from .contact_offsets import build_real_door_skill_targets as build_observed_door_skill_targets
from gene_agent.realworld.checks import has_realworld_success_evidence
from gene_agent.skills.contracts import CheckResult
from gene_agent.skills.library.door.sequence import (
    door_angle_check, door_skill_sequence,
)


def _observed_start(scene: dict) -> JointState:
    group = scene["snapshot"]["active_group"]
    names = tuple(scene["robot_metadata"]["joint_groups"][group])
    values = scene["provenance"]["joint_positions_by_group_rad"][group]
    return JointState(names, tuple(values))


def _scene_state_summary(scene: dict) -> dict:
    """只记录恢复需要的实测量；详细碰撞仍由阶段快照保存。"""
    group = scene["snapshot"]["active_group"]
    source = scene["provenance"]
    return {
        "collision_snapshot_sha256": scene["snapshot"]["snapshot_sha256"],
        "joint_state": _observed_start(scene).to_dict(),
        "gripper_width_m": float(source["gripper_widths_m"][group]),
        "door_angle_rad": float(source["door_angle_rad"]),
        "source_frame_number": source.get("source_frame_number"),
        "source_timestamp_ms": source.get("source_timestamp_ms"),
    }




def run_observed_door_skill(
    *, skill_id: str,
    observe_collision_scene: Callable[[], dict],
    make_runtime: Callable[[str], object],
    planner_pool: CuroboPlannerPool,
    output_dir: str | Path,
    config_path: str | Path,
    execute: bool = False,
    max_microwave_translation_m: float,
    max_microwave_rotation_rad: float,
    max_start_error_rad: float,
    max_gripper_width_error_m: float,
    max_door_angle_error_rad: float,
    seed: int = 123,
    planner_mode: PlannerMode | str | None = None,
    handle_grasp_force: float = 1.0,
    handle_close_width_m: float | None = None,
    select_push_handoff: bool = False,
) -> dict:
    """从现场状态运行一个门 Skill；未执行时只验证首个状态改变阶段。

    `observe_collision_scene` 必须在每次运动后提供新实测关节、夹爪和
    门角构成的同帧场景。`make_runtime` 只接受本阶段碰撞快照 hash；
    真实 SDK 连接、速度及安全阈值由调用方显式提供。把手拉门与推门
    是两个独立 Skill：调用方须在把手结束后重新观测，再生成推门目标。
    push_open按45°反馈点分两段；中点实测调整输出，末点实测交接偏差，不按名义角度拒绝流程。
    """
    limits = (max_start_error_rad, max_gripper_width_error_m,
              max_door_angle_error_rad)
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in limits):
        raise ValueError("现场起点、夹爪和门角容差必须为正有限数")
    force = float(handle_grasp_force)
    if not math.isfinite(force) or not 0. <= force <= 1.:
        raise ValueError("门把手抓取力必须在 0～1 范围内")
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    report = {"skill_id": skill_id, "execute": bool(execute),
              "success": False, "status": "not_started", "stages": rows,
              "first_failure": None,
              "claim": "现场逐阶段记录；规划或关节到达不等于物体操作成功"}

    def save() -> dict:
        (destination / "skill_result.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return report

    try:
        if skill_id != "handle_pull":
            from .operation_perception import use_operation_observations
            use_operation_observations(observe_collision_scene)
        scene = observe_collision_scene()
        initial_angle = scene["provenance"].get("door_angle_rad")
        if initial_angle is None or not math.isfinite(float(initial_angle)):
            report.update(status="unknown", first_failure={
                "code": "door_angle_unknown", "message": "缺少实际门角观测，不能生成门目标",
            })
            return save()
        targets = build_observed_door_skill_targets(
            scene, skill_id=skill_id, config_path=config_path,
            handle_close_width_m=handle_close_width_m,
        )
        if "contact_offset" in targets:
            report["contact_offset"] = targets["contact_offset"]
        nominal_push_target_rad=(targets["phases"][-1].door_angle_rad
            if skill_id == "push_open" and targets["phases"] else None)
        if skill_id == "push_open" and any(p.name.startswith("push_") for p in targets["phases"]):
            goal = targets["phases"][-1].door_angle_rad
            if initial_angle >= goal - max_door_angle_error_rad:
                refresh = scene["provenance"].get("perception_refresh") or {}
                from .door_checkpoint_control import measured_angle_handoff
                check = measured_angle_handoff(scene, nominal_rad=goal,
                    tolerance_rad=max_door_angle_error_rad,
                    predicted="Microwave/Microwave_0" in refresh.get("estimated_object_ids", ()))
                report.update(success=check.passed, status="executed" if check.passed else check.status,
                    postcondition=check.to_dict(), hardware_commands=0,
                    observed_after=_scene_state_summary(scene), door_angle_handoff=check.evidence,
                    open_angle_stop={"action":"handoff_without_more_push", "measured_angle":check.evidence})
                return save()
        if skill_id == "handle_pull" and "resolved_config" in targets:
            config = targets["resolved_config"]
            order = observed_door_sequence("open", initial_angle, config,
                                           final_tolerance_rad=max_door_angle_error_rad)
            source = scene["provenance"]
            report["initial_angle_decision"] = {
                "observed_angle_rad": initial_angle, "source_frame_number": source.get("source_frame_number"),
                "skill_sequence": list(order), "not_required": [n for n in door_skill_sequence("open") if n not in order]}
            if targets.get("not_required"):
                report.update(status="not_required", reason=targets["reason"], hardware_commands=0)
                if not order:
                    from gene_agent.realworld.checks import bind_check_to_scene
                    estimated = (source.get("state_source") == "microwave_plan_only" or
                                 "Microwave/Microwave_0" in (source.get("perception_refresh") or {}).get(
                                     "estimated_object_ids", ()))
                    check = door_angle_check(initial_angle, target_rad=math.radians(config["push_angle_deg"]),
                        tolerance_rad=max_door_angle_error_rad, source="observed_door_angle", predicted=estimated)
                    report["initial_postcondition"] = bind_check_to_scene(scene, check).to_dict()
                return save()
        # 跨门换边必须在prepare_width后的实际状态上选择正式候选，再验证完整绕行。
        # 不再用名义pre_contact的单段成功决定是否直接穿过门板。
        from gene_agent.feedback.realworld_progress import emit, emit_lazy
        emit_lazy('skill_targets', lambda:dict(skill=skill_id, config_path=targets.get('config_path'),
             config_sha256=targets.get('config_sha256'),
             phases=[dict(phase_id=p.phase_id, tcp_pose_world=p.tcp_pose_world.tolist(),
                          door_target_rad=p.door_angle_rad, operation=p.motion_kind)
                     for p in targets['phases']]))
        approval = getattr(observe_collision_scene, "approve_macro", None) if execute else None
        approved_macro = None
        consumed_push_ids = set()
        push_segment_count = 0
        index = -1
        while index + 1 < len(targets["phases"]):
            index += 1
            if targets["phases"][index].phase_id in consumed_push_ids:
                continue
            from .door_reposition import refresh_profile_reposition
            if approval is None:
                targets = refresh_profile_reposition(scene, targets, index)
            phase = targets["phases"][index]
            if approval is not None:
                from .door_macro import macro_name, plan_door_macro
                if approved_macro is None or approved_macro["macro"] != macro_name(phase):
                    label = destination.parent.name + "/" + macro_name(phase)
                    begin = getattr(approval, "begin", None)
                    if begin is not None:
                        begin(scene, label)
                    approved_macro = plan_door_macro(scene, targets, index, planner_pool=planner_pool,
                        output_dir=destination/"macro_plans"/macro_name(phase)/f"from_{index:02d}", seed=seed,
                        planner_mode=planner_mode)
                    if not approved_macro["success"]:
                        failed = getattr(approval, "failed", None)
                        if failed is not None:
                            failed(scene, label, approved_macro,
                                   samples=approved_macro.get("samples", ()))
                        report.update(status="failed", first_failure={
                            "phase_id": approved_macro["failure_phase"],
                            "code": approved_macro.get("failure_category"),
                            "message": approved_macro.get("message") or "Complete macro planning failed"})
                        return save()
                    label = destination.parent.name + "/" + approved_macro["macro"]
                    if not approval(scene, label, approved_macro["samples"]):
                        report.update(status="cancelled", first_failure={"code":"operator_rejected",
                            "phase_id":phase.phase_id,"message":"Viser macro was not approved"})
                        return save()
                    report.setdefault("macro_approvals", []).append({"macro":label,"approved":True})
                targets = approved_macro["targets"]
                phase = targets["phases"][index]
                if approved_macro.get("clearance") is not None:
                    report["retreat_clearance"] = approved_macro["clearance"]
            if skill_id == "push_open" and phase.name.startswith("push_"):
                # 只合并到当前固定检查点；下一段从检查后的现场状态重新规划。
                from .door_push_chain import prepare_push_chain
                chain_output=destination/"continuous_push"/f"segment_{push_segment_count:02d}"
                macro, chain_stage = prepare_push_chain(scene, targets, index,
                    planner_pool=planner_pool, output_dir=chain_output,
                    seed=seed, planner_mode=planner_mode, preplanned=approved_macro)
                if not macro["success"]:
                    report.update(status="failed", first_failure={
                        "phase_id":macro.get("failure_phase",phase.phase_id),
                        "code":macro.get("failure_category", "push_chain_planning_failed"),
                        "message":macro.get("message") or "整条推门轨迹未规划成功；未执行任何推门前缀"})
                    return save()
                targets=macro["targets"]
                row={"phase_id":chain_stage.name,"motion_kind":"plan","status":"started",
                    "execution_scope":"continuous_push_chain",
                    "source_phase_ids":[p.phase_id for p in macro["chain_phases"]],
                    "plan":{"success":True,"skill_stage_ref":macro["continuous_stage_ref"],
                            "stage_collision_snapshot_sha256":chain_stage.request.scene.snapshot_sha256},
                    "scene_snapshot_sha256":scene["snapshot"]["snapshot_sha256"]}
                rows.append(row);save()
                emit_lazy("phase_start",lambda:dict(phase=chain_stage.name,operation="continuous_push_chain",
                    source_phases=row["source_phase_ids"],door_target_rad=targets["phases"][-1].door_angle_rad))
                runtime=make_runtime(chain_stage.request.scene.snapshot_sha256)
                before_push_scene=scene
                execution=runtime.run_motion_stage(chain_stage,execute=execute)
                row["execution"]=execution;row["status"]=execution.get("status","failed")
                if not execution.get("success"):
                    report.update(status="failed",first_failure={"phase_id":chain_stage.name,
                        **execution.get("failure",{"code":"execution_failed","message":"连续推门执行失败"})})
                    if execute:
                        try:
                            from .operation_perception import after_door_observation_phase
                            after_door_observation_phase(observe_collision_scene,"failure")
                            row["observed_after_failure"]=_scene_state_summary(observe_collision_scene())
                        except Exception as error:
                            row["recovery_observation_error"]=f"{type(error).__name__}: {error}"
                    return save()
                if not execute:
                    report.update(status="validated_prefix",first_failure={"phase_id":chain_stage.name,
                        "code":"not_executed","message":"整条推门轨迹仅预检，未执行"})
                    return save()
                from .operation_perception import after_door_observation_phase
                last_phase=macro["chain_phases"][-1]
                set_final=getattr(observe_collision_scene,"set_door_final_phase",None)
                if set_final is not None:set_final(last_phase.phase_id)
                after_door_observation_phase(observe_collision_scene,last_phase)
                scene=observe_collision_scene()
                row["observed_after"]=_scene_state_summary(scene)
                row["door_angle_evidence_mode"]="independent_observation_after_push_segment"
                row["segment_target_rad"]=last_phase.door_angle_rad
                consumed_push_ids.update(row["source_phase_ids"])
                push_segment_count += 1
                remaining=[p for p in targets["phases"] if p.name.startswith("push_")
                           and p.phase_id not in consumed_push_ids]
                checkpoint_enabled=targets.get("resolved_config", {}).get("push_open_checkpoint_deg") is not None
                report["push_execution_mode"]=("two_segments_with_angle_feedback" if checkpoint_enabled or push_segment_count>1
                    else "plan_once_execute_once_observe_at_end")
                if remaining:
                    from gene_agent.skills.library.door.sequence import door_observation_freshness
                    old_source,new_source=before_push_scene["provenance"],scene["provenance"]
                    freshness=door_observation_freshness(
                        previous_frame=old_source.get("source_frame_number"),
                        previous_time=old_source.get("source_timestamp_ms"),
                        current_frame=new_source.get("source_frame_number"),
                        current_time=new_source.get("source_timestamp_ms"),source="push_checkpoint_frame")
                    refresh=new_source.get("perception_refresh")
                    measured=(refresh is None or "Microwave/Microwave_0" in refresh.get("refreshed_object_ids", ()))
                    row["checkpoint_freshness"]=freshness.to_dict()
                    if not freshness.passed or not measured:
                        report.update(status="failed",first_failure={"phase_id":last_phase.phase_id,
                            "code":"door_checkpoint_observation_missing","message":"固定检查点缺少新的实测门角；第二段未执行"})
                        return save()
                    from .door_checkpoint_control import remaining_push_command
                    feedback=remaining_push_command(float(old_source["door_angle_rad"]),
                        last_phase.door_angle_rad,float(new_source["door_angle_rad"]),nominal_push_target_rad)
                    row["checkpoint_feedback"]=feedback
                    report["push_checkpoint_feedback"]=feedback
                    targets=rebase_observed_door_skill_targets(targets,scene,
                        max_microwave_translation_m=max_microwave_translation_m,
                        max_microwave_rotation_rad=max_microwave_rotation_rad)
                    approved_macro=None
                    if feedback["command_delta_rad"] > 1e-9:
                        rebuilt=build_observed_door_skill_targets(scene,skill_id="push_open",
                            config_path=config_path,
                            feedback_target_deg=math.degrees(feedback["command_target_rad"]))
                        # 已经在门上接触，不重做准备/绕门；剩余弧线从实测门角重建。
                        moving=tuple(replace(p,phase_id="push_open/feedback_"+p.phase_id.split("/")[-1])
                            for p in rebuilt["phases"] if p.name.startswith("push_"))
                        targets={**rebuilt,"phases":moving}
                        consumed_push_ids.clear()
                        index=-1
                    else:
                        # 已开到或超过最终参考角，不再推；保留偏差交给后续流程。
                        consumed_push_ids.update(p.phase_id for p in remaining)
                save()
                continue
            if execute and approval is not None and skill_id == "handle_pull" and phase.name == "retreat":
                from .operation_perception import use_operation_observations
                use_operation_observations(observe_collision_scene)
            if execute and approval is None and skill_id == "handle_pull" and phase.name == "retreat":
                from .operation_perception import use_operation_observations
                use_operation_observations(observe_collision_scene)
                # 复用仿真retreat的完整位移向量，从实际SDK起点执行并保留净空余量。
                from gene_agent.realworld.scene import observed_tcp_pose
                from .door_clearance import handle_pull_retreat_pose
                release = next(item for item in targets["phases"] if item.name == "release")
                nominal_lift = float(phase.tcp_pose_world[2, 3] - release.tcp_pose_world[2, 3])
                lifted, clearance = handle_pull_retreat_pose(
                    scene, observed_tcp_pose(scene), nominal_lift_m=nominal_lift,
                    nominal_delta_world=phase.tcp_pose_world[:3, 3] - release.tcp_pose_world[:3, 3],
                    height_margin_m=float(targets.get("resolved_config", {}).get(
                        "handle_to_push_height_margin_m", .01)))
                report["retreat_clearance"] = clearance
                phase = replace(phase, tcp_pose_world=lifted)
                phases = list(targets["phases"]); phases[index] = phase
                targets = {**targets, "phases": tuple(phases),
                           "fixed_orientation_phase_ids": (phase.phase_id,)}
            row = {"phase_id": phase.phase_id, "motion_kind": phase.motion_kind,
                   "status": "started", "scene_snapshot_sha256":
                   scene["snapshot"]["snapshot_sha256"]}
            rows.append(row)
            from gene_agent.feedback.realworld_progress import emit
            emit_lazy('phase_start', lambda:dict(phase=phase.phase_id, operation=phase.motion_kind,
                 door_target_rad=phase.door_angle_rad,
                 door_state_rad=scene['provenance'].get('door_angle_rad'),
                 snapshot=scene['snapshot']['snapshot_sha256']))
            current_targets = rebase_observed_door_skill_targets(
                targets, scene,
                max_microwave_translation_m=max_microwave_translation_m,
                max_microwave_rotation_rad=max_microwave_rotation_rad,
            )
            if approved_macro is not None:
                selection = approved_macro["selection"].get(phase.phase_id)
            else:
                current_targets, selection = select_observed_door_phase_candidate(
                    scene, current_targets, phase_id=phase.phase_id,
                    planner_pool=planner_pool,
                    output_dir=destination / f"phase_{index:02d}" / "candidate_selection",
                    scene_revision=index, seed=seed, planner_mode=planner_mode,
                )
            targets = current_targets
            phase = targets["phases"][index]
            if selection is not None:
                row["knowledge_candidate_selection"] = selection
                if not selection["success"]:
                    row["status"] = "failed"
                    report.update(status="failed", first_failure={
                        "phase_id": phase.phase_id, "code": "goal_ik_no_solution",
                        "message": "当前门角的旧 Knowledge 候选 IK 均不可达",
                        "candidate_selection": selection,
                    })
                    return save()
            if execute and skill_id == "push_open" and phase.name == "pre_contact":
                from .door_wrap import execute_push_open_wrap
                scene, wrap = execute_push_open_wrap(
                    scene, current_targets, observe=observe_collision_scene,
                    make_runtime=make_runtime, planner_pool=planner_pool,
                    output_dir=destination / "handoff_wrap", seed=seed, planner_mode=planner_mode,
                    **({"preplanned": approved_macro["wrap"]} if approved_macro is not None else {}))
                row["handoff_wrap"] = wrap
                report["push_open_prepare_width_strategy"] = {
                    "selected": wrap.get("selected"), "source": "measured_compact_gripper_full_wrap"}
                if not wrap["success"]:
                    row["status"] = "failed"
                    report.update(status="failed", first_failure={
                        "phase_id": wrap.get("failure_stage", phase.phase_id),
                        "code": "door_wrap_failed", "message": "门板换边路径规划或执行未完成",
                        "evidence_ref": str(destination / "handoff_wrap")})
                    return save()
                # 保留已选定的pre_contact/contact这一对目标，只更新实测起点。
                current_targets = rebase_observed_door_skill_targets(
                    current_targets, scene,
                    max_microwave_translation_m=max_microwave_translation_m,
                    max_microwave_rotation_rad=max_microwave_rotation_rad)
                targets = current_targets
            if phase.motion_kind == "gripper":
                group = scene["snapshot"]["active_group"]
                runtime = make_runtime(scene["snapshot"]["snapshot_sha256"])
                row["execution"] = runtime.run_gripper_stage(
                    phase.phase_id, group=group,
                    target_width_m=phase.gripper_width_m,
                    planned_start=_observed_start(scene),
                    planned_start_width_m=float(
                        scene["provenance"]["gripper_widths_m"][group]
                    ),
                    max_width_error_m=max_gripper_width_error_m,
                    planned_scene_snapshot_sha256=scene["snapshot"]["snapshot_sha256"],
                    execute=execute,
                    # 抓紧把手需建立力控载荷；同所有力控夹取，完成等待窗口为20秒。
                    **({"command_mode": "grasp", "grasp_force": force,
                        "endpoint_stability_timeout_s": 20.0}
                       if skill_id == "handle_pull" and phase.name == "close" else
                       {"command_mode": "release"}
                       if skill_id == "handle_pull" and phase.name == "release" else {}),
                )
            else:
                if approved_macro is not None:
                    planned = approved_macro["plans"][phase.phase_id]
                elif execute and skill_id == "push_open" and phase.name == "pre_contact":
                    planned = wrap["precontact_plan"]
                else:
                    planned = plan_observed_door_stage(
                        scene, current_targets, phase_id=phase.phase_id,
                        planner_pool=planner_pool,
                        output_dir=destination / f"phase_{index:02d}",
                        scene_revision=index, seed=seed, planner_mode=planner_mode,
                    )
                row["plan"] = planned
                if not planned["success"]:
                    row["status"] = "failed"
                    report.update(status="failed", first_failure={
                        "phase_id": phase.phase_id, "code": planned.get("failure_category"),
                        "message": planned.get("message") or "门阶段规划失败",
                    })
                    return save()
                runtime = make_runtime(planned["stage_collision_snapshot_sha256"])
                stage = load_planned_door_skill_stage(planned.get("skill_stage", planned.get("skill_stage_ref")))
                row["execution"] = runtime.run_motion_stage(stage, execute=execute)
            execution = row["execution"]
            if not execution.get("success"):
                row["status"] = "failed"
                if execute:
                    # 真实命令可能已经执行一部分。停下后重新读现场，供人工
                    # 决定恢复起点；观测失败也保留原 SDK 错误，不自动回 home。
                    try:
                        from .operation_perception import after_door_observation_phase
                        after_door_observation_phase(observe_collision_scene, "failure")
                        row["observed_after_failure"] = _scene_state_summary(
                            observe_collision_scene()
                        )
                    except Exception as observation_error:
                        row["recovery_observation_error"] = (
                            f"{type(observation_error).__name__}: {observation_error}"
                        )
                report.update(status="failed", first_failure={
                    "phase_id": phase.phase_id,
                    **execution.get("failure", {"code": "execution_failed",
                                                "message": "阶段预检或执行失败"}),
                })
                return save()
            row["status"] = execution["status"]
            if not execute:
                # 不允许把未执行的机器人/夹爪终点当作下一阶段实际起点。
                report.update(status="validated_prefix", first_failure={
                    "phase_id": phase.phase_id, "code": "not_executed",
                    "message": "首段仅完成预检；继续规划需要先执行并重新观测",
                })
                return save()
            from .operation_perception import after_door_observation_phase
            set_final = getattr(observe_collision_scene, "set_door_final_phase", None)
            if set_final is not None:
                set_final(targets["phases"][-1].phase_id)
            after_door_observation_phase(observe_collision_scene, phase)
            scene = observe_collision_scene()
            current_source = scene["provenance"]
            reanchor = (current_source.get("microwave_root_anchor") or {}).get("contact_reanchor")
            if reanchor and reanchor.get("frame_number") == current_source.get("source_frame_number"):
                if skill_id != "handle_pull" or phase.name != "close":
                    raise ValueError("闭门平移重定位只能发生在拉门前的闭爪接触阶段")
                # 新门轴/柜体已进入碰撞场景；后续目标必须从新锚点重建，禁止复用旧目标。
                if approved_macro is None:
                    rebuilt = build_observed_door_skill_targets(
                        scene, skill_id=skill_id, config_path=config_path,
                        handle_close_width_m=handle_close_width_m)
                    if [p.phase_id for p in rebuilt["phases"]] != [p.phase_id for p in targets["phases"]]:
                        raise ValueError("Door phase contract changed")
                    targets = rebuilt
                else:
                    row["approved_macro_targets_retained"] = True
                row["contact_reanchor"] = reanchor
            row["observed_after"] = _scene_state_summary(scene)
            row["door_angle_evidence_mode"] = (
                "executed_phase_assumption" if "Microwave/Microwave_0" in
                (current_source.get("perception_refresh") or {}).get("estimated_object_ids", ())
                else "vision_or_retained_measurement")
            save()
        # 每段开始前都会检查柜体锚点，但最后一段执行后的新现场没有
        # 下一段来触发该检查。终点也必须复核，防止门角达标时柜体本身
        # 已被推走，却把这个门 Skill 误报为成功。
        try:
            final_targets = rebase_observed_door_skill_targets(
                targets, scene,
                max_microwave_translation_m=max_microwave_translation_m,
                max_microwave_rotation_rad=max_microwave_rotation_rad,
            )
        except ValueError as error:
            report.update(status="failed", first_failure={
                "phase_id": targets["phases"][-1].phase_id,
                "code": "target_anchor_changed", "message": str(error),
            })
            return save()
        report["target_rebase_final"] = final_targets["target_rebase"]
        refresh = scene["provenance"].get("perception_refresh")
        if refresh is not None and "Microwave/Microwave_0" not in refresh.get("refreshed_object_ids", ()):
            report.update(status="unknown", first_failure={
                "code": "door_final_observation_missing",
                "message": "完整门动作结束后缺少新的视觉关键帧，不能用执行角度假设判成功",
            })
            return save()
        final_angle = float(scene["provenance"]["door_angle_rad"])
        target_angle = targets["phases"][-1].door_angle_rad
        if skill_id == "handle_pull":
            # 拉门是交接阶段，25°只是名义轨迹目标。松爪后的实测角交给
            # 下一push_open重新生成目标/碰撞，不要求门仍停在25°附近。
            check = CheckResult("pass", "observed_door_angle", {
                "actual_rad": final_angle, "nominal_pull_target_rad": target_angle,
                "predicted": False, "completion_semantics": "measured_angle_handoff",
                "source_frame_number": scene["provenance"].get("source_frame_number"),
                "collision_snapshot_sha256": scene["snapshot"]["snapshot_sha256"],
            }, "拉门及撤离已执行，后续推门使用本次实测门角")
        elif skill_id == "push_open":
            from .door_checkpoint_control import measured_angle_handoff
            check=measured_angle_handoff(scene,nominal_rad=nominal_push_target_rad,
                tolerance_rad=max_door_angle_error_rad)
            report["door_angle_handoff"]=check.evidence
            report["observed_after"]=_scene_state_summary(scene)
        else:
            check = door_angle_check(
                final_angle, target_rad=target_angle,
                tolerance_rad=max_door_angle_error_rad, source="observed_door_angle",
            )
        report["postcondition"] = check.to_dict()
        report["success"] = check.passed
        report["status"] = "executed" if check.passed else "failed"
        if not check.passed:
            report["first_failure"] = {
                "code": "door_postcondition_failed", "message": check.reason,
            }
        return save()
    except Exception as error:
        report["status"] = "failed"
        report["first_failure"] = {
            "code": "stage_exception", "message": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        return save()


def _run_clearance_motion(*, scene, target, phase_id, contact_policy, make_runtime,
                          planner_pool, output_dir, seed, planner_mode, details,
                          motion_kind="linear_tcp"):
    """使用原真机运动合同执行换位段；碰撞和执行检查保持原样。"""
    from gene_agent.motion.model import CollisionPolicy, MotionOperation, MotionRequest, PoseTarget
    from gene_agent.realworld.planning import prepare_plan_only_context
    from gene_agent.skills.library.door.sequence import DoorPhase
    from gene_agent.skills.runtime.planning import SkillStage
    from gene_agent.tasks.policies.microwave_task.planning.door_scene import export_observed_door_stage_scene

    group = scene["snapshot"]["active_group"]
    phase = DoorPhase(phase_id, "task_transition", "return_default_tcp", target,
        float(scene["provenance"]["door_angle_rad"]),
        float(scene["provenance"]["gripper_widths_m"][group]), motion_kind, contact_policy)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stage_scene = export_observed_door_stage_scene(scene, phase, output_dir=output)
    mode = PlannerMode(planner_mode or PlannerMode.CUDA_GRAPH_BENCHMARK)
    context = prepare_plan_only_context(stage_scene, group=group, planner_pool=planner_pool,
                                        seed=seed, planner_mode=mode)
    request = MotionRequest(f"{phase_id}:{stage_scene['snapshot']['snapshot_sha256'][:12]}",
        MotionOperation(motion_kind), group, context["start"],
        PoseTarget("world_tcp", np.asarray(target, dtype=float)), context["scene"],
        CollisionPolicy(), seed=seed, planner_mode=mode)
    planned = context["planner"].plan(request)
    stage = SkillStage(phase_id, "planned" if planned.success else "failed",
                       request.target, request, planned, details)
    execution = (make_runtime(stage_scene["snapshot"]["snapshot_sha256"]).run_motion_stage(
        stage, execute=True) if planned.success else {})
    report = {"phase_id": phase_id, "success": bool(execution.get("success")),
              "status": execution.get("status", "failed"), "plan": stage.to_dict(),
              "execution": execution}
    if not planned.success:
        # 过渡段与普通门阶段共用失败索引，不能只留下嵌套transition报告。
        import traceback
        from gene_agent.feedback.motion_diagnostics import summarize_motion_failure
        failure = planned.failure
        raw = {**dict(planned.metrics), **dict(failure.details if failure else {}),
               "success": False, "status": None if failure is None else failure.backend_status,
               "message": None if failure is None else failure.summary}
        raw["failure_category"] = raw.get("failure_category") or (failure.kind.value if failure else "unknown")
        try:
            from .door_diagnostics import inspect_door_kinematics
            raw["target_kinematics"] = inspect_door_kinematics(stage_scene, target, raw)
        except Exception as error:
            raw["target_kinematics_error"] = {"error": f"{type(error).__name__}: {error}",
                                             "traceback": traceback.format_exc()}
        summary = summarize_motion_failure(raw, stage_scene["snapshot"]).to_dict()
        result_record = {"phase_id": phase_id, "success": False,
            "failure_category": raw.get("failure_category"), "status": raw["status"],
            "message": summary["conclusion"], "failure_summary": summary,
            "requested_tcp_pose_world": np.asarray(target).tolist(),
            "effective_tcp_pose_world": np.asarray(target).tolist(),
            "start_joint_names": list(request.start.joint_names),
            "start_joint_positions_rad": list(request.start.positions_rad),
            "source_frame_number": scene.get("provenance", {}).get("source_frame_number"),
            "stage_collision_snapshot_sha256": stage_scene["snapshot"]["snapshot_sha256"]}
        for name, payload in (("plan.json", raw), ("result.json", result_record)):
            (output/name).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                allow_nan=False, default=lambda value:value.tolist())+"\n", encoding="utf-8")
        report["failure_summary"] = summary

    (output / "transition_result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _run_handle_to_push_transition(*, observe_collision_scene, make_runtime,
                                   planner_pool, output_dir, seed, planner_mode, config_path=None,
                                   observed_scene=None):
    """备选路线：回机器人home TCP，再由推门Skill收到20mm。

    这里只编排运动；保留本轮实测门角，不添加视觉刷新或交接校验。
    home 使用当前 profile 的 FK，真机只在世界Z方向增加配置的高度余量。
    """
    from .task import _home_tcp_pose

    phase_id = "task/handle_to_push/return_default_tcp"
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        scene = observed_scene if observed_scene is not None else observe_collision_scene()
        config = ({} if config_path is None else
                  json.loads(Path(config_path).read_text(encoding="utf-8")))
        height_margin_m = float(config.get("handle_to_push_height_margin_m", .01))
        home_tcp = _home_tcp_pose(scene)
        target = home_tcp.copy()
        target[2, 3] += height_margin_m
        report = _run_clearance_motion(
            scene=scene, target=target, phase_id=phase_id,
            contact_policy="avoid_door", motion_kind="plan",
            make_runtime=make_runtime, planner_pool=planner_pool,
            output_dir=output, seed=seed, planner_mode=planner_mode,
            details={"source": "robot_home_fk", "strategy": "simulation_handle_to_push",
                     "height_margin_m": height_margin_m,
                     "home_tcp_pose_world": home_tcp.tolist()})
        report["height_margin_m"] = height_margin_m
        report["home_tcp_pose_world"] = home_tcp.tolist()
        report["target_source"] = "robot_home_fk"
        report["target_tcp_pose_world"] = target.tolist()
        if not report["success"]:
            failure = report.get("execution", {}).get("failure") or {}
            planned_failure = (report.get("plan", {}).get("result") or {}).get("failure") or {}
            report["first_failure"] = {
                "phase_id": phase_id,
                "code": failure.get("code") or planned_failure.get("kind") or "motion_planning_failed",
                "message": failure.get("message") or planned_failure.get("summary") or "拉门后回默认TCP失败"}
    except Exception as error:
        report = {"phase_id": phase_id, "success": False, "status": "failed",
                  "first_failure": {"phase_id": phase_id, "code": "task_transition_failed",
                                    "message": f"{type(error).__name__}: {error}"},
                  "traceback": traceback.format_exc()}
    (output / "transition_result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def run_observed_door_subtask(
    *, part: str,
    observe_collision_scene: Callable[[], dict],
    make_runtime: Callable[[str], object],
    planner_pool: CuroboPlannerPool,
    output_dir: str | Path,
    config_path: str | Path,
    execute: bool = False,
    max_microwave_translation_m: float,
    max_microwave_rotation_rad: float,
    max_start_error_rad: float,
    max_gripper_width_error_m: float,
    max_door_angle_error_rad: float,
    seed: int = 123,
    planner_mode: PlannerMode | str | None = None,
    handle_grasp_force: float = 1.0,
    reopen: bool = False,
) -> dict:
    """复用同一单 Skill 入口：抓把手拉门后，按新实测门角生成内侧推门。

    关门只从操作者准备或前一子任务留下的现场状态推门，不自动补跑
    开门。`execute=False` 只验证当前首段并停止；不会串联预测状态。
    """
    skill_order = door_skill_sequence(part)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    result = {
        "part": part, "execute": bool(execute), "success": False,
        "status": "not_started", "skills": rows, "first_failure": None,
        "claim": "现场门子任务；只在逐段执行及实测门角通过后报告成功",
    }

    def save() -> dict:
        (output / "door_subtask_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return result

    for skill_id in skill_order:
        skill = run_observed_door_skill(
            skill_id=skill_id,
            observe_collision_scene=observe_collision_scene,
            make_runtime=make_runtime,
            planner_pool=planner_pool,
            output_dir=output / skill_id,
            config_path=config_path,
            execute=execute,
            max_microwave_translation_m=max_microwave_translation_m,
            max_microwave_rotation_rad=max_microwave_rotation_rad,
            max_start_error_rad=max_start_error_rad,
            max_gripper_width_error_m=max_gripper_width_error_m,
            max_door_angle_error_rad=max_door_angle_error_rad,
            seed=seed, planner_mode=planner_mode,
            handle_grasp_force=handle_grasp_force,
            handle_close_width_m=(float(json.loads(Path(config_path).read_text(encoding="utf-8")).get(
                "reopen_handle_close_width_m", .010)) if reopen and skill_id == "handle_pull" else None),
            select_push_handoff=bool(execute and skill_id == "push_open"),
        )
        if skill.get("door_angle_handoff") is not None:
            result["door_angle_handoff"]=skill["door_angle_handoff"]
            result["observed_after"]=skill.get("observed_after")
        if skill.get("initial_angle_decision") is not None:
            result["initial_angle_decision"] = skill["initial_angle_decision"]
        if skill_id == "handle_pull" and skill.get("status") == "not_required":
            if skill.get("initial_postcondition") is not None:
                result["initial_postcondition"] = skill["initial_postcondition"]
                confirmed = execute and has_realworld_success_evidence(skill["initial_postcondition"])
                result.update(success=bool(confirmed), status="already_satisfied" if confirmed else "unknown")
                return save()
            continue
        if skill.get("push_open_prepare_width_strategy") is not None:
            result["push_open_prepare_width_strategy"] = skill["push_open_prepare_width_strategy"]
        if skill.get("handle_to_push_transition") is not None:
            result["handle_to_push_transition"] = skill["handle_to_push_transition"]
        rows.append({"skill_id": skill_id, "success": skill["success"],
                     "status": skill["status"],
                     "result_ref": str(output / skill_id / "skill_result.json"),
                     "postcondition": skill.get("postcondition"),
                     "door_angle_handoff": skill.get("door_angle_handoff")})
        if not skill["success"]:
            result.update(status=skill["status"], first_failure={
                "skill_id": skill_id,
                **(skill.get("first_failure") or {
                    "code": "skill_incomplete", "message": "门 Skill 尚未完成",
                }),
            })
            return save()
        if (skill.get("status") != "executed"
                or not has_realworld_success_evidence(skill.get("postcondition"))):
            # 把手后置证据未知时就停止，不能先推门，再由完整 Task 拦截。
            rows[-1].update(success=False, status="unknown")
            result.update(status="unknown", first_failure={
                "skill_id": skill_id, "code": "door_postcondition_unverified",
                "message": "门 Skill 执行或实际门角后置条件未确认",
            })
            return save()
        if execute and skill_id == "handle_pull":
            from .operation_perception import after_door_observation_phase
            after_door_observation_phase(observe_collision_scene, "post_contact")
    result.update(success=True, status="executed")
    return save()


__all__ = []
