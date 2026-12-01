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
    build_observed_door_skill_targets,
    load_planned_door_skill_stage,
    plan_observed_door_stage,
    rebase_observed_door_skill_targets,
    select_observed_door_phase_candidate,
)
from gene_agent.realworld.checks import has_realworld_success_evidence
from gene_agent.skills.contracts import CheckResult
from gene_agent.skills.library.door.sequence import (
    door_angle_check, door_observation_freshness, door_skill_sequence,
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


def _measured_end_matches_scene(
    execution: dict, scene: dict, *, max_joint_error_rad: float,
    max_width_error_m: float,
) -> str | None:
    """下一阶段只接受新现场快照中实际读到的上阶段终态。"""
    if execution["source_format"] == "realworld_motion_stage":
        actual = execution.get("measured_end")
        if actual is None:
            return "运动阶段没有实测终点"
        current = _observed_start(scene)
        if tuple(actual["joint_names"]) != current.joint_names:
            return "执行终点与新现场快照的关节顺序不同"
        error = float(np.max(np.abs(
            np.asarray(actual["positions_rad"], dtype=float)
            - np.asarray(current.positions_rad, dtype=float)
        )))
        if error > max_joint_error_rad:
            return f"新现场关节与执行终点不一致：{error:.5f} rad"
    else:
        actual_width = execution.get("measured_end_width_m")
        if actual_width is None:
            return "夹爪阶段没有实测终点开口"
    return None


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
    wrap_open_handoff: bool = False,
) -> dict:
    """从现场状态运行一个门 Skill；未执行时只验证首个状态改变阶段。

    `observe_collision_scene` 必须在每次运动后提供新实测关节、夹爪和
    门角构成的同帧场景。`make_runtime` 只接受本阶段碰撞快照 hash；
    真实 SDK 连接、速度及安全阈值由调用方显式提供。把手拉门与推门
    是两个独立 Skill：调用方须在把手结束后重新观测，再生成推门目标。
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
        scene = observe_collision_scene()
        initial_angle = scene["provenance"].get("door_angle_rad")
        if initial_angle is None or not math.isfinite(float(initial_angle)):
            report.update(status="unknown", first_failure={
                "code": "door_angle_unknown", "message": "缺少实际门角观测，不能生成门目标",
            })
            return save()
        targets = build_observed_door_skill_targets(
            scene, skill_id=skill_id, config_path=config_path,
        )
        from gene_agent.feedback.realworld_progress import emit, emit_lazy
        emit_lazy('skill_targets', lambda:dict(skill=skill_id, config_path=targets.get('config_path'),
             config_sha256=targets.get('config_sha256'),
             phases=[dict(phase_id=p.phase_id, tcp_pose_world=p.tcp_pose_world.tolist(),
                          door_target_rad=p.door_angle_rad, operation=p.motion_kind)
                     for p in targets['phases']]))
        for index in range(len(targets["phases"])):
            phase = targets["phases"][index]
            if execute and skill_id == "handle_pull" and phase.name == "retreat":
                # 先离门再上抬；不把这段放到原retreat执行结束之后。
                outward = _run_pre_lift_retreat(
                    scene=scene, handle_result=report, make_runtime=make_runtime,
                    planner_pool=planner_pool, output_dir=destination / "pre_lift_retreat",
                    seed=seed, planner_mode=planner_mode)
                report["pre_lift_retreat"] = outward
                if not outward["success"]:
                    failure = outward.get("execution", {}).get("failure") or {}
                    planned_failure = (outward.get("plan", {}).get("result") or {}).get("failure") or {}
                    report.update(status="failed", first_failure={
                        "phase_id": outward["phase_id"],
                        "code": failure.get("code") or planned_failure.get("kind") or "retreat_failed",
                        "message": failure.get("message") or planned_failure.get("summary") or "松爪后水平退让未完成",
                    })
                    return save()
                # 不触发新的视觉关键帧；只取得退让后原有SDK/FK更新。
                scene = observe_collision_scene()
                from gene_agent.realworld.scene import observed_tcp_pose
                lifted = observed_tcp_pose(scene).copy()
                release = next(item for item in targets["phases"] if item.name == "release")
                lifted[2, 3] += float(phase.tcp_pose_world[2, 3] - release.tcp_pose_world[2, 3])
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
            if execute and wrap_open_handoff and skill_id == "push_open" and phase.name == "pre_contact":
                # 只在拉门到内侧推门的交接绕过自由边，不改原内侧候选目标。
                wrap, scene = _run_open_door_wrap(
                    scene=scene, inner_target=phase.tcp_pose_world,
                    observe_collision_scene=observe_collision_scene, make_runtime=make_runtime,
                    planner_pool=planner_pool, output_dir=destination / "door_wrap",
                    seed=seed, planner_mode=planner_mode or
                        targets.get("resolved_config", {}).get("planner_mode"))
                report["door_wrap"] = wrap
                if not wrap["success"]:
                    row["status"] = "failed"
                    report.update(status="failed", first_failure=wrap["first_failure"])
                    return save()
                # 本段只换机器人起点，不交互物体；沿用本阶段已检查的锚点和候选。
                current_targets = {**targets,
                    "collision_snapshot_sha256": scene["snapshot"]["snapshot_sha256"]}
                targets = current_targets
                row["scene_snapshot_sha256"] = scene["snapshot"]["snapshot_sha256"]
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
                stage = load_planned_door_skill_stage(planned["skill_stage_ref"])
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
            previous_source = scene["provenance"]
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
                rebuilt = build_observed_door_skill_targets(
                    scene, skill_id=skill_id, config_path=config_path)
                if [p.phase_id for p in rebuilt["phases"]] != [p.phase_id for p in targets["phases"]]:
                    raise ValueError("接触后重定位改变了门Skill阶段合同")
                targets = rebuilt
                row["contact_reanchor"] = reanchor
            freshness = door_observation_freshness(
                previous_frame=previous_source.get("source_frame_number"),
                previous_time=previous_source.get("source_timestamp_ms"),
                current_frame=current_source.get("source_frame_number"),
                current_time=current_source.get("source_timestamp_ms"),
                source="observed_door_frame",
            )
            row["observation_freshness"] = freshness.to_dict()
            if not freshness.passed:
                row["status"] = "unknown"
                report.update(status="unknown", first_failure={
                    "phase_id": phase.phase_id, "code": "door_observation_stale",
                    "message": freshness.reason,
                })
                return save()
            angle_check = door_angle_check(
                current_source.get("door_angle_rad"), target_rad=phase.door_angle_rad,
                tolerance_rad=max_door_angle_error_rad, source=(
                    "executed_phase_assumption" if "Microwave/Microwave_0" in
                    (current_source.get("perception_refresh") or {}).get("estimated_object_ids", ())
                    else "observed_door_angle"),
            )
            if angle_check.status == "unknown":
                row["status"] = "unknown"
                report.update(status="unknown", postcondition=angle_check.to_dict(),
                              first_failure={"phase_id": phase.phase_id,
                                             "code": "door_angle_unknown",
                                             "message": angle_check.reason})
                return save()
            row["observed_after"] = _scene_state_summary(scene)
            row["door_angle_evidence_mode"] = (
                "executed_phase_assumption" if "Microwave/Microwave_0" in
                (current_source.get("perception_refresh") or {}).get("estimated_object_ids", ())
                else "vision_or_retained_measurement")
            discontinuity = _measured_end_matches_scene(
                execution, scene, max_joint_error_rad=max_start_error_rad,
                max_width_error_m=max_gripper_width_error_m,
            )
            if discontinuity is not None:
                row["status"] = "failed"
                report.update(status="failed", first_failure={
                    "phase_id": phase.phase_id, "code": "observed_state_discontinuity",
                    "message": discontinuity,
                })
                return save()
            if phase.name.startswith(("pull_", "swing_", "push_")):
                observed = float(scene["provenance"]["door_angle_rad"])
                error = abs(observed - phase.door_angle_rad)
                row["door_angle_error_rad"] = error
                if error > max_door_angle_error_rad:
                    row["status"] = "failed"
                    report.update(status="failed", first_failure={
                        "phase_id": phase.phase_id, "code": "door_angle_not_reached",
                        "message": (f"实测门角误差 {error:.4f} rad 超过"
                                    f" {max_door_angle_error_rad:.4f} rad"),
                    })
                    return save()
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


def _run_pre_lift_retreat(*, scene, handle_result, make_runtime,
                                planner_pool, output_dir, seed, planner_mode):
    """松爪后筛选可达的外退目标，首个规划成功即执行；不朝旧预抓取点推门。"""
    from gene_agent.realworld.scene import observed_tcp_pose
    from .door_clearance import outward_retreat_candidates, geometry_record

    candidates, geometry = outward_retreat_candidates(scene, observed_tcp_pose(scene))
    last_plan = next((row["plan"] for row in reversed(handle_result.get("stages", ()))
                      if row.get("plan")), {})
    return _run_clearance_motion(
        scene=scene, target=candidates[0]["target"], phase_id="handle_pull/08_retreat_outward",
        contact_policy="door_contact", make_runtime=make_runtime,
        planner_pool=planner_pool, output_dir=output_dir, seed=seed,
        planner_mode=planner_mode or last_plan.get("planner_mode"),
        details={"source": "post_release_before_lift", "door_geometry": geometry_record(geometry)},
        target_candidates=candidates)


def _run_clearance_motion(*, scene, target, phase_id, contact_policy, make_runtime,
                          planner_pool, output_dir, seed, planner_mode, details,
                          target_candidates=None):
    """使用原真机运动合同执行换位段；碰撞和执行检查保持原样。"""
    from gene_agent.motion.model import CollisionPolicy, MotionOperation, MotionRequest, PoseTarget
    from gene_agent.realworld.planning import prepare_plan_only_context
    from gene_agent.skills.library.door.sequence import DoorPhase
    from gene_agent.skills.runtime.planning import SkillStage
    from gene_agent.tasks.policies.microwave_task.planning.door_scene import export_observed_door_stage_scene

    group = scene["snapshot"]["active_group"]
    phase = DoorPhase(phase_id, "push_open", "retreat", target,
        float(scene["provenance"]["door_angle_rad"]),
        float(scene["provenance"]["gripper_widths_m"][group]), "linear_tcp", contact_policy)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stage_scene = export_observed_door_stage_scene(scene, phase, output_dir=output)
    mode = PlannerMode(planner_mode or PlannerMode.CUDA_GRAPH_BENCHMARK)
    context = prepare_plan_only_context(stage_scene, group=group, planner_pool=planner_pool,
                                        seed=seed, planner_mode=mode)
    candidates = target_candidates or ({"target": target},)
    attempts = []; seen = set()
    for candidate in candidates:
        matrix = np.asarray(candidate["target"], dtype=float)
        key = tuple(matrix.ravel())
        if key in seen:
            continue
        seen.add(key)
        suffix = f":candidate_{len(attempts):02d}" if target_candidates is not None else ""
        request = MotionRequest(f"{phase_id}:{stage_scene['snapshot']['snapshot_sha256'][:12]}{suffix}",
            MotionOperation.LINEAR_TCP, group, context["start"],
            PoseTarget("world_tcp", matrix), context["scene"], CollisionPolicy(),
            seed=seed, planner_mode=mode)
        planned = context["planner"].plan(request)
        attempts.append({"request_id": request.request_id, "target_tcp_world": matrix.tolist(),
            **{key: value for key, value in candidate.items() if key != "target"},
            "planning_success": bool(planned.success),
            "failure_kind": None if planned.failure is None else planned.failure.kind.value,
            "failure_summary": None if planned.failure is None else planned.failure.summary})
        # 起点失败与目标无关；执行一旦开始也不会换目标再试。
        if (planned.success or (planned.failure is not None and
                planned.failure.kind.value == "start_collision") or
                not planned.metrics.get("start_state_check", {}).get("valid", True)):
            break
    if target_candidates is not None:
        details = {**details, "candidate_index": len(attempts) - 1,
                   "selected_retreat": attempts[-1] if planned.success else None}
    stage = SkillStage(phase_id, "planned" if planned.success else "failed",
                       request.target, request, planned, details)
    execution = (make_runtime(stage_scene["snapshot"]["snapshot_sha256"]).run_motion_stage(
        stage, execute=True) if planned.success else {})
    report = {"phase_id": phase_id, "success": bool(execution.get("success")),
              "status": execution.get("status", "failed"), "plan": stage.to_dict(),
              "execution": execution}
    if target_candidates is not None:
        report.update(candidate_attempts=attempts,
                      selected_candidate_index=len(attempts)-1 if planned.success else None)
    (output / "transition_result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _run_open_door_wrap(*, scene, inner_target, observe_collision_scene, make_runtime,
                        planner_pool, output_dir, seed, planner_mode):
    """外侧绕过门的自由边后进入内侧，不穿门、不追加视觉关键帧。"""
    from gene_agent.realworld.scene import observed_tcp_pose
    from .door_clearance import door_wrap_poses, geometry_record

    waypoints, geometry = door_wrap_poses(scene, observed_tcp_pose(scene), inner_target)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    report = {"success": True, "stages": [], "first_failure": None,
              "door_geometry": geometry_record(geometry),
              "waypoints_tcp_world": [pose.tolist() for pose in waypoints],
              "inner_target_tcp_world": np.asarray(inner_target).tolist()}
    for name, target in zip(("outside_edge", "inside_edge"), waypoints):
        if np.linalg.norm(observed_tcp_pose(scene)[:3, 3] - target[:3, 3]) <= 1e-8:
            continue  # 已在该过渡点，不发零距离直线请求。
        phase_id = f"push_open/reposition_{name}"
        step = _run_clearance_motion(
            scene=scene, target=target, phase_id=phase_id, contact_policy="avoid_door",
            make_runtime=make_runtime, planner_pool=planner_pool,
            output_dir=output / name, seed=seed, planner_mode=planner_mode,
            details={"source": "handle_to_push_free_edge_wrap"})
        report["stages"].append(step)
        if not step["success"]:
            failure = step.get("execution", {}).get("failure") or {}
            planned_failure = (step.get("plan", {}).get("result") or {}).get("failure") or {}
            report.update(success=False, first_failure={
                "phase_id": phase_id,
                "code": failure.get("code") or planned_failure.get("kind") or "door_wrap_failed",
                "message": failure.get("message") or planned_failure.get("summary") or "绕门换位未完成"})
            break
        scene = observe_collision_scene()  # 原SDK/FK更新，不触发SAM3/FoundationPose。
    (output / "transition_result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report, scene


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
            wrap_open_handoff=bool(execute and skill_id == "push_open"),
        )
        rows.append({"skill_id": skill_id, "success": skill["success"],
                     "status": skill["status"],
                     "result_ref": str(output / skill_id / "skill_result.json"),
                     "postcondition": skill.get("postcondition")})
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
