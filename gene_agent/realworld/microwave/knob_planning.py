"""现场状态适配；操作几何与规划算法复用现有 Knowledge、Skill 和 motion。"""

from __future__ import annotations
from .macro_planning import approved_plan

from contextlib import contextmanager
from dataclasses import replace

import hashlib
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from gene_agent.tasks.policies.microwave_task.planning.knob import _plan_stage_with_fallback, _rotation_path_metrics, _select_legacy_grasp
from gene_agent.knowledge.geometry import load_concept, validate_pose
from gene_agent.knowledge.geometry.transforms import pose_delta as _pose_delta
from gene_agent.knowledge.grasp import generate_grasps, load_grasp_profiles
from gene_agent.knowledge.operation import AxisSpec
from gene_agent.motion.curobo.core import SynchronousPlanner
from gene_agent.motion.curobo.session import CuroboPlannerPool
from gene_agent.motion.curobo.scene import export_collision_scene
from gene_agent.motion.model import (
    CollisionPolicy,
    MotionRequest,
    PoseTarget,
    motion_request_from_dict,
)
from gene_agent.realworld.planning import prepare_plan_only_context, trajectory_end_state
from gene_agent.realworld.devices.grippers.realman.adapter import bounded_opening_width
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.skills.library.knob.planning import KnobSkillSettings, RotateKnobSkill

_ROOT = Path(__file__).resolve().parents[3]
# 真机默认沿用已在 MuJoCo 连续任务验收的 210°/10° grasp 参数；
# 原六候选 profile 与 Viser/MuJoCo 旧入口保持原文件不变，仍可显式传入。
_DEFAULT_TASK = _ROOT / "data/task_1/realworld/knob_0_task_realworld_tuned.json"
_MICROWAVE = "Microwave/Microwave_0"


def build_observed_knob_targets(
    collision_scene: dict, *, task_path: str | Path = _DEFAULT_TASK,
) -> dict:
    """复用原任务配置、Concept 与 grasp profile，不选候选或假定 IK 成功。

    现场微波炉 pose、旋钮角和机器人 qpos 来自同一观测快照。MuJoCo
    在私有数据中只求 FK 和关节限位，不推进物理；场景里的已验证资产
    是坐标系核对依据，不是视觉或真实接触成功证据。
    """
    snapshot = collision_scene["snapshot"]
    source = collision_scene["provenance"]
    if (source.get("physics_stepped") is not False
            or source.get("pose_frame_verified") is not True
            or source.get("collision_snapshot_sha256") != snapshot.get("snapshot_sha256")):
        raise ValueError("旋钮目标需要同帧现场观测及一致的碰撞快照")
    if snapshot.get("active_group") != "right":
        raise NotImplementedError("原 task_1 knob_0 当前只验收右臂")
    aligned = source.get("aligned_object_poses_world") or {}
    if _MICROWAVE not in aligned:
        raise ValueError("旋钮目标缺少已对齐资产的微波炉 pose")
    microwave_pose = validate_pose(aligned[_MICROWAVE], field_name="T_world_microwave")

    config_path = Path(task_path).resolve()
    task_bytes = config_path.read_bytes()
    task = json.loads(task_bytes)
    if (task.get("schema_version") != 1 or task.get("instance_id") != "knob_0"
            or task.get("robot_group") != "right"
            or task.get("joint_name") != "knob_0_joint"
            or task.get("site_name") != "knob_0_site"):
        raise ValueError("当前只支持旧 task_1 的 right/knob_0 配置")
    model = mujoco.MjModel.from_xml_path(str(collision_scene["scene_xml_path"]))
    qpos = np.asarray(snapshot["qpos_snapshot"], dtype=float)
    if qpos.shape != (model.nq,) or not np.isfinite(qpos).all():
        raise ValueError("旋钮现场 qpos 与资产模型不一致")
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    joint = model.joint(task["joint_name"])
    start_angle = float(qpos[joint.qposadr[0]])
    observed_angle = float(source["knob_angle_rad"])
    if not np.isfinite(observed_angle) or abs(start_angle - observed_angle) > 1e-6:
        raise ValueError("现场旋钮角与同帧关节 qpos 不一致")
    target_angle = float(task["target_angle_rad"])
    lower, upper = map(float, model.jnt_range[joint.id])
    if not lower <= start_angle <= upper or not lower <= target_angle <= upper:
        raise ValueError("旋钮实测角或目标角超出编译后关节限位")

    concept_path = (_ROOT / task["concept_path"]).resolve()
    profile_path = (_ROOT / task["grasp_profile_path"]).resolve()
    concept = load_concept(concept_path, part_name="knob_0")
    profile = load_grasp_profiles(profile_path)[task["grasp_profile_name"]]
    if config_path == _DEFAULT_TASK.resolve():
        from dataclasses import replace
        from .strategy_planning import strategy_settings
        strategy = strategy_settings()
        profile = replace(profile, parameters={**profile.parameters,
            "azimuth_rad": [math.radians(strategy["knob_azimuth_deg"])],
            "tip_x_rad": [math.radians(strategy["knob_tip_x_deg"])]})
    proposals = generate_grasps(concept.concept, microwave_pose, profile).proposals
    if not proposals:
        raise ValueError("当前旋钮 profile 未生成 grasp 候选")
    site = data.site(task["site_name"])
    site_rotation = site.xmat.reshape(3, 3)
    concept_pose = microwave_pose @ concept.concept.pose_in_object
    center_error = float(np.linalg.norm(site.xpos - concept_pose[:3, 3]))
    axis_error = float(np.arccos(np.clip(
        np.dot(site_rotation[:, 2], concept_pose[:3, 2]), -1., 1.,
    )))
    if center_error > .001 or axis_error > .01:
        raise ValueError("现场微波炉 Concept 与 knob site 坐标系不一致")
    axis_world = data.body("knob_0").xmat.reshape(3, 3) @ model.jnt_axis[joint.id]
    if float(np.dot(axis_world, site_rotation[:, 2])) < .999:
        raise ValueError("knob site +Z 与关节正方向不一致")
    axis = AxisSpec(site.xpos.copy(), axis_world, "world", "compiled_mujoco_knob_joint")
    maximum_width = float(collision_scene["robot_metadata"]["grippers"]["right"]["width_range_m"][1])
    settings = KnobSkillSettings(
        float(task["approach_distance_m"]), target_angle,
        float(task["rotation_step_rad"]), bounded_opening_width(task["open_width_m"], maximum_width),
        float(proposals[0].closing_width_m), bounded_opening_width(task["release_width_m"], maximum_width),
        tip_rotations_x_rad=tuple(dict.fromkeys(
            float(item.parameters.get("tip_x_rad", 0.)) for item in proposals
        )),
    )
    return {
        "source_collision_snapshot_sha256": snapshot["snapshot_sha256"],
        "source_frame_number": source["source_frame_number"],
        "source_timestamp_ms": source["source_timestamp_ms"],
        "microwave_pose_world": microwave_pose,
        "start_angle_rad": start_angle,
        "target_angle_rad": target_angle,
        "axis": axis,
        "settings": settings,
        "proposals": proposals,
        "concept_site_error_m": center_error,
        "concept_site_axis_error_rad": axis_error,
        "task_config_path": str(config_path),
        "task_config_sha256": hashlib.sha256(task_bytes).hexdigest(),
        "concept_sha256": hashlib.sha256(concept_path.read_bytes()).hexdigest(),
        "grasp_profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "claim": "仅生成同帧现场旋钮 Knowledge/Skill 输入；未筛 IK、规划或执行",
    }


def _derived_scene(scene: dict, snapshot: dict) -> dict:
    """改变规划碰撞层时保留同一现场观测来源，不修改实测机器人状态。"""
    return {
        **scene,
        "snapshot": snapshot,
        "provenance": {
            **scene["provenance"],
            "collision_snapshot_sha256": snapshot["snapshot_sha256"],
            "derived_from_collision_snapshot_sha256": scene["snapshot"]["snapshot_sha256"],
        },
    }


def _plan_candidate_chain(scene, selection, *, planner_pool, precision_pool, output, seed):
    """依次消费前段末帧；机械FK与指垫预期开口仅用于下段规划。"""
    from .strategy_planning import frozen_geometry, predicted_scene
    from gene_agent.tasks.policies.microwave_task.operations.transfer_scene import _set_frozen_gripper_width
    frozen = frozen_geometry(scene)
    group = scene["snapshot"]["active_group"]
    current = scene
    plans = {}
    for index, target in enumerate(selection["targets"][1:], start=1):
        if target.action == "wait":
            continue
        if target.action.startswith("gripper_"):
            width = (selection["predicted_contact_width_m"] if target.action == "gripper_grasp"
                     else target.gripper_width_m)
            _set_frozen_gripper_width(frozen.model, frozen.data, frozen.robot_metadata, group, width)
        else:
            result = _plan_knob_stage(current, selection, stage_name=target.name,
                planner_pool=planner_pool, precision_pool=precision_pool,
                output_dir=output / target.name, seed=seed, scene_revision=index)
            if not result["success"]:
                stage = result.get("stage")
                return {}, {"stage": target.name, "plan_ref": str(output / target.name),
                            "result": None if stage is None or stage.result is None else stage.result.to_dict()}
            plans[target.name] = result
            endpoint = trajectory_end_state(result["stage"])
            for name, q in zip(endpoint.joint_names, endpoint.positions_rad):
                frozen.data.qpos[frozen.model.joint(name).qposadr[0]] = q
            frozen.data.qpos[frozen.model.joint("knob_0_joint").qposadr[0]] = target.end_angle_rad
        mujoco.mj_forward(frozen.model, frozen.data)
        current = predicted_scene(scene, frozen, output / "states" / target.name)
        current["provenance"]["knob_angle_rad"] = target.end_angle_rad
    return plans, None


class _KnobCorridorPlanner(SynchronousPlanner):
    """仅在正式短弧约束失败后收紧第三个非终端平移轴。"""

    @contextmanager
    def _linear_criteria(self, non_terminal_scale=1.):
        from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
        with super()._linear_criteria(non_terminal_scale):
            self._planner.update_tool_pose_criteria({self.tcp_frame: ToolPoseCriteria(
                terminal_pose_axes_weight_factor=[1., 1., 1., 0., 0., 0.],
                non_terminal_pose_axes_weight_factor=[non_terminal_scale] * 3 + [0.] * 3,
                project_distance_to_goal=True)})
            yield


@approved_plan
def select_observed_knob_grasp(
    collision_scene: dict, *, planner_pool, output_dir: str | Path,
    task_path: str | Path | None = None, seed: int = 123,
) -> dict:
    """由开爪后的当前状态规划完整候选；保留首个成功链与各候选失败证据。"""
    kwargs = {} if task_path is None else {"task_path": task_path}
    source = build_observed_knob_targets(collision_scene, **kwargs)
    snapshot = collision_scene["snapshot"]
    group = snapshot["active_group"]
    reported_width = collision_scene["provenance"].get("gripper_widths_m", {}).get(group)
    if reported_width is None:
        raise ValueError("旋钮候选筛选缺少实测夹爪开口")
    model = mujoco.MjModel.from_xml_path(str(collision_scene["scene_xml_path"]))
    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(snapshot["qpos_snapshot"], dtype=float)
    mujoco.mj_forward(model, data)
    descriptor = collision_scene["robot_metadata"]["grippers"][group]
    actual_width = sum(float(data.qpos[model.joint(name).qposadr[0]])
                       for name in descriptor["joint_names"])
    open_width = source["settings"].open_width_m
    output = Path(output_dir).resolve()
    full = export_collision_scene(
        model, data, collision_scene["robot_metadata"], group,
        output / "collision/full_scene",
    )
    contact = export_collision_scene(model, data, collision_scene["robot_metadata"], group,
        output / "collision/contact", disabled_body_names=("knob_0",))
    from .knob_geometry import pad_contact_proposals
    cache_hit = None
    attempts, chains = [], []
    reachable = count = 0
    candidate = pregrasp = contact_width = None
    targets, plans = (), {}
    groups = (source["proposals"], pad_contact_proposals(
        model, data, collision_scene["robot_metadata"], group, source["proposals"], open_width))
    with CuroboPlannerPool(planner_factory=_KnobCorridorPlanner, max_entries=1) as precision_pool:
        for proposals in groups:
            remaining = list(proposals)
            count += len(remaining)
            while remaining:
                # 一整条候选路线可驱逐起点求解器。每次筛下一候选时重新取得同一初态的租约。
                full_context = prepare_plan_only_context(
                    _derived_scene(collision_scene, full), group=group, planner_pool=planner_pool,
                    scene_revision=0, seed=seed)
                contact_context = prepare_plan_only_context(
                    _derived_scene(collision_scene, contact), group=group, planner_pool=planner_pool,
                    scene_revision=1, seed=seed)
                cache_hit = full_context["planner_cache_hit"]
                choice, approach, rows, eligible = _select_legacy_grasp(
                    remaining, source["settings"], group=group, start=full_context["start"],
                    grasp_adapter=contact_context["planner"], full_adapter=full_context["planner"],
                    grasp_scene=contact_context["scene"], full_scene=full_context["scene"], seed=seed)
                attempts.extend(rows)
                reachable = max(reachable, eligible)
                if choice is None:
                    break
                remaining = [p for p in remaining if p.candidate_id != choice.candidate_id]
                settings = replace(source["settings"], close_width_m=choice.closing_width_m,
                    release_width_m=choice.parameters.get("release_width_m", source["settings"].release_width_m),
                    tip_rotations_x_rad=(float(choice.parameters.get("tip_x_rad", 0.)),))
                stages = RotateKnobSkill().targets(choice.tcp_pose_world, source["axis"],
                    start_angle_rad=source["start_angle_rad"], settings=settings,
                    selected_pregrasp_pose_world=approach)
                stages = tuple(replace(t, collision_scope="full_scene")
                               if t.operation is not None or t.action == "last_joint_rotation" else t
                               for t in stages)
                selection = {"source": source, "targets": stages, "selected_candidate_id": choice.candidate_id,
                             "predicted_contact_width_m": choice.closing_width_m}
                plans, failure = _plan_candidate_chain(collision_scene, selection, planner_pool=planner_pool,
                    precision_pool=precision_pool, output=output / f"candidate_{len(chains):03d}", seed=seed)
                chains.append({"candidate_id": choice.candidate_id, "failure": failure,
                               "release_width_m": settings.release_width_m})
                if failure is None:
                    candidate, pregrasp, targets = choice, approach, stages
                    contact_width = choice.closing_width_m
                    break
            if candidate is not None:
                break
    record = {
        "schema_version": 1, "kind": "observed_knob_grasp_selection_plan_only",
        "success": candidate is not None,
        "source_collision_snapshot_sha256": snapshot["snapshot_sha256"],
        "source_frame_number": source["source_frame_number"],
        "full_collision_snapshot_sha256": full["snapshot_sha256"],
        "contact_collision_snapshot_sha256": contact["snapshot_sha256"],
        "complete_chain_attempts": chains,
        "predicted_contact_width_m": contact_width,
        "observed_open_width_m": float(reported_width),
        "model_open_width_m": actual_width,
        "task_config_sha256": source["task_config_sha256"],
        "grasp_profile_sha256": source["grasp_profile_sha256"],
        "candidate_count": count,
        "grasp_reachable_count": reachable,
        "selected_candidate_id": None if candidate is None else candidate.candidate_id,
        "selected_pregrasp_pose_world": None if pregrasp is None else pregrasp.tolist(),
        "selection_attempts": attempts,
        "stage_contract": [
            {"name": stage.name, "action": stage.action,
             "operation": None if stage.operation is None else stage.operation.value,
             "collision_scope": stage.collision_scope,
             "tcp_pose_world": (None if stage.tcp_pose_world is None
                                else stage.tcp_pose_world.tolist())}
            for stage in targets
        ],
        "planner_cache_hit": {
            "full": cache_hit,

        },
        "failure_reason": (
            None if candidate is not None else
            "全部候选未通过完整阶段规划" if chains else
            "最终 grasp IK 均不可达" if reachable == 0 else
            "最终 grasp 可达，但五个 pregrasp IK 均不可达"
        ),
        "claim": "完整cuRobo轨迹；现场旋转结果待实测",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "selection.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {**record, "source": source, "targets": targets, "complete_stage_plans": plans}


@approved_plan
def plan_observed_knob_motion_stage(
    collision_scene: dict, selection: dict, *, stage_name: str,
    planner_pool, output_dir: str | Path,
    max_microwave_translation_m: float, max_microwave_rotation_rad: float,
    max_knob_angle_error_rad: float,
    seed: int = 123, scene_revision: int = 0,
) -> dict:
    """消费完整链选中的正式轨迹；显式单阶段调用仍可单独规划。"""
    if "complete_stage_plans" in selection:
        return selection["complete_stage_plans"][stage_name]
    return _plan_knob_stage(collision_scene, selection, stage_name=stage_name, planner_pool=planner_pool,
                            output_dir=output_dir, seed=seed, scene_revision=scene_revision)


def _plan_knob_stage(collision_scene, selection, *, stage_name, planner_pool, output_dir,
                     seed, scene_revision, precision_pool=None):
    if not selection.get("selected_candidate_id"):
        raise ValueError("旋钮阶段缺少已筛选 grasp 候选")
    matches = [stage for stage in selection["targets"] if stage.name == stage_name]
    if len(matches) != 1:
        raise ValueError(f"旋钮阶段名称不存在或重复：{stage_name}")
    stage_target = matches[0]
    if stage_target.action == "last_joint_rotation":
        return plan_observed_knob_joint_rotation(
            collision_scene, stage_target, planner_pool=planner_pool,
            output_dir=output_dir, seed=seed)
    if stage_target.operation is None or stage_target.tcp_pose_world is None:
        raise ValueError("夹爪、等待或末关节命令不是 TCP 轨迹规划阶段")
    current = build_observed_knob_targets(
        collision_scene, task_path=selection["source"]["task_config_path"],
    )
    original = selection["source"]
    if (current["task_config_sha256"] != original["task_config_sha256"]
            or current["grasp_profile_sha256"] != original["grasp_profile_sha256"]):
        raise ValueError("旋钮任务或 grasp profile 已变化，必须重新筛选候选")
    microwave_delta = _pose_delta(
        original["microwave_pose_world"], current["microwave_pose_world"],
        field="微波炉现场 pose",
    )
    angle_error = abs(current["start_angle_rad"] - stage_target.start_angle_rad)
    snapshot = collision_scene["snapshot"]
    group = snapshot["active_group"]
    model = mujoco.MjModel.from_xml_path(str(collision_scene["scene_xml_path"]))
    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(snapshot["qpos_snapshot"], dtype=float)
    mujoco.mj_forward(model, data)
    output = Path(output_dir).resolve()
    started = time.perf_counter()
    full = export_collision_scene(
        model, data, collision_scene["robot_metadata"], group,
        output / "collision/full_scene",
        disabled_body_names=() if stage_name in {"pregrasp", "retreat"} else ("knob_0",),
    )
    planning_snapshot = full
    context = prepare_plan_only_context(
        _derived_scene(collision_scene, planning_snapshot), group=group,
        planner_pool=planner_pool, scene_revision=scene_revision, seed=seed,
    )
    target = PoseTarget("world_tcp", stage_target.tcp_pose_world)
    request = MotionRequest(
        f"knob:{selection['selected_candidate_id']}:{stage_name}:{current['source_frame_number']}",
        stage_target.operation, group, context["start"], target,
        context["scene"], CollisionPolicy(), seed=seed,
    )
    result, attempts = _plan_stage_with_fallback(
        stage_target, request, context["planner"],
    )
    if (precision_pool is not None and not result.success and stage_name.startswith("rotate_")
            and (result.to_dict().get("failure") or {}).get("kind") == "constraint_violation"):
        fine = prepare_plan_only_context(_derived_scene(collision_scene, full), group=group,
            planner_pool=precision_pool, scene_revision=scene_revision, seed=seed)
        result, retried = _plan_stage_with_fallback(stage_target, request, fine["planner"])
        attempts.extend({**row, "short_arc_translation_axes_weight": [1., 1., 1.]} for row in retried)
    effective_request = (
        motion_request_from_dict(attempts[-1]["request"]) if attempts else request
    )
    if result.request_id != effective_request.request_id or result.operation != effective_request.operation:
        raise RuntimeError("旋钮阶段规划结果与实际最后一次请求不一致")
    if result.success and result.trajectory is None:
        raise ValueError("旋钮规划返回成功但缺少轨迹")
    success = result.success
    metrics = None
    if success and stage_name.startswith("rotate_"):
        metrics, _ = _rotation_path_metrics(
            model, data, result.trajectory.joint_names,
            result.trajectory.positions_rad,
            current["axis"].point, current["axis"].direction,
            collision_scene["robot_metadata"]["tcp_sites"][group],
        )
        expected = stage_target.end_angle_rad - stage_target.start_angle_rad
        if (metrics["max_axis_radius_change_m"] > .005
                or metrics["max_axial_drift_m"] > .005
                or metrics["max_rotation_off_axis_rad"] > .05
                or metrics["max_angle_regression_rad"] > .03
                or abs(metrics["tcp_rotation_rad"] - expected) > .05):
            success = False
    stage = SkillStage(
        stage_name, "planned" if success else "failed", target,
        effective_request, result,
        {"collision_scope": stage_target.collision_scope,
         "ignored_world_obstacles": planning_snapshot.get("ignored_world_obstacles", []),
         "microwave_anchor_error_m_rad": microwave_delta,
         "knob_start_angle_error_rad": angle_error,
         "axis_path_validation": metrics,
         "retreat_fallback_used": effective_request.operation != stage_target.operation},
    )
    record = {
        "schema_version": 1, "kind": "observed_knob_motion_stage_plan_only",
        "stage_name": stage_name, "success": success,
        "source_frame_number": current["source_frame_number"],
        "source_collision_snapshot_sha256": snapshot["snapshot_sha256"],
        "stage_collision_snapshot_sha256": planning_snapshot["snapshot_sha256"],
        "collision_scope": stage_target.collision_scope,
        "ignored_world_obstacles": planning_snapshot.get("ignored_world_obstacles", []),
        "microwave_anchor_error_m_rad": microwave_delta,
        "knob_start_angle_error_rad": angle_error,
        "axis_path_validation": metrics,
        "planning_attempts": attempts,
        "stage": stage.to_dict(),
        "planner_cache_hit": context["planner_cache_hit"],
        "planner_setup_duration_s": context["planner_setup_duration_s"],
        "planning_wall_s": time.perf_counter() - started,
        "claim": "只规划当前实测起点的旋钮阶段轨迹；未执行或证明旋钮受力转动",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "stage.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {**record, "stage": stage}


__all__ = ['build_observed_knob_targets', 'select_observed_knob_grasp', 'plan_observed_knob_motion_stage']


def plan_observed_knob_joint_rotation(scene, target, *, planner_pool, output_dir, seed=123):
    """保留只改变末关节的目标，路径碰撞统一由cuRobo规划处理。"""
    from gene_agent.motion.model import JointState
    from gene_agent.realworld.scene import observed_joint_state
    from .strategy_planning import frozen_geometry, plan_stage
    start = observed_joint_state(scene)
    goal = np.asarray(start.positions_rad, dtype=float).copy()
    goal[-1] += float(target.joint_delta_rad)
    frozen = frozen_geometry(scene)
    for name, value in zip(start.joint_names, goal):
        frozen.data.qpos[frozen.model.joint(name).qposadr[0]] = float(value)
    mujoco.mj_forward(frozen.model, frozen.data)
    site = frozen.data.site(frozen.robot_metadata["tcp_sites"][scene["snapshot"]["active_group"]])
    tcp = np.eye(4)
    tcp[:3, :3] = site.xmat.reshape(3, 3)
    tcp[:3, 3] = site.xpos
    # 终点FK已取出；构建求解快照时恢复规划起点。
    for name, value in zip(start.joint_names, start.positions_rad):
        frozen.data.qpos[frozen.model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(frozen.model, frozen.data)
    derived = export_collision_scene(frozen.model, frozen.data, frozen.robot_metadata,
        scene["snapshot"]["active_group"], Path(output_dir) / "collision/contact", disabled_body_names=("knob_0",))
    planning_scene = _derived_scene(scene, derived)
    planned = plan_stage(planning_scene, target.name, tcp, planner_pool=planner_pool,
        output=output_dir, seed=seed,
        joint_target=JointState(start.joint_names, tuple(float(v) for v in goal)))
    return {**planned, "collision_scope": "full_scene",
            "ignored_world_obstacles": derived.get("ignored_world_obstacles", [])}
