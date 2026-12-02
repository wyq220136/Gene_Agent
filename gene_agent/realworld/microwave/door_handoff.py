"""拉门到推门的分支选择：紧凑夹爪直接接近优先，回home作为备选。"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import mujoco

from .door_planning import plan_observed_door_stage
from .strategy_planning import frozen_geometry, predicted_scene
from gene_agent.tasks.policies.microwave_task.operations.transfer_scene import _set_frozen_gripper_width
from gene_agent.feedback.runtime_timing import timed_runtime_call


def compact_gripper_scene(scene, width_m, output_dir):
    """保持实测机械臂与物体状态，只在私有几何副本改变开口；不推进动力学。"""
    frozen = frozen_geometry(scene)
    group = scene["snapshot"]["active_group"]
    _set_frozen_gripper_width(frozen.model, frozen.data, frozen.robot_metadata, group, width_m)
    mujoco.mj_forward(frozen.model, frozen.data)
    result = predicted_scene(scene, frozen, output_dir)
    result["provenance"]["prediction_kind"] = "compact_gripper_fk_only"
    return result


@timed_runtime_call("planning", "door_handoff_branch_probe")
def choose_push_open_handoff(scene, targets, *, planner_pool, output_dir, seed=123, planner_mode=None):
    """对齐仿真物理执行器的两条路线；仅cuRobo完整路径结果决定选支。

    真机用20mm冻结几何代替MuJoCo闭爪动力学预测。实际收爪完成后读取SDK，
    正式规划消费实际状态。保留用户既定的真机贴门接近策略，不恢复仿真的
    独立起点、接触计数、冲量和帧连续性门限。
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prepare = next(phase for phase in targets["phases"] if phase.name == "prepare_width")
    precontact = next(phase for phase in targets["phases"] if phase.name == "pre_contact")
    report = {"source": "Gene_Agent_new_simulation_door_refresh_push_start_from_actual",
              "target_width_m": prepare.gripper_width_m,
              "prediction": "compact_gripper_fk_only; arm_and_objects_from_measured_scene",
              "selected": "safe_return_default_then_prepare", "probe": {}}
    try:
        compact = compact_gripper_scene(scene, prepare.gripper_width_m, output / "compact_scene")
        compact_targets = {**targets,
            "collision_snapshot_sha256": compact["snapshot"]["snapshot_sha256"],
            "planning_role": "branch_probe"}
        report["probe"] = plan_observed_door_stage(
            compact, compact_targets, phase_id=precontact.phase_id, planner_pool=planner_pool,
            output_dir=output / "precontact", seed=seed, planner_mode=planner_mode)
        if report["probe"]["success"]:
            report["selected"] = "direct_prepare_main_path"
    except Exception as error:
        report["probe"] = {"success": False, "failure_category": "planning_exception",
                           "message": f"{type(error).__name__}: {error}",
                           "traceback": traceback.format_exc()}
    (output / "handoff_strategy.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    from gene_agent.feedback.realworld_progress import emit
    emit("door_handoff_strategy", status=report["selected"], selected=report["selected"],
         target_width_m=prepare.gripper_width_m,
         probe_success=bool(report["probe"].get("success")),
         strategy_ref=str(output / "handoff_strategy.json"))
    return report
