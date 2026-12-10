"""完整任务在旋钮操作前的撤离及归位；与仿真实际执行链同序。"""
from __future__ import annotations
from .macro_planning import approved_skill
from pathlib import Path
import numpy as np

from gene_agent.motion.model import JointState
from gene_agent.realworld.scene import observed_tcp_pose
from gene_agent.tasks.policies.microwave_task.operations.before_knob import closed_door_retreat
from .strategy_planning import frozen_geometry, plan_stage, write_report


def before_knob_targets(scene):
    from .task import _home_tcp_pose
    frozen = frozen_geometry(scene)
    panel = frozen.model.geom("microwave_door_panel_collision")
    actual = frozen.data.geom(panel.id)
    retreat, geometry = closed_door_retreat(
        observed_tcp_pose(scene), actual.xpos, actual.xmat.reshape(3, 3), panel.size,
        lift_m=0.0)
    group = scene["snapshot"]["active_group"]
    names = tuple(scene["robot_metadata"]["joint_groups"][group])
    home = scene["robot_metadata"]["home_joint_positions"]
    return (("task/before_knob/retreat_from_closed_door", retreat, None, .45),
            ("task/before_knob/normalize_right_arm", _home_tcp_pose(scene),
             JointState(names, tuple(float(home[n]) for n in names)), .35)), geometry


@approved_skill('before_knob')
def run_before_knob(*, observe_collision_scene, make_runtime, planner_pool,
                    output_dir, execute=False, seed=123):
    output = Path(output_dir)
    scene = observe_collision_scene()
    targets, geometry = before_knob_targets(scene)
    report = {"success": False, "status": "not_started", "stages": [],
              "source": "Gene_Agent_new._continue_before_knob", "retreat_geometry": geometry}
    for index, (name, target, joint_target, speed) in enumerate(targets):
        planned = plan_stage(scene, name, target, planner_pool=planner_pool,
            output=output/str(index), seed=seed, joint_target=joint_target)
        row = {"phase_id": name, "plan": {**planned, "stage": planned["stage"].to_dict()}}
        report["stages"].append(row)
        if not planned["success"]:
            report.update(status="failed", first_failure={"code": "motion_planning_failed",
                          "phase_id": name, "message": "旋钮前撤离/归位规划失败"})
            break
        runtime = make_runtime(planned["stage_collision_snapshot_sha256"])
        # 继承两段的相对速度，同时保持现场配置的速度上限。
        profile = getattr(runtime, "execution_speed_profile", None)
        if profile is not None:
            profile["speed_scale"] = min(float(profile["speed_scale"]), speed)
        execution = runtime.run_motion_stage(planned["stage"], execute=execute)
        row["execution"] = execution
        if not execution.get("success"):
            report.update(status="failed", first_failure=execution.get("failure"))
            break
        if not execute:
            report.update(status="validated_prefix", first_failure={"code": "not_executed",
                          "message": "仅预检；没有实测终态继续下一段"})
            break
        scene = observe_collision_scene()  # 更新SDK状态；不强制视觉新帧或比较二次读数。
    else:
        report.update(success=True, status="executed")
    write_report(output/"report.json", report)
    return report
