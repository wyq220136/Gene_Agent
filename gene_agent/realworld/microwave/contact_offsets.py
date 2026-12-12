"""仅真机使用的接触点补偿；不改变感知资产、共享几何或 Viser 规划。"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from . import door_planning, pick_planning
from .macro_planning import approved_plan


OFFSET_PATH = Path("gene_agent/realworld/offset.yml")


def load_contact_offsets(path=None):
    """坐标为物体/部件局部坐标，单位米；默认从 Gene_agent 工作目录读取。"""
    source = OFFSET_PATH if path is None else Path(path)
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if config["schema_version"] != 1:
        raise ValueError("offset.yml schema_version 必须为 1")
    values = {"handle": config["microwave"]["handle"]["xyz_m"],
              "bowl": config["bowl"]["edge"]["xyz_m"]}
    for name, value in values.items():
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError(f"offset.yml {name}.xyz_m 必须是有限三维向量（米）")
        values[name] = vector
    return values


def _translated(pose, delta):
    result = np.array(pose, dtype=float, copy=True)
    result[:3, 3] += delta
    return result


def build_real_door_skill_targets(collision_scene, **kwargs):
    targets = door_planning.build_observed_door_skill_targets(collision_scene, **kwargs)
    if targets["skill_id"] != "handle_pull" or targets.get("not_required"):
        return targets
    local = load_contact_offsets()["handle"]
    knowledge = targets["knowledge"]
    # Knowledge 的把手 frame 是闭门参考；各点按门的绝对关节角转到现场。
    delta_closed = knowledge.handle_pose_world[:3, :3] @ local
    path = knowledge.handle_pull_path
    axis = np.asarray(path.axis_direction_world, dtype=float)

    def at_angle(angle):
        return Rotation.from_rotvec(axis * angle).apply(delta_closed)

    points = tuple(replace(p, tcp_pose_world=_translated(p.tcp_pose_world, at_angle(p.angle_rad)))
                   for p in path.waypoints)
    candidates = tuple(replace(c, grasp_tcp_pose_world=_translated(c.grasp_tcp_pose_world, delta_closed))
                       for c in knowledge.handle_pull_candidates)
    grasp = replace(knowledge.handle_grasp,
                    tcp_pose_world=_translated(knowledge.handle_grasp.tcp_pose_world, delta_closed))
    updated = replace(knowledge, handle_grasp=grasp, handle_pull_candidates=candidates,
                      handle_pull_path=replace(path, waypoints=points))
    # 直接补偿已有阶段，保留开口、运动类型和现场手工覆盖。
    phases = tuple(replace(p, tcp_pose_world=_translated(p.tcp_pose_world, at_angle(p.door_angle_rad)))
                   for p in targets["phases"])
    return {**targets, "knowledge": updated, "phases": phases,
            "contact_offset": {"source": str(OFFSET_PATH), "frame": "handle_local",
                               "xyz_m": local.tolist(), "closed_world_xyz_m": delta_closed.tolist()}}


@approved_plan
def plan_real_bowl_grasp_stages(
    collision_scene, *, output_dir, profile_name="pick_bowl_legacy_visual", seed=123,
    frozen_candidates=None, frozen_parameters=None, profile_path=None,
    insert_lookahead_options=None,
):
    """复用原候选筛选/规划；先按碗局部坐标补偿每个 TCP，再检查可行性。

    已审批宏直接复用本函数的结果，不重读配置、不再叠加偏移。
    frozen_candidates 已包含原运行的补偿，直接消费，不重复施加。
    """
    common = dict(profile_name=profile_name, seed=seed, profile_path=profile_path,
                  insert_lookahead_options=insert_lookahead_options)
    if frozen_candidates is not None:
        return pick_planning.plan_observed_bowl_grasp_stages(
            collision_scene, output_dir=output_dir, frozen_candidates=frozen_candidates,
            frozen_parameters=frozen_parameters, **common)
    started = time.perf_counter()
    local = load_contact_offsets()["bowl"]
    case, target = pick_planning._observed_case(collision_scene, output_dir)
    delta = case.bowl_pose[:3, :3] @ local
    offset = {"source": str(OFFSET_PATH), "frame": "bowl_local", "xyz_m": local.tolist(),
              "world_xyz_m": delta.tolist()}
    output = Path(output_dir)
    banks = []
    # 原三组的顺序、每组预算、对侧碗沿规则及停止条件均不变。
    for bank_name, candidates in target["candidate_banks"]:
        if not candidates:
            continue
        compensated = tuple({**deepcopy(c), "T_world_tcp": _translated(c["T_world_tcp"], delta).tolist()}
                            for c in candidates)
        parameters = {**target["candidate_parameters"], "candidate_bank": bank_name,
                      "real_contact_offset": offset}
        report = pick_planning.plan_observed_bowl_grasp_stages(
            collision_scene, output_dir=output/"offset_banks"/bank_name,
            frozen_candidates=compensated, frozen_parameters=parameters, **common)
        banks.extend(report["candidate_banks"])
        if report["selected_candidate_id"] is not None:
            break
    report = {**report, "candidate_banks": banks, "contact_offset": offset,
              "planning_wall_s": time.perf_counter()-started,
              "candidate_selection_ref": str(output/"candidate_selection.json"),
              "selection_ref": str(output/"selection.json")}
    from gene_agent.feedback.curobo_log_policy import write_selection_report
    write_selection_report(output/"candidate_selection.json", report)
    write_selection_report(output/"selection.json", report)
    return report


def real_task_preview(world, planner_pool, options):
    """仅供真机审批预览使用；独立 Viser 仍直接使用原 TaskPreview。"""
    from .plan_only import TaskPreview

    class RealTaskPreview(TaskPreview):
        def call(self, fn, *args, **kwargs):
            if fn is pick_planning.plan_observed_bowl_grasp_stages:
                fn = plan_real_bowl_grasp_stages
            return super().call(fn, *args, **kwargs)

    return RealTaskPreview(world, planner_pool, options)
