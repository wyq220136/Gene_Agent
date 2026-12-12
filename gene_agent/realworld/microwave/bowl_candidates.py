"""把当前现场 FK 接到与 Gene_Agent_new 相同的自动抓碗候选。"""

from __future__ import annotations

import mujoco

from gene_agent.knowledge.geometry import validate_pose
from gene_agent.tasks.policies.microwave_task.planning.bowl_candidates import (
    auto_bowl_candidate_banks,
)


def observed_bowl_candidate_banks(collision_scene, bowl_pose_world, *, pose_source,
                                 model=None, data=None):
    """仅使用当前场景的关节、指垫和碗位姿；不读取设备、不推进物理。"""
    if model is None:
        model = mujoco.MjModel.from_xml_path(str(collision_scene["scene_xml_path"]))
        data = mujoco.MjData(model)
        data.qpos[:] = collision_scene["snapshot"]["qpos_snapshot"]
        mujoco.mj_forward(model, data)
    robot = collision_scene["scene_metadata"]["robot"]
    banks, parameters = auto_bowl_candidate_banks(
        model, data, robot, validate_pose(bowl_pose_world, field_name="T_world_bowl"),
        pose_source=pose_source)
    return banks, {**parameters, "parameter_frame": robot["world_frame"],
                   "source": "shared_task1_auto_bowl_grasp"}


def observed_bowl_candidates(collision_scene, bowl_pose_world, *, pose_source):
    """候选显示入口消费与正式筛选相同的首组物体网格。"""
    banks, parameters = observed_bowl_candidate_banks(
        collision_scene, bowl_pose_world, pose_source=pose_source)
    return banks[0][1], parameters
