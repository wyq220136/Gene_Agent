"""Task1 自动抓碗的共享参数与候选组；仿真、真机和纯视觉使用同一几何。"""

from __future__ import annotations

import numpy as np

BOWL_GRASP_TABLE_ANGLE_RANGE_DEG = (45.0, 70.0)
BOWL_GRASP_PREFERRED_TABLE_ANGLE_DEG = 55.0
BOWL_AUTO_GRASP_PROFILE = "pick_bowl_legacy_visual"
BOWL_AUTO_GRASP_DEPTH_M = 0.015
BOWL_CANDIDATE_ORDER_POLICY = "base_side_first_then_opposite_external_rim_with_45_to_70_deg_table_angle"


def auto_bowl_grasp_parameters(model, data, robot_metadata, *, depth_m=BOWL_AUTO_GRASP_DEPTH_M, group="right"):
    """从当前 FK 计算 TCP 中的指垫支点，不推进动力学、不修改模型状态。

    世界坐标只用于测得指垫中心；倾斜支点用 T_world_tcp 的逆旋转转回 TCP。
    抓取深度和世界 Z 偏移继承 Gene_Agent_new 的 auto 路线；显式深度优先。
    """
    if group != "right":
        raise NotImplementedError("自动抓碗候选筛选目前只支持右臂")
    tcp = data.site(robot_metadata["tcp_sites"][group])
    pad_ids = [model.geom(name).id for name in
               robot_metadata["grippers"][group]["pad_geom_names"]]
    if len(pad_ids) != 2:
        raise ValueError("自动抓碗需要两个指垫中心以确定倾斜支点")
    pad_center = np.asarray(data.geom_xpos[pad_ids], dtype=float).mean(axis=0)
    pivot = np.asarray(tcp.xmat, dtype=float).reshape(3, 3).T @ (pad_center - tcp.xpos)
    depth = float(depth_m)
    if not np.isfinite(depth) or not np.isfinite(pivot).all():
        raise ValueError("抓碗深度和 TCP 指垫支点必须有限")
    return {
        "depth_m": depth,
        # 支点落在碗沿厚度中心；两侧指垫跨过内外壁。
        "radial_offset_m": 0.0,
        # 负倾角让掌部留在碗外，避免保持碗直立入炉时腕部撞炉顶。
        "tip_y_rad": np.deg2rad([-35.0, -40.0, -30.0, -45.0, -25.0, -21.0]).tolist(),
        "max_abs_tip_y_rad": np.deg2rad(50.0),
        # 相对旧 -15 mm 偏移上移 3 mm，为内侧指杆留出抬升净空。
        "tcp_world_offset_m": [0.0, 0.0, -0.012],
        "tilt_pivot_tcp_m": pivot.tolist(),
    }


def anchor_auto_bowl_grasp_parameters(bowl_world, base_position_world, parameters):
    """圆碗的原八方位以活动臂方向为参考，不依赖碗自身任意绕轴角。"""
    from gene_agent.knowledge import bowl_azimuth_for_world_approach

    bowl = np.asarray(bowl_world, dtype=float)
    base = np.asarray(base_position_world, dtype=float)
    if base.shape != (3,) or not np.isfinite(base).all():
        raise ValueError("活动臂基座必须是有限三维位置")
    anchored = dict(parameters)
    tips = np.asarray(anchored["tip_y_rad"], dtype=float)
    if tips.shape != (6,) or not np.isfinite(tips).all() or not np.all(tips < 0.):
        raise ValueError("自动抓碗方位锚定需要原六个负倾角")
    azimuth, evidence = bowl_azimuth_for_world_approach(
        bowl, bowl[:3, 3] - base, tip_y_rad=float(tips[0]))
    # 只移动方位网格原点；数量、相邻间隔、倾角、深度、接触支点均保留。
    anchored["azimuths_rad"] = (azimuth + np.deg2rad(np.arange(0, 360, 45))).tolist()
    return anchored, {
        **evidence,
        "reference": "active_arm_base_to_bowl_center",
        "base_position_world": base.tolist(),
        "azimuth_count": 8,
        "tip_count": 6,
        "azimuth_step_rad": float(np.pi / 4),
    }


def make_bowl_candidate_banks(bowl_world, parameters, anchored_parameters):
    """保留物体网格；仅把不等价的肩向几何作为第二批，ID跨批唯一。"""
    from gene_agent.knowledge import bowl_grasp_candidates
    primary = bowl_grasp_candidates(np.asarray(bowl_world), parameters=parameters)
    anchored = bowl_grasp_candidates(np.asarray(bowl_world), parameters=anchored_parameters)
    # 碗的局部45°与落稳后真实桌面45°不同；肩侧最平的抓法决定外伸腕的下界。
    # 单独补回被世界角度过滤的边界解，沿用原支点、深度和开口。
    if anchored and "tip_y_rad" in anchored_parameters:
        angle_index = int(np.argmin(anchored_parameters["tip_y_rad"]))
        edge = anchored[angle_index]
        table_angle = np.rad2deg(np.arcsin(np.clip(abs(edge["T_world_tcp"][2][2]), 0., 1.)))
        if table_angle < 45.:
            edge_args = dict(anchored_parameters, azimuths_rad=anchored_parameters["azimuths_rad"][:1],
                             tip_y_rad=[anchored_parameters["tip_y_rad"][angle_index]
                                        + np.deg2rad(45.1 - table_angle)])
            corrected = bowl_grasp_candidates(np.asarray(bowl_world), parameters=edge_args)[0]
            corrected["candidate_id"] = "shoulder_rim_world_angle_boundary"
            anchored = [*anchored, corrected]

    # 生成网格列表与来源不是接触合同；其余参数（尤其开口/深度/支点）须相同。
    generation_keys = {"azimuths_rad", "tip_y_rad", "explicit_overrides", "azimuth_rad"}
    def contact_parameters(candidate):
        return {k: v for k, v in candidate["parameters"].items() if k not in generation_keys}
    def equivalent(left, right):
        return (np.allclose(left["T_world_tcp"], right["T_world_tcp"], atol=1e-10, rtol=0.)
                and contact_parameters(left) == contact_parameters(right))
    secondary = [
        {**candidate, "candidate_id": "shoulder_" + candidate["candidate_id"]}
        for candidate in anchored
        if not any(equivalent(candidate, original) for original in primary)
    ]
    return (("object_grid", primary), ("shoulder_grid", secondary))


def auto_bowl_candidate_banks(model, data, robot_metadata, bowl_world, *,
                              depth_m=BOWL_AUTO_GRASP_DEPTH_M, pose_source="scene"):
    """依次保留物体网格、独立肩侧网格和对侧碗沿；不改变输入状态。"""
    parameters = auto_bowl_grasp_parameters(model, data, robot_metadata, depth_m=depth_m)
    joint = model.joint(robot_metadata["joint_groups"]["right"][0])
    body_id = int(model.jnt_bodyid[joint.id])
    position = np.asarray(data.xpos[body_id], dtype=float).copy()
    anchored, reference = anchor_auto_bowl_grasp_parameters(bowl_world, position, parameters)
    banks = make_bowl_candidate_banks(bowl_world, parameters, anchored)
    banks += (("opposite_rim", banks[0][1]),)
    banks = tuple((name, tuple({**c, "pose_source": pose_source} for c in candidates))
                  for name, candidates in banks)
    return banks, {**parameters, "candidate_order_policy": BOWL_CANDIDATE_ORDER_POLICY,
        "candidate_azimuth_reference": {
            "policy": "object_grid_first_then_distinct_shoulder_then_opposite_rim_on_exhaustion",
            "shoulder_reference": {**reference, "reference_body": model.body(body_id).name},
            "solver_budget_per_request_changed": False}}
