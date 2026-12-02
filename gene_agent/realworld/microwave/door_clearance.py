"""拉门松爪后的上抬净空与绕自由边几何；仅使用当前已观测场景。"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def opened_door_geometry(scene: dict) -> dict:
    """外侧由柜内方向消歧，自由边由把手消歧，不使用旧预抓取点。"""
    names = ("microwave_door_panel_collision", "microwave_floor_collision",
             "microwave_handle_grip_collision")
    records = {row["geom_name"]: row for row in scene["snapshot"].get("records", ())}
    if not all(name in records for name in names):
        # robot_only也可从同一冻结状态读取几何；不推进物理或重新感知。
        from .strategy_planning import frozen_geometry
        frozen = frozen_geometry(scene)
        for name in names:
            geom = frozen.model.geom(name)
            pose = np.eye(4)
            pose[:3, :3] = frozen.data.geom(name).xmat.reshape(3, 3)
            pose[:3, 3] = frozen.data.geom(name).xpos
            records[name] = {"T_world_geom": pose, "geom_size": geom.size}
    panel, floor, handle = (records[name] for name in names)
    pose = np.asarray(panel["T_world_geom"], dtype=float)
    size = np.asarray(panel["geom_size"], dtype=float)
    center = pose[:2, 3].copy()
    normal = pose[:2, int(np.argmin(size))].copy()
    normal /= np.linalg.norm(normal)
    interior = np.asarray(floor["T_world_geom"], dtype=float)[:2, 3]
    if np.dot(normal, interior - center) > 0.:
        normal *= -1.
    normal_world = pose[:3, int(np.argmin(size))].copy()
    normal_world /= np.linalg.norm(normal_world)
    if np.dot(normal_world[:2], normal) < 0.:
        normal_world *= -1.
    width_axis = int(np.argmax(size))
    edge_offset = pose[:2, width_axis] * size[width_axis]
    grip = np.asarray(handle["T_world_geom"], dtype=float)[:2, 3]
    if np.dot(edge_offset, grip - center) < 0.:
        edge_offset *= -1.
    tangent = edge_offset - np.dot(edge_offset, normal) * normal
    tangent /= np.linalg.norm(tangent)
    top_world_z = pose[2, 3] + np.abs(pose[2, :3]) @ size
    return {"top_world_z_m": top_world_z, "center_xy": center, "outward_xy": normal, "outward_world": normal_world,
            "free_edge_xy": center + edge_offset, "toward_free_edge_xy": tangent}


def handle_pull_retreat_pose(scene: dict, tcp: np.ndarray, *, nominal_lift_m: float,
                             max_lift_m: float = .02,
                             height_margin_m: float = 0.,
                             nominal_delta_world=None) -> tuple[np.ndarray, dict]:
    """松爪后只做原有短上抬；不要求固定XY/姿态时TCP必须高过门顶。"""
    target = np.asarray(tcp, dtype=float).copy()
    base_lift_m = float(np.clip(nominal_lift_m, 0., max_lift_m))
    lift_m = base_lift_m + float(height_margin_m)
    if nominal_delta_world is None:
        target[2, 3] += lift_m
    else:
        # 仿真由局部-Z后撤及world-Z抬离共同生成目标，不能丢掉XY分量。
        target[:3, 3] += np.asarray(nominal_delta_world, dtype=float)
        target[2, 3] += float(height_margin_m)
        lift_m = float(target[2, 3] - tcp[2, 3])
    return target, {
        "source": ("measured_tcp_short_lift" if nominal_delta_world is None else
                   "simulation_retreat_delta_from_measured_tcp"),
        "nominal_lift_m": float(nominal_lift_m),
        "base_lift_m": (base_lift_m if nominal_delta_world is None else float(nominal_delta_world[2])),
        "height_margin_m": float(height_margin_m),
        "max_lift_m": (float(max_lift_m + height_margin_m) if nominal_delta_world is None else None),
        "actual_lift_m": lift_m, "target_tcp_world": target.tolist(),
        "nominal_delta_world_m": (None if nominal_delta_world is None else
                                   np.asarray(nominal_delta_world).tolist()),
    }


def door_wrap_poses(scene: dict, tcp: np.ndarray, inner_target: np.ndarray,
                    *, edge_clearance_m: float = .08) -> tuple[tuple[np.ndarray, ...], dict]:
    """绕自由边换位并渐变到内侧推门姿态，不再强制TCP越过门顶。"""
    geometry = opened_door_geometry(scene)
    center, normal = geometry["center_xy"], geometry["outward_xy"]
    beyond_edge = (geometry["free_edge_xy"]
                   + edge_clearance_m * geometry["toward_free_edge_xy"])
    outer_distance = max(edge_clearance_m, float(np.dot(tcp[:2, 3] - center, normal)))
    inner_distance = max(edge_clearance_m, -float(np.dot(inner_target[:2, 3] - center, normal)))
    outside = np.asarray(tcp, dtype=float).copy()
    inside = np.asarray(inner_target, dtype=float).copy()
    # 在自由边外侧完成一半姿态调整，绕至内侧时衔接原pre_contact姿态。
    rotations = Rotation.from_matrix(np.stack((tcp[:3, :3], inner_target[:3, :3])))
    outside[:3, :3] = Slerp([0., 1.], rotations)(.5).as_matrix()
    inside[2, 3] = max(float(tcp[2, 3]), float(inner_target[2, 3]))
    outside[2, 3] = .5 * (float(tcp[2, 3]) + inside[2, 3])
    outside[:2, 3] = beyond_edge + outer_distance * normal
    inside[:2, 3] = beyond_edge - inner_distance * normal
    return (outside, inside), geometry


def geometry_record(geometry: dict) -> dict:
    return {name: value.tolist() for name, value in geometry.items()}
