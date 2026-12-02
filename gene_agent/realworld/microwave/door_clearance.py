"""拉门松爪后的上抬净空与绕自由边几何；仅使用当前已观测场景。"""
from __future__ import annotations

import numpy as np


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
                             extra_lift_m: float = .05,
                             door_top_clearance_m: float = .05) -> tuple[np.ndarray, dict]:
    """直接上抬；保留实际XY/姿态，TCP至少高于门板最高点5cm。"""
    geometry = opened_door_geometry(scene)
    target = np.asarray(tcp, dtype=float).copy()
    target[2, 3] = max(
        target[2, 3] + max(0., nominal_lift_m) + extra_lift_m,
        geometry["top_world_z_m"] + door_top_clearance_m)
    return target, {
        "source": "measured_tcp_and_door_top",
        "nominal_lift_m": float(nominal_lift_m), "extra_lift_m": float(extra_lift_m),
        "door_top_world_z_m": float(geometry["top_world_z_m"]),
        "door_top_clearance_m": float(door_top_clearance_m),
        "actual_lift_m": float(target[2, 3] - tcp[2, 3]),
        "target_tcp_world": target.tolist(),
    }


def door_wrap_poses(scene: dict, tcp: np.ndarray, inner_target: np.ndarray,
                    *, edge_clearance_m: float = .08) -> tuple[tuple[np.ndarray, ...], dict]:
    """先到自由边外侧再绕入内侧；保持姿态和已上抬高度，至少高于门顶5cm。"""
    geometry = opened_door_geometry(scene)
    center, normal = geometry["center_xy"], geometry["outward_xy"]
    beyond_edge = (geometry["free_edge_xy"]
                   + edge_clearance_m * geometry["toward_free_edge_xy"])
    outer_distance = max(edge_clearance_m, float(np.dot(tcp[:2, 3] - center, normal)))
    inner_distance = max(edge_clearance_m, -float(np.dot(inner_target[:2, 3] - center, normal)))
    outside = np.asarray(tcp, dtype=float).copy()
    outside[2, 3] = max(outside[2, 3], geometry["top_world_z_m"] + .05)
    inside = outside.copy()
    outside[:2, 3] = beyond_edge + outer_distance * normal
    inside[:2, 3] = beyond_edge - inner_distance * normal
    return (outside, inside), geometry


def geometry_record(geometry: dict) -> dict:
    return {name: value.tolist() for name, value in geometry.items()}
