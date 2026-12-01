"""拉门松爪后的离门、绕自由边几何；仅使用当前已观测场景。"""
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
    width_axis = int(np.argmax(size))
    edge_offset = pose[:2, width_axis] * size[width_axis]
    grip = np.asarray(handle["T_world_geom"], dtype=float)[:2, 3]
    if np.dot(edge_offset, grip - center) < 0.:
        edge_offset *= -1.
    tangent = edge_offset - np.dot(edge_offset, normal) * normal
    tangent /= np.linalg.norm(tangent)
    return {"center_xy": center, "outward_xy": normal,
            "free_edge_xy": center + edge_offset, "toward_free_edge_xy": tangent}


def base_retreat_pose(scene: dict, tcp: np.ndarray) -> tuple[np.ndarray, dict]:
    """沿夹爪指向活动臂基座的水平向量后撤，不使用门板法向。"""
    base_world = np.linalg.inv(np.asarray(scene["snapshot"]["base_from_world"], dtype=float))
    base_xy = base_world[:2, 3]
    direction = base_xy - np.asarray(tcp, dtype=float)[:2, 3]
    length = float(np.linalg.norm(direction))
    if length <= 1e-8:
        raise ValueError("夹爪与基座的水平位置重合，无法定义朝基座的后撤方向")
    direction /= length
    geometry = {"base_xy": base_xy.copy(), "toward_base_xy": direction}
    target = np.asarray(tcp, dtype=float).copy()
    target[:2, 3] += .05 * direction
    return target, geometry


def base_retreat_candidates(scene: dict, tcp: np.ndarray) -> tuple[tuple[dict, ...], dict]:
    """只调整朝基座的后撤距离，不再混入门板法向或自由边分量。"""
    _, geometry = base_retreat_pose(scene, tcp)
    candidates = []
    for distance_m in (.05, .03, .02):
        target = np.asarray(tcp, dtype=float).copy()
        target[:2, 3] += distance_m * geometry["toward_base_xy"]
        candidates.append({"target": target, "toward_base_m": distance_m})
    return tuple(candidates), geometry


def door_wrap_poses(scene: dict, tcp: np.ndarray, inner_target: np.ndarray,
                    *, edge_clearance_m: float = .08) -> tuple[tuple[np.ndarray, ...], dict]:
    """先到自由边外侧，再在自由边之外跨到内侧；保持当前高度与姿态。"""
    geometry = opened_door_geometry(scene)
    center, normal = geometry["center_xy"], geometry["outward_xy"]
    beyond_edge = (geometry["free_edge_xy"]
                   + edge_clearance_m * geometry["toward_free_edge_xy"])
    outer_distance = max(edge_clearance_m, float(np.dot(tcp[:2, 3] - center, normal)))
    inner_distance = max(edge_clearance_m, -float(np.dot(inner_target[:2, 3] - center, normal)))
    outside = np.asarray(tcp, dtype=float).copy()
    inside = outside.copy()
    outside[:2, 3] = beyond_edge + outer_distance * normal
    inside[:2, 3] = beyond_edge - inner_distance * normal
    return (outside, inside), geometry


def geometry_record(geometry: dict) -> dict:
    return {name: value.tolist() for name, value in geometry.items()}
