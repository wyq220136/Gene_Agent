"""关门后按门板实际平面清障，而不是沿门面远离把手中心。"""
from __future__ import annotations

import numpy as np


def closed_door_retreat(current_tcp, panel_center, panel_rotation, panel_half_size,
                       *, clearance_m=.015, lift_m=.01):
    """从实测门板薄轴确定法向，选 TCP 所在的炉外一侧；保持腕姿连续。

    输入全部为 world frame（尺寸为门板局部半长）。面内离把手更远不等于
    离开门板；用薄轴法向能随摆位/门角旋转，又不要求在门边额外扭腕。
    此处只生成目标，IK、整条路径、执行接触仍使用原严格检查。
    """
    current = np.asarray(current_tcp, dtype=float)
    center = np.asarray(panel_center, dtype=float)
    rotation = np.asarray(panel_rotation, dtype=float)
    half_size = np.asarray(panel_half_size, dtype=float)
    if (current.shape != (4, 4) or center.shape != (3,)
            or rotation.shape != (3, 3) or half_size.shape != (3,)
            or not all(np.isfinite(x).all() for x in (current, center, rotation, half_size))
            or np.any(half_size <= 0) or clearance_m <= 0 or lift_m < 0):
        raise ValueError("清障目标需要有限 world TCP、门板几何和正净空")
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError("门板旋转必须是有效的 world 刚体旋转")
    thin_axis = int(np.argmin(half_size))
    normal = rotation[:, thin_axis].copy()
    normal /= np.linalg.norm(normal)
    signed_distance = float((current[:3, 3] - center) @ normal)
    if abs(signed_distance) < 1e-6:
        raise ValueError("TCP 位于门板中面，无法判定炉外清障方向")
    if signed_distance < 0:
        normal *= -1
    target = current.copy()
    target[:3, 3] += clearance_m * normal + np.array([0., 0., lift_m])
    return target, {
        "source": "actual_door_panel_outward_normal",
        "panel_center_world_m": center.tolist(),
        "panel_half_size_m": half_size.tolist(), "panel_thin_axis": thin_axis,
        "outward_normal_world": normal.tolist(),
        "start_plane_distance_m": abs(signed_distance),
        "target_plane_distance_m": float((target[:3, 3] - center) @ normal),
        "normal_clearance_m": clearance_m, "lift_m": lift_m,
    }
