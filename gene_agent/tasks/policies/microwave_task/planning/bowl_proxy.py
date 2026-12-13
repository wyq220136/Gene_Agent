"""从 Task 1 当前场景碰撞几何生成碗局部坐标下的持物球。"""
from __future__ import annotations

import mujoco
import numpy as np


def bowl_attachment_spheres(model, profile, *, stage):
    """返回 N×4 [x, y, z, radius]，碗口朝局部 +Y。"""
    if stage not in {"lift", "insert"} or profile["geometry"] != "bowl_wall_boxes_and_bottom":
        raise ValueError("未知的持碗阶段或附着几何")
    body = model.body("bowl")
    bottom = model.geom("bowl_bottom")
    axis = np.empty(9)
    mujoco.mju_quat2Mat(axis, bottom.quat)
    if (bottom.type[0] != mujoco.mjtGeom.mjGEOM_CYLINDER or bottom.bodyid[0] != body.id
            or not np.isclose(abs(axis.reshape(3, 3)[1, 2]), 1.)):
        raise ValueError("碗底应为沿碗局部 Y 轴的圆柱")

    # 每个碗壁盒的外接球覆盖全部角点，与盒子的局部旋转无关。
    ids = np.flatnonzero((model.geom_bodyid == body.id) &
                         ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
    walls = ids[ids != bottom.id]
    if (not len(walls) or bottom.id not in ids
            or np.any(model.geom_type[walls] != mujoco.mjtGeom.mjGEOM_BOX)):
        raise ValueError("持碗碰撞球需要已启用的碗底圆柱和分层碗壁盒")
    wall_spheres = np.column_stack((model.geom_pos[walls],
                                    np.linalg.norm(model.geom_size[walls], axis=1)))

    # 圆盘按中心小圆和同心扇区覆盖。球心放在底板上表面，外接球向下
    # 的超出量小于把球心放在底板中面时的超出量。lift 只保留底板上半
    # 部的覆盖保证，给初始桌面支撑接触留出空间，离桌后恢复整块底板。
    rings = profile["bottom_rings"]
    if type(rings) is not int or rings < 1:
        raise ValueError("碗底分环数必须是正整数")
    radius, half = bottom.size[:2]
    step = radius / (rings + .5)
    height = 2 * half
    y = bottom.pos[1] + half + (half if stage == "lift" else 0.)
    foot = []
    for i in range(rings + 1):
        count = max(1, 8 * i)
        center = i * step
        # 扇区最远点在外弧两端。中央圆盘的 center 为零，同一公式适用。
        radial_sq = (step / 2)**2 + 2 * center * (center + step / 2) * (1 - np.cos(np.pi / count))
        angle = np.arange(count) * (2 * np.pi / count)
        foot.append(np.column_stack((bottom.pos[0] + center * np.cos(angle),
                                     np.full(count, y), bottom.pos[2] + center * np.sin(angle),
                                     np.full(count, np.sqrt(height**2 + radial_sq)))))
    return np.vstack([wall_spheres, *foot])
