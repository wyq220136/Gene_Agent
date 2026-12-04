"""旋钮备用目标使用现场配置的指垫与旋钮网格。无碰撞查询或动力学。"""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation


def _side_overlap(side, normal, axial, tcp, offset, half):
    lo, hi = axial
    for i in (1, 2):
        vec = tcp[:3, i]
        d = (side - tcp[:3, 3]) @ vec - offset[i]
        slope = normal @ vec
        extent = half[i] - .001
        if abs(slope) < 1e-9:
            if abs(d) > extent:
                return 0.
        else:
            a, b = sorted(((-extent - d) / slope, (extent - d) / slope))
            lo, hi = max(lo, a), min(hi, b)
    return max(0., hi - lo)


def pad_contact_proposals(model, data, robot, group, proposals, open_width):
    geom = model.geom("microwave_power_knob_collision")
    mesh = int(model.geom_dataid[geom.id])
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = (model.mesh_vert[start:start + count] @ data.geom(geom.id).xmat.reshape(3, 3).T
                + data.geom(geom.id).xpos)
    site = data.site("knob_0_site")
    center, normal = site.xpos, site.xmat.reshape(3, 3)[:, 2]
    tcp_site = data.site(robot["tcp_sites"][group])
    grip = robot["grippers"][group]
    pads = grip["pad_geom_names"]
    pad_offset = ((np.mean([data.geom(n).xpos for n in pads], axis=0) - tcp_site.xpos)
                  @ tcp_site.xmat.reshape(3, 3))
    # 把实体指垫的三个半边长投影到TCP坐标，避免假定 geom 的局部轴序。
    half = np.min([np.abs(tcp_site.xmat.reshape(3, 3).T @ data.geom(n).xmat.reshape(3, 3))
                   @ model.geom(n).size for n in pads], axis=0)
    axial = (vertices - center) @ normal
    limits = (axial.min(), axial.max())
    offsets = [0., .6 * limits[1], limits[1] + .2 * half[2], limits[1] + .6 * half[2]]
    tips = list(dict.fromkeys([float(p.parameters["tip_x_rad"]) for p in proposals]
                              + list(np.deg2rad([35., 40., 45., 60.]))))
    originals = {}
    for proposal in proposals:
        originals.setdefault(float(proposal.parameters["azimuth_rad"]), proposal)
    for tip in tips:
        for azimuth, original in originals.items():
            x = original.tcp_pose_world[:3, 0]
            base = np.column_stack([x, np.cross(-normal, x), -normal])
            rotation = base @ Rotation.from_rotvec([tip, 0., 0.]).as_matrix()
            projection = (vertices - center) @ x
            width = float(np.ptp(projection))
            # 一侧预留1mm，对称张开覆盖两侧网格支撑面；该几何量不判定松爪成功。
            release = float(2 * (max(-projection.min(), projection.max()) + .001))
            if not 0. < width < release <= open_width:
                continue
            sides = [vertices[np.isclose(projection, e, rtol=0., atol=1e-8)].mean(axis=0)
                     for e in (projection.min(), projection.max())]
            sides = [s - normal * ((s - center) @ normal) for s in sides]
            poses = []
            for offset in offsets:
                pose = np.eye(4)
                pose[:3, :3] = rotation
                pose[:3, 3] = center + offset * normal - rotation @ pad_offset
                span = min(_side_overlap(s, normal, limits, pose, pad_offset, half) for s in sides)
                if span > 0.:
                    poses.append((span, pose))
            if poses:
                span, pose = max(poses, key=lambda item: item[0])
                yield replace(original, candidate_id=f"pad_az{np.rad2deg(azimuth):.3f}_tip{np.rad2deg(tip):.3f}",
                              tcp_pose_world=pose, closing_width_m=width,
                              parameters={**original.parameters, "tip_x_rad": float(tip),
                                          "pad_span_m": float(span), "release_width_m": release})
