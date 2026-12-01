"""门目标的只读运动学证据；不参与规划接受条件，不调用设备或补充 IK。"""
from __future__ import annotations
import numpy as np


def reach_envelope(shoulder, wrist_offset_tcp, target, arm_length_m,
                   position_tolerance_m=None, rotation_tolerance_rad=None):
    """肩腕两段链必要条件；容差界只用来排除，不能证明 IK/碰撞可行。"""
    target = np.asarray(target, float)
    offset = np.asarray(wrist_offset_tcp, float)
    v = target[:3, 3] - np.asarray(shoulder, float)
    length, radius = float(np.linalg.norm(offset)), float(np.linalg.norm(v))
    wanted = target[:3, :3] @ offset
    required = float(np.linalg.norm(v - wanted))
    result = dict(method='shoulder_wrist_triangle_inequality',
        max_shoulder_wrist_m=float(arm_length_m), required_shoulder_wrist_m=required,
        exact_target_excess_m=max(0., required-arm_length_m),
        exact_target_outside_envelope=required > arm_length_m + 1e-5,
        tolerance_feasibility='unknown; necessary bound only',
        shoulder_world_m=np.asarray(shoulder).tolist(),
        target_wrist_world_m=(target[:3, 3]-wanted).tolist(),
        wrist_offset_tcp_m=offset.tolist())
    if position_tolerance_m is not None and rotation_tolerance_rad is not None and length > 0 and radius > 0:
        angle = float(np.arccos(np.clip(v @ wanted / (radius*length), -1., 1.)))
        lower = max(0., float(np.sqrt(max(0., radius**2+length**2-
            2*radius*length*np.cos(max(0., angle-rotation_tolerance_rad)))))-position_tolerance_m)
        result.update(min_required_with_tolerances_m=lower,
            tolerance_envelope_margin_m=float(arm_length_m-lower),
            tolerance_target_outside_envelope=lower > arm_length_m + 1e-5)
    return result


def inspect_door_kinematics(scene, target, raw):
    """使用正式冻结模型的 FK/Jacobian；每次失败一次，不运行 mj_step。"""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(scene['scene_xml_path']))
    data = mujoco.MjData(model)
    data.qpos[:] = scene['snapshot']['qpos_snapshot']
    mujoco.mj_forward(model, data)
    group = scene['snapshot']['active_group']
    names = scene['robot_metadata']['joint_groups'][group]
    sid = model.site(scene['robot_metadata']['tcp_sites'][group]).id
    dofs = [int(model.joint(n).dofadr[0]) for n in names]
    ik = raw.get('ik_diagnostic') or {}
    result = dict(source='frozen_scene_fk_jacobian', diagnostic_only=True,
                  snapshot_sha256=scene['snapshot']['snapshot_sha256'],
                  target_tcp_pose_world=np.asarray(target).tolist())
    start = np.eye(4)
    start[:3, :3] = data.site_xmat[sid].reshape(3, 3)
    start[:3, 3] = data.site_xpos[sid]
    result['start_tcp_pose_world'] = start.tolist()
    # 只对本项目七轴 Realman 的肩/肘/腕布局给出该链的必要界。
    if len(names) == 7 and all(model.body(f'{group}_link_{i}').id >= 0 for i in (2, 4, 6)):
        shoulder = data.body(f'{group}_link_2').xpos.copy()
        wrist = data.body(f'{group}_link_6').xpos.copy()
        elbow = data.body(f'{group}_link_4').xpos.copy()
        length = np.linalg.norm(elbow-shoulder)+np.linalg.norm(wrist-elbow)
        offset = start[:3, :3].T @ (start[:3, 3]-wrist)
        invariant = True
        for name in names[-2:]:
            adr = int(model.joint(name).qposadr[0])
            original = data.qpos[adr]
            data.qpos[adr] += .1
            mujoco.mj_forward(model, data)
            trial = data.site_xmat[sid].reshape(3, 3).T @ (data.site_xpos[sid]-data.body(f'{group}_link_6').xpos)
            invariant &= bool(np.allclose(trial, offset, atol=1e-5, rtol=0))
            data.qpos[adr] = original
        mujoco.mj_forward(model, data)
        if invariant:
            result['reach_envelope'] = reach_envelope(shoulder, offset, target, length,
                ik.get('position_tolerance_m'), ik.get('rotation_tolerance_rad'))
    selected = next((s for s in ik.get('seeds', []) if s.get('index') == ik.get('selected_seed_index')), {})
    configurations = [('start', None), ('selected_failed_candidate', selected.get('joint_positions_rad'))]
    for label, values in configurations:
        if label != 'start' and values is None:
            continue
        if values is not None:
            for name, value in zip(names, values):
                data.qpos[model.joint(name).qposadr[0]] = value
            mujoco.mj_forward(model, data)
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        # 平移用米、转动用弧度；保存量纲，避免把条件数解释成绝对安全门限。
        sv = np.linalg.svd(np.vstack((jp[:, dofs], jr[:, dofs])), compute_uv=False)
        result[label] = dict(jacobian_singular_values_m_rad=sv.tolist(),
            jacobian_condition_number=None if sv[-1] < 1e-12 else float(sv[0]/sv[-1]),
            joint_limit_margin_rad=[float(min(data.qpos[model.joint(n).qposadr[0]]-model.jnt_range[model.joint(n).id, 0],
                model.jnt_range[model.joint(n).id, 1]-data.qpos[model.joint(n).qposadr[0]])) for n in names])
    return result
