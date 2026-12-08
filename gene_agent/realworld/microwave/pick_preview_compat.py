"""Pick 组合轨迹的来源核对与预览适配；独立和完整任务共用。"""
from dataclasses import replace

import numpy as np

from gene_agent.motion.model import motion_request_from_dict, motion_result_from_dict
from gene_agent.skills.runtime.planning import SkillStage


def prepare_approach_preview(stage):
    """核对真实子段，返回保留 composite 来源的父阶段与 cuRobo 显示段。

    这里只核对规划记录的身份和拼接格式，不增加感知、碰撞或物理误差门限。
    原 planner 记录不修改；父 ID 的兼容映射留在独立预览记录中。
    """
    request, result = stage.request, stage.result
    if (stage.name != 'approach' or stage.status != 'planned' or request is None
            or result is None or not result.success or result.backend != 'composite'
            or request.operation.value != 'linear_tcp' or result.operation != request.operation
            or result.trajectory is None):
        raise ValueError('Pick 预览需要成功的组合 approach 记录')
    audit = stage.details.get('standalone_pick_preview')
    # 新 producer 保留父请求身份；旧日志的 :composite 只在完整来源核对后映射。
    if result.request_id not in (request.request_id, request.request_id + ':composite'):
        raise ValueError('组合 approach 的父请求与结果身份不同')
    original_id = (audit or {}).get('original_result_request_id', result.request_id)
    composition = stage.details.get('approach_composition') or {}
    rows = composition.get('segments', ())
    phases = [row.get('phase') for row in rows]
    if (composition.get('composition') != 'strict_pivot_then_contact_linear'
            or phases not in (['approach_translate'], ['approach_align', 'approach_translate'])
            or composition.get('contract_start') != request.start.to_dict()
            or composition.get('contract_target') != request.target.to_dict()):
        raise ValueError('组合 approach 缺少原始父合同或合法的子段顺序')

    leaves = []
    for index, row in enumerate(rows):
        child_request = motion_request_from_dict(row['request'])
        child_result = motion_result_from_dict(row['result'])
        pivot = row['phase'] == 'approach_align'
        suffix, operation = (':align', 'pivot_tcp') if pivot else (':translate', 'linear_tcp')
        if (child_request.request_id != request.request_id + suffix
                or child_result.request_id != child_request.request_id
                or child_request.operation.value != operation
                or child_result.operation != child_request.operation
                or child_request.group != request.group
                or child_request.planner_mode != request.planner_mode
                or child_result.planner_mode != request.planner_mode
                or not child_result.success or child_result.backend != 'curobo'
                or child_result.trajectory is None or child_result.goal_state is None):
            raise ValueError('组合 approach 子段没有匹配的真实 cuRobo 成功结果')
        leaves.append(SkillStage(row['phase'], 'planned', child_request.target,
            child_request, child_result, {'standalone_pick_preview': {
                'parent_request_id': request.request_id, 'segment_index': index}}))
    for previous, following in zip(leaves, leaves[1:]):
        if previous.result.goal_state != following.request.start:
            raise ValueError('组合 approach 子段交接合同不同')
    if (leaves[0].request.start != request.start
            or leaves[-1].request.target.to_dict() != request.target.to_dict()
            or leaves[-1].request.scene != request.scene
            or leaves[-1].request.collision_policy != request.collision_policy
            or leaves[-1].result.goal_state != result.goal_state):
        raise ValueError('组合 approach 的父子合同不同')
    hashes = [leaf.request.scene.snapshot_sha256 for leaf in leaves]
    if result.metrics.get('segment_scene_sha256') != hashes:
        raise ValueError('组合 approach 的子段场景记录不同')

    # 精确复用 producer 的拼接规则；不把 composite 伪标成单次 cuRobo 求解。
    trajectory = result.trajectory
    names = tuple(trajectory.joint_names)
    positions = times = None
    for leaf in leaves:
        child = leaf.result.trajectory
        q, ts = np.asarray(child.positions_rad), np.asarray(child.times_s)
        if (tuple(child.joint_names) != names or q.ndim != 2
                or q.shape != (len(ts), len(names)) or len(ts) < 2
                or not np.isfinite(q).all() or not np.isfinite(ts).all()
                or np.any(np.diff(ts) <= 0)):
            raise ValueError('组合 approach 子轨迹格式无效')
        if positions is None:
            positions, times = q, ts - ts[0]
        else:
            # 与共享 producer 原有的交界合同相同；不能让被去重的首帧逃过来源核对。
            if float(np.max(np.abs(q[0]-positions[-1]))) > 1e-5:
                raise ValueError('组合 approach 子轨迹交界与原拼接合同不同')
            times = np.concatenate((times, times[-1] + ts[1:] - ts[0]))
            positions = np.concatenate((positions, q[1:]), axis=0)
    if (not np.array_equal(positions, np.asarray(trajectory.positions_rad))
            or not np.array_equal(times, np.asarray(trajectory.times_s))):
        raise ValueError('组合 approach 父轨迹与原始子段拼接不同')
    normalized = replace(stage,
        result=replace(result, request_id=request.request_id),
        details={**stage.details, 'standalone_pick_preview': {
            'original_result_request_id': original_id,
            'parent_request_id': request.request_id,
            'source_backend': 'composite',
            'segment_request_ids': [leaf.request.request_id for leaf in leaves],
            'trajectory_unchanged': True}})
    return normalized, leaves
