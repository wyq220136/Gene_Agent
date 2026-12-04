"""读取已保存的失败路径和IK候选；不求解、不查询碰撞、不制造路径。"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


COLORS = {'ik': (255, 65, 165), 'scene': (255, 65, 45),
          'self': (175, 70, 255), 'joint': (255, 180, 30),
          'unknown': (155, 155, 155)}


def collision_reason(check):
    """feasible=False不能单独证明碰撞；只消费明确的逐项标志。"""
    check = check or {}
    reasons, kinds = [], []
    for field, text, kind in [('scene_collision', '场景碰撞', 'scene'),
            ('self_collision', '自碰撞', 'self'),
            ('joint_limit_violation', '关节越限', 'joint')]:
        if check.get(field) is True:
            reasons.append(text); kinds.append(kind)
    obstacles = check.get('colliding_obstacles') or []
    if obstacles and check.get('scene_collision') is True:
        reasons.append('障碍：' + ', '.join(map(str, obstacles)))
    return '；'.join(reasons), (kinds[0] if kinds else 'unknown')


@lru_cache(maxsize=64)
def _read_saved(path, mtime_ns, size):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _matrix(value):
    try:
        result = np.asarray(value, dtype=float)
        return result if result.shape == (4, 4) and np.isfinite(result).all() else None
    except (TypeError, ValueError):
        return None


def viewer_failures(root, known):
    """Viewer包含失败筛选分支；不改变终端只报实际停止点的契约。"""
    from gene_agent.visualization.error_visualization import normalized_viewer_failures
    rows = normalized_viewer_failures(root, known) if root is not None else list(known)
    seen = {row.get('plan_ref') for row in rows}
    if root is None:
        return rows
    root = Path(root)
    for path in sorted(root.rglob('plan.json')):
        relative = str(path.relative_to(root))
        if 'initial_scene' in path.relative_to(root).parts or relative in seen:
            continue
        try:
            stat = path.stat();raw = _read_saved(str(path), stat.st_mtime_ns, stat.st_size)
            if raw.get('success') is not False:
                continue
            result_path = path.with_name('result.json')
            result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else {}
            evidence = raw.get('failure_evidence') or {}
            kinematics = raw.get('target_kinematics') or {}
            target = result.get('effective_tcp_pose_world') or evidence.get('target') or kinematics.get('target_tcp_pose_world')
            if target is None and not evidence.get('returned_paths'):
                continue
            from gene_agent.feedback.motion_diagnostics import summarize_motion_failure
            phase = result.get('phase_id') or str(path.parent.relative_to(root))
            if result.get('planning_role') == 'branch_probe':
                phase += '（失败筛选分支）'
            rows.append(dict(phase_id=phase, plan_ref=relative,
                result_ref=str(result_path.relative_to(root)), target_tcp_pose_world=target,
                start_joint_names=result.get('start_joint_names') or evidence.get('start_joint_names') or raw.get('joint_names'),
                start_joint_positions_rad=result.get('start_joint_positions_rad') or evidence.get('start_joint_positions_rad'),
                summary=summarize_motion_failure(raw).to_dict()))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return rows


def failed_plan_entries(root, failures):
    rows = []
    for failure in failures:
        source = failure.get('plan_ref') or failure['result_ref']
        raw = failure.get('raw_motion_result') or {}
        if root is not None:
            from gene_agent.feedback.failure_archive import read_reference
            from gene_agent.feedback.failure_contract import raw_motion_result
            saved = read_reference(root, source)
            if saved:
                raw = raw_motion_result(saved)
        evidence = raw.get('failure_evidence') or {}
        goal = evidence.get('goal') or {}
        ik = raw.get('ik_diagnostic') or goal.get('ik') or {}
        summary = failure.get('summary') or {}
        target = _matrix(failure.get('target_tcp_pose_world'))
        names = tuple(failure.get('start_joint_names') or evidence.get('start_joint_names') or ())
        phase_qpos = None
        if root is not None:
            snapshot = Path(root) / Path(failure['result_ref']).parent / 'collision/collision_snapshot.json'
            try:
                stat = snapshot.stat()
                phase_qpos = _read_saved(str(snapshot), stat.st_mtime_ns, stat.st_size).get('qpos_snapshot')
            except (OSError, ValueError):
                pass
        common = dict(target_tcp_pose_world=target, target_source=source, source=source,
            error_id=failure.get('error_id'),
            joint_names=names, failure_summary=summary,
            base_qpos_snapshot=phase_qpos,
            start_positions_rad=failure.get('start_joint_positions_rad') or (),
            failure_annotations=[], failed=True)
        code = str(raw.get('failure_category') or summary.get('raw_category') or '')
        ik_failed = (code in {'goal_ik_no_solution', 'ik_pose_not_converged'}
                     or (raw.get('failure_detail') or {}).get('stage') == 'goal_ik')
        reason, kind = collision_reason(summary)
        target_annotations = []
        if target is not None:
            target_annotations.append(dict(position_world_m=target[:3, 3],
                text=('目标IK无解（本次求解）' if ik_failed else '失败请求目标；归属见失败点/日志'),
                kind='ik' if ik_failed else 'unknown', label_offset_m=[0., 0., .07]))
        start = _matrix((failure.get('target_kinematics') or raw.get('target_kinematics') or {}).get('start_tcp_pose_world'))
        if summary.get('kind') == 'confirmed_invalid_start' and start is not None:
            target_annotations.append(dict(position_world_m=start[:3, 3],
                text='起点：'+(reason or '约束失败，归属未记录'), kind=kind))
        if target is not None:
            rows.append(dict(common, entry_kind='failed_target',
                label=f"{failure['phase_id']} · " + ('失败目标（路径另列）' if evidence.get('returned_paths') else '目标（无轨迹）'),
                failure_annotations=target_annotations,
                has_returned_paths=bool(evidence.get('returned_paths')),
                failure_note=('未生成可执行路径；没有用关节插值补造路径。' if not evidence.get('returned_paths')
                    else '失败目标；后端返回的失败路径另列。')))
        for index, path in enumerate(evidence.get('returned_paths') or []):
            q = np.asarray(path.get('positions_rad', ()), dtype=float)
            if q.ndim != 2 or q.shape[1] != len(names) or not len(q) or not np.isfinite(q).all():
                continue
            invalid = path.get('first_invalid_waypoint')
            check = path.get('collision') or {}
            text, kind = collision_reason(check)
            annotations = []
            if isinstance(invalid, int) and 0 <= invalid < len(q):
                annotations.append(dict(sample_index=invalid, kind=kind,
                    text=f'首个无效点 index={invalid}（第{invalid+1}帧）：' + (text or '约束失败，归属未记录')))
            for sample, valid in enumerate(path.get('waypoint_validity') or []):
                if valid is False and sample != invalid and sample < len(q):
                    annotations.append(dict(sample_index=sample, kind='unknown',
                        text=f'无效点 #{sample}；归属未记录'))
            for sphere in check.get('robot_collision_spheres_world') or []:
                if sphere.get('collision_types') and sphere.get('center_world_m') is not None:
                    annotations.append(dict(position_world_m=sphere['center_world_m'], kind=kind,
                        text=str(sphere.get('link', '')) + '：' + ', '.join(sphere['collision_types']) +
                            (' / ' + ', '.join(map(str, sphere.get('colliding_obstacles') or []))
                             if sphere.get('colliding_obstacles') else '')))
            times = np.asarray(path.get('times_s', ()), dtype=float)
            measured_times = times.shape == (len(q),) and np.isfinite(times).all()
            rows.append(dict(common, entry_kind='failed_trajectory',
                label=f"{failure['phase_id']} · 失败路径 {path.get('trajectory_index', index)} · {text or '未记录具体归属'}",
                positions_rad=q, times_s=times if measured_times else np.arange(len(q), dtype=float),
                time_source='saved' if measured_times else 'sample_index',
                failure_annotations=annotations, invalid_sample_index=invalid,
                failure_note='cuRobo实际返回的失败候选路径，未执行。仅首个无效点有归属时，其余坏点不冒充同一原因。'))
        for seed in ik.get('seeds') or []:
            if seed.get('success') is True:
                continue
            q = np.asarray(seed.get('joint_positions_rad', ()), dtype=float)
            if q.shape != (len(names),) or not len(q) or not np.isfinite(q).all():
                continue
            fk = _matrix(seed.get('fk_tcp_pose_world'))
            check = seed.get('collision_check') or {}
            reason, kind = collision_reason(check)
            text = reason or ('IK位姿未收敛' if seed.get('tcp_pose_converged') is False
                else 'IK候选未通过；约束归属未记录')
            annotations = list(target_annotations)
            if fk is not None:
                annotations.append(dict(position_world_m=fk[:3, 3], kind=kind if reason else 'ik',
                    text=f"IK候选 {seed.get('index')}：{text}", label_offset_m=[0., 0., -.03]))
            rows.append(dict(common, entry_kind='failed_candidate',
                label=f"{failure['phase_id']} · 失败IK候选 {seed.get('index')} · {text}",
                positions_rad=q[None, :], times_s=np.array([0.]), time_source='sample_index',
                failure_annotations=annotations, fk_tcp_pose_world=fk,
                failure_note='只有一个失败IK关节候选，未生成路径、未执行。',
                candidate_errors={k:seed.get(k) for k in ('position_error_m', 'rotation_error_rad',
                    'constraint_feasible', 'tcp_pose_converged')}))
    return rows


def show_failure_annotations(app, row, points=None):
    """标注保存在日志里的失败点；坐标缺失时仅用该点关节做FK显示。"""
    for handle in getattr(app, 'plan_failure_handles', []):
        handle.remove()
    app.plan_failure_handles = []
    for index, annotation in enumerate((row or {}).get('failure_annotations', ())):
        point = annotation.get('position_world_m')
        sample = annotation.get('sample_index')
        if point is None and points is not None and isinstance(sample, int) and sample < len(points):
            point = points[sample]
        if point is None:
            continue
        point = np.asarray(point, dtype=float)
        prefix = f'/unified/planning_evidence/point_{index}'
        app.plan_failure_handles.extend([
            app.server.scene.add_icosphere(prefix+'/marker', position=point, radius=.009,
                color=COLORS[annotation.get('kind', 'unknown')]),
            app.server.scene.add_label(prefix+'/label', annotation['text'],
                position=point+annotation.get('label_offset_m', [0., 0., .018])),
        ])


def failure_info(row):
    if not row.get('failed'):
        return ''
    annotations = '\n\n'.join(a['text'] for a in row.get('failure_annotations', ()))
    errors = row.get('candidate_errors')
    if errors:
        annotations += '\n\n候选误差/约束：`'+json.dumps(errors, ensure_ascii=False)+'`'
    return '\n\n**失败记录，未执行**：'+row.get('failure_note', '')+'\n\n'+annotations
