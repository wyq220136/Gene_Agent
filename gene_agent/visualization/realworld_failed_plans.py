"""读取已保存的失败路径和IK候选；不求解、不查询碰撞、不制造路径。"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from gene_agent.feedback.failure_location import failure_paths, failed_motion_stage, path_failure_location
from gene_agent.visualization.failure_log import failure_log_lines


COLORS = {'ik': (255, 35, 145), 'scene': (255, 35, 20),
          'self': (175, 70, 255), 'joint': (255, 180, 30),
          'constraint': (255, 160, 30),
          'unknown': (40, 100, 255)}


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


def resolved_task_failure(root, failure):
    """旧任务摘要丢失 stage 时，读取同一失败阶段的归档；不改写历史 run。"""
    from gene_agent.feedback.failure_archive import read_reference
    failure = dict(failure)
    details = dict(failure.get('details') or {})
    stage = failed_motion_stage(details)
    name = details.get('stage_name')
    if stage is None and failure.get('step_id') and name:
        reference = f"{failure['step_id']}/{name}/stage.json"
        saved = read_reference(root, reference) or {}
        if saved.get('success') is False and failed_motion_stage(saved) is not None:
            details.update(stage=saved['stage'], stage_result_ref=reference)
            stage = failed_motion_stage(details)
    if stage is None or stage['result'].get('success') is not False:
        return failure
    failure['details'] = details
    result = stage['result']; cause = result.get('failure') or {}
    phase = failure.get('phase_id') or failure.get('message')
    if failure.get('code') == 'motion_planning_failed' and cause.get('kind'):
        failure['code'] = cause['kind']
        failure['phase_id'] = phase
        failure['message'] = str(phase) + ': ' + str(cause.get('summary') or '运动规划失败')
    origin = (cause.get('details') or {}).get('failure_origin')
    previous = failure.get('failure_origin') or {}
    if origin and (not previous or previous.get('exception_type') == 'PlanningFailed'):
        if previous:
            failure['propagation_origin'] = previous
        failure['failure_origin'] = origin
    return failure


def viewer_failures(root, known):
    """完整预览只在任务停止后展示本次失败阶段，候选淘汰不触发报错。"""
    report = {}
    if root is not None:
        path = Path(root)/'task_result.json'
        try:
            stat = path.stat(); report = _read_saved(str(path), stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError):
            pass
        # 每次跟随刷新均以当前任务结果为准，清除旧索引及候选扫描造成的误报。
        if report.get('mode') == 'plan_only' and not report.get('first_failure'):
            return []
    from gene_agent.visualization.error_visualization import normalized_viewer_failures
    rows = normalized_viewer_failures(root, known) if root is not None else list(known)
    seen = {row.get('plan_ref') for row in rows}
    if root is None:
        return rows
    root = Path(root)
    failure = {}
    # 外层 Python 异常没有失败 MotionResult，也要保留最后保存的场景和原始报错。
    path = root/'task_result.json'
    try:
        stat = path.stat(); report = _read_saved(str(path), stat.st_mtime_ns, stat.st_size)
        failure = resolved_task_failure(root, report.get('first_failure') or {})
        if (failure and report.get('mode') == 'plan_only'
                and not any(row.get('error_id') == 'task_failure' for row in rows)):
            state = report.get('predicted_final') or {}
            rows.append(dict(phase_id=failure.get('phase_id') or failure.get('step_id') or 'initial',
                error_id='task_failure', result_ref='task_result.json', terminal=True,
                summary={'conclusion':failure.get('message') or failure.get('code')},
                raw_motion_result={**failure, 'failure_category':failure.get('code')},
                failure_state=True, qpos_snapshot=state.get('qpos'),
                start_joint_names=state.get('joint_names'),
                start_joint_positions_rad=state.get('joint_positions_rad')))
    except (OSError, ValueError):
        pass
    for path in sorted([*root.rglob('plan.json'), *root.rglob('stage.json')]):
        relative = str(path.relative_to(root))
        if 'initial_scene' in path.relative_to(root).parts or relative in seen:
            continue
        try:
            stat = path.stat(); saved = _read_saved(str(path), stat.st_mtime_ns, stat.st_size)
            from gene_agent.feedback.failure_contract import raw_motion_result
            raw = raw_motion_result(saved)
            if raw.get('success') is not False:
                continue
            result_path = path.with_name('result.json')
            result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else {}
            stage = failed_motion_stage(saved) or {}
            request = stage.get('request') or {}
            start = request.get('start') or {}
            evidence = raw.get('failure_evidence') or {}
            kinematics = raw.get('target_kinematics') or {}
            target = (result.get('effective_tcp_pose_world') or evidence.get('target')
                      or kinematics.get('target_tcp_pose_world') or (request.get('target') or {}).get('matrix')
                      or saved.get('target_world_tcp'))
            if target is None and not failure_paths(raw) and not raw.get('raw_error'):
                continue
            from gene_agent.feedback.motion_diagnostics import summarize_motion_failure
            phase = result.get('phase_id') or str(path.parent.relative_to(root))
            terminal = phase == failure.get('phase_id')
            if stage.get('name') and stage['name'] != saved.get('stage_name'):
                phase += '/' + stage['name']
            if result.get('planning_role') == 'branch_probe':
                phase += '（失败筛选分支）'
            rows.append(dict(phase_id=phase, plan_ref=relative,
                result_ref=relative if not result_path.is_file() else str(result_path.relative_to(root)),
                target_tcp_pose_world=target, terminal=terminal,
                start_joint_names=result.get('start_joint_names') or evidence.get('start_joint_names') or raw.get('joint_names') or start.get('joint_names'),
                start_joint_positions_rad=result.get('start_joint_positions_rad') or evidence.get('start_joint_positions_rad') or start.get('positions_rad'),
                raw_motion_result=raw, summary=summarize_motion_failure(raw).to_dict()))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    if report.get('mode') == 'plan_only':
        # 前面已成功的任务阶段不能因后续失败重新出现在报错和失败轨迹中。
        step = (report.get('first_failure') or {}).get('step_id')
        if step:
            rows = [row for row in rows if row.get('error_id') == 'task_failure'
                    or any(str(row.get(key) or '').split('/', 1)[0] == step
                           for key in ('phase_id', 'plan_ref', 'result_ref'))]
    return rows


def failed_plan_entries(root, failures):
    rows = []
    for failure in failures:
        source = failure.get('plan_ref') or failure['result_ref']
        raw = failure.get('raw_motion_result') or {}
        if root is not None and not failure.get('failure_state'):
            from gene_agent.feedback.failure_archive import read_reference
            from gene_agent.feedback.failure_contract import raw_motion_result
            saved = read_reference(root, source)
            if saved:
                raw = raw_motion_result(saved)
        saved_paths = [path for path in failure_paths(raw) if path.get('synthetic') is not True]
        evidence = {**(raw.get('failure_evidence') or {}), 'returned_paths': saved_paths}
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
            terminal=failure.get('terminal'),
            joint_names=names, failure_summary=summary, raw_motion_result=raw,
            phase_id=failure.get("phase_id"), target_kinematics=failure.get("target_kinematics"),
            base_qpos_snapshot=failure.get('qpos_snapshot') if failure.get('failure_state') else phase_qpos,
            start_positions_rad=failure.get('start_joint_positions_rad') or (),
            failure_annotations=[], failed=True)
        if failure.get('failure_state') and failure.get('qpos_snapshot') is not None and names:
            rows.append(dict(common, entry_kind='failed_state',
                label=f"{failure['phase_id']} · 异常停止状态（非轨迹）",
                positions_rad=np.asarray([failure['start_joint_positions_rad']], dtype=float),
                qpos_samples=np.asarray([failure['qpos_snapshot']], dtype=float),
                times_s=np.array([0.]), time_source='saved',
                failure_annotations=[dict(sample_index=0, kind='unknown',
                    text=(failure.get('summary') or {}).get('conclusion') or '任务失败')],
                failure_note='任务在此阶段停止。'))
            continue
        code = str(raw.get('failure_category') or summary.get('raw_category') or '')
        ik_failed = (code in {'goal_ik_no_solution', 'ik_pose_not_converged'}
                     or (raw.get('failure_detail') or {}).get('stage') == 'goal_ik')
        reason, kind = collision_reason(summary)
        target_annotations = []
        if target is not None:
            target_annotations.append(dict(position_world_m=target[:3, 3],
                tcp_pose_world=target, marker='gripper',
                text=('目标IK求解失败' if ik_failed else '失败请求的目标TCP'),
                kind='ik' if ik_failed else 'unknown', label_offset_m=[0., 0., .07]))
        start = _matrix((failure.get('target_kinematics') or raw.get('target_kinematics') or {}).get('start_tcp_pose_world'))
        if summary.get('kind') == 'confirmed_invalid_start' and start is not None:
            target_annotations.append(dict(position_world_m=start[:3, 3],
                tcp_pose_world=start, marker='gripper',
                text='起点：'+(reason or '约束失败，归属未记录'), kind=kind))
            target_annotations.extend(collision_sphere_annotations(evidence.get('start') or {}, '起点'))
        if target is not None:
            rows.append(dict(common, entry_kind='failed_target',
                label=f"{failure['phase_id']} · " + ('失败目标（路径另列）' if evidence.get('returned_paths') else '目标（无轨迹）'),
                failure_annotations=target_annotations,
                has_returned_paths=bool(evidence.get('returned_paths')),
                failure_note=f"{failure['phase_id']} 规划失败。"))
        for index, path in enumerate(evidence.get('returned_paths') or []):
            if path.get('synthetic') is True:
                continue  # 诊断关节插值不是真实返回路径，更不能作为失败后的动作。
            q = np.asarray(path.get('positions_rad', ()), dtype=float)
            if q.ndim != 2 or q.shape[1] != len(names) or not len(q) or not np.isfinite(q).all():
                continue
            invalid = path.get('first_invalid_waypoint')
            check = path.get('collision') or {}
            text, kind = collision_reason(check)
            annotations = []
            if isinstance(invalid, int) and 0 <= invalid < len(q):
                annotations.append(dict(sample_index=invalid, kind=kind,
                    tcp_pose_world=path.get('first_invalid_tcp_pose_world'),
                    marker='gripper',
                    text=('首个已抽查无效点' if 'sampled' in str(path.get('check_scope', '')) else '首个无效点')
                    + f' index={invalid}（第{invalid+1}帧）：' + (text or '未通过关节配置约束检查')))
            for sample, valid in enumerate(path.get('waypoint_validity') or []):
                if valid is False and sample != invalid and sample < len(q):
                    annotations.append(dict(sample_index=sample, kind='unknown',
                        marker='gripper',
                        text=f'点 index={sample} 未通过关节配置约束检查'))
            for sample, valid in zip(path.get('checked_waypoint_indices') or [], path.get('checked_validity') or []):
                if valid is False and sample != invalid and 0 <= sample < len(q):
                    annotations.append(dict(sample_index=sample, kind='unknown',
                        marker='gripper',
                        text=f'抽查点 index={sample} 未通过关节配置约束检查'))
            annotations.extend(collision_sphere_annotations(check, f'路径 #{path.get("trajectory_index", index)}/点 #{invalid}'))
            # 原位旋转形状拒绝并不证明碰撞；按同一条已保存路径标出最大偏移点。
            if raw.get('status') == 'pivot_path_rejected' and path.get('positions_rad') == raw.get('positions_rad'):
                bad_index, reason = path_failure_location(raw, path)
                if bad_index is not None and invalid is None:
                    annotations.append(dict(sample_index=bad_index, marker='gripper', kind='constraint',
                        text=f'点 index={bad_index}：{reason}'))
            times = np.asarray(path.get('times_s', ()), dtype=float)
            measured_times = times.shape == (len(q),) and np.isfinite(times).all()
            rejection = text or raw.get('message') or '未记录具体归属'
            rows.append(dict(common, entry_kind='failed_trajectory',
                label=f"{failure['phase_id']} · 诊断路径 #{path.get('trajectory_index', index)}（未执行，{len(q)}点） · {rejection}",
                positions_rad=q, times_s=times if measured_times else np.arange(len(q), dtype=float),
                time_source='saved' if measured_times else 'sample_index',
                failure_annotations=annotations, invalid_sample_index=invalid,
                diagnostic_path_index=path.get('trajectory_index', index),
                tcp_path_world_m=path.get('tcp_path_world_m'),
                failure_note=f"来源 {source}；cuRobo状态 {raw.get('status') or '未记录'}；拒绝原因：{rejection}。"
                    '后端候选路径未执行。'))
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
                    tcp_pose_world=fk, marker='gripper',
                    text=f"IK候选 {seed.get('index')}：{text}", label_offset_m=[0., 0., -.03]))
            annotations.extend(collision_sphere_annotations(check, f'IK候选 #{seed.get("index")}'))
            rows.append(dict(common, entry_kind='failed_candidate',
                label=f"{failure['phase_id']} · 失败IK候选 {seed.get('index')} · {text}",
                positions_rad=q[None, :], times_s=np.array([0.]), time_source='sample_index',
                failure_annotations=annotations, fk_tcp_pose_world=fk,
                failure_note='只有一个失败IK关节候选，未生成路径、未执行。',
                candidate_errors={k:seed.get(k) for k in ('position_error_m', 'rotation_error_rad',
                    'constraint_feasible', 'tcp_pose_converged')}))
    return rows


def collision_sphere_annotations(check, label):
    """半径、球心和碰撞归属均来自同一次检查，不能跨路径借用。"""
    annotations = []
    for sphere in check.get('robot_collision_spheres_world') or []:
        types = sphere.get('collision_types') or []
        if not types or sphere.get('center_world_m') is None:
            continue
        annotations.append(dict(position_world_m=sphere['center_world_m'],
            kind='scene' if 'scene_collision' in types or 'scene' in types else 'self',
            marker='collision_sphere', radius_m=sphere.get('radius_m'),
            text=f"{label} · {sphere.get('link', '')}/球 #{sphere.get('sphere_index', '?')}："
                + ', '.join(types) + (' / '+', '.join(map(str, sphere['colliding_obstacles']))
                    if sphere.get('colliding_obstacles') else '')
                + ('；旧记录缺少半径，仅标注球心' if sphere.get('radius_m') is None else '')))
    return annotations


def selected_failure_entries(root, failures, selected):
    """任务停止状态与底层失败请求只展示一份；诊断路径不追加到执行过程。"""
    chosen = [selected]
    if selected.get('failure_state'):
        phase = selected.get('phase_id') or ''
        children = [row for row in failures if not row.get('failure_state')
                    and (row.get('phase_id') == phase or str(row.get('phase_id', '')).startswith(phase+'/'))]
        if children:
            chosen = children
    entries, seen = [], set()
    for row in failed_plan_entries(root, chosen):
        key = (row['entry_kind'], row.get('phase_id'), row.get('diagnostic_path_index'),
               np.asarray(row.get('positions_rad', ())).tobytes(),
               str(row.get('target_tcp_pose_world')))
        if key not in seen:
            entries.append(row)
            seen.add(key)
    return entries


def show_failure_annotations(app, row, points=None, *, prefix='/unified/planning_evidence'):
    """标注保存在日志里的失败点；坐标缺失时仅用该点关节做FK显示。"""
    for handle in getattr(app, 'plan_failure_handles', []):
        handle.remove()
    app.plan_failure_handles = []
    annotations = (row or {}).get('failure_annotations', ())
    poses = failure_waypoint_poses(app, row, annotations) if row else {}
    from gene_agent.visualization.curobo_failure import _fork_segments
    from gene_agent.visualization.realworld_pick_debug import _add_line_segments_compat
    for index, annotation in enumerate(annotations):
        pose = _matrix(annotation.get('tcp_pose_world'))
        point = annotation.get('position_world_m')
        sample = annotation.get('sample_index')
        if pose is None and annotation.get('marker') != 'collision_sphere':
            pose = poses.get(sample)
        if point is None and pose is not None:
            point = pose[:3, 3]
        if point is None and points is not None and isinstance(sample, int) and sample < len(points):
            point = points[sample]
        if point is None:
            continue
        point = np.asarray(point, dtype=float)
        node = f'{prefix}/point_{index}'
        color = COLORS[annotation.get('kind', 'unknown')]
        if annotation.get('marker') == 'collision_sphere':
            radius = annotation.get('radius_m')
            if _finite(radius) and radius > 0:
                app.plan_failure_handles.append(app.server.scene.add_icosphere(node+'/collision_sphere',
                    position=point, radius=float(radius), color=color, opacity=.45))
        elif pose is not None:
            segments = np.asarray(_fork_segments(pose))
            segments = pose[:3, 3] + 1.8*(segments-pose[:3, 3])
            app.plan_failure_handles.append(_add_line_segments_compat(app.server.scene, node+'/gripper',
                points=segments, colors=color,
                thickness=.010, thickness_units='world'))
        app.plan_failure_handles.append(app.server.scene.add_label(node+'/label', annotation['text'],
            position=point+annotation.get('label_offset_m', [0., 0., .018])))


def failure_waypoint_poses(app, row, annotations):
    """只对有标注的具名关节样本做 FK；不修改回放状态，不重新求解 IK/碰撞。"""
    import mujoco
    positions = row.get('positions_rad')
    names = row.get('joint_names') or ()
    if positions is None or not names or not hasattr(app, 'model'):
        return {}
    sites = getattr(app, 'scene', {}).get('robot_metadata', {}).get('tcp_sites', {})
    group = next((key for key in sites if names[0].startswith(key+'_')), None)
    if group is None:
        return {}
    samples = sorted({a['sample_index'] for a in annotations
                      if isinstance(a.get('sample_index'), int) and 0 <= a['sample_index'] < len(positions)
                      and a.get('marker') != 'collision_sphere'})
    data = mujoco.MjData(app.model)
    base = row.get('base_qpos_snapshot')
    base = np.asarray(app.base_qpos if base is None else base)
    if base.shape != data.qpos.shape:
        return {}
    from gene_agent.visualization.realworld_pick_debug import apply_trajectory_frame
    poses = {}
    for index in samples:
        apply_trajectory_frame(app.model, data, row, index, base)
        site = data.site(sites[group])
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = site.xmat.reshape(3, 3), site.xpos
        poses[index] = pose
    return poses


def failure_info(row):
    if not row.get('failed'):
        return ''
    annotations = '\n\n'.join(a['text'] for a in row.get('failure_annotations', ()))
    errors = row.get('candidate_errors')
    if errors:
        annotations += '\n\n候选误差/约束：`'+json.dumps(errors, ensure_ascii=False)+'`'
    return '\n\n**失败记录，未执行**：'+row.get('failure_note', '')+'\n\n'+detailed_failure_markdown(row)+'\n\n'+annotations


def primary_failure_index(root, rows):
    """优先实际终止请求，不把恢复过程中淘汰的候选当作最终失败。"""
    if root is not None:
        from gene_agent.feedback.failure_archive import read_json
        primary = read_json(Path(root)/'failure_index.json').get('primary_error_id')
        if primary:
            match = next((i for i, row in enumerate(rows) if row.get('error_id') == primary), None)
            if match is not None:
                return match
    return next((i for i, row in enumerate(rows) if row.get('terminal') is True), 0)


def _finite(value):
    import math
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def failure_reason_label(row):
    """3D目标旁的短原因；精确位姿伸展界与带容差可行性分别陈述。"""
    raw = row.get('raw_motion_result') or {}
    nested = failed_motion_stage(raw.get('details') or {})
    if nested is not None:
        from gene_agent.feedback.failure_contract import raw_motion_result
        return failure_reason_label(dict(raw_motion_result=raw_motion_result(nested['result'])))
    summary = row.get('summary') or row.get('failure_summary') or {}
    kin = row.get('target_kinematics') or raw.get('target_kinematics') or {}
    reach = kin.get('reach_envelope') or {}
    excess = reach.get('exact_target_excess_m')
    if reach.get('exact_target_outside_envelope') is True and _finite(excess):
        return f'精确目标超出模型伸展界 {excess*1000:.2f} mm。'
    for path in failure_paths(raw):
        index, reason = path_failure_location(raw, path)
        if index is not None:
            return f'点 index={index} {reason}。'
    if raw.get('failure_category') in {'goal_ik_no_solution', 'ik_pose_not_converged', 'ik_constraint_rejected'}:
        return '目标位姿的IK求解失败。'
    detail = raw.get('failure_detail') or {}
    return str(detail.get('human_summary') or summary.get('conclusion') or
               raw.get('message') or raw.get('status') or '规划失败。')


def detailed_failure_markdown(row):
    """只格式化已保存数值；不求解，不把后端标志解释成已确认碰撞。"""
    raw = row.get('raw_motion_result') or {}
    summary = row.get('summary') or row.get('failure_summary') or {}
    evidence = raw.get('failure_evidence') or {}
    goal = evidence.get('goal') or {}
    ik = raw.get('ik_diagnostic') or goal.get('ik') or {}
    detail = raw.get('failure_detail') or {}
    kin = row.get('target_kinematics') or raw.get('target_kinematics') or {}
    reach = kin.get('reach_envelope') or {}
    lines = ['### 具体失败原因', '**'+str(row.get('phase_id', '未记录阶段'))+'**', failure_reason_label(row)]
    code = detail.get('reason_code') or summary.get('detailed_reason_code')
    if code: lines.append('原因码：`'+str(code)+'`')
    lines.append('````text\n'+'\n'.join(failure_log_lines(row))+'\n````')
    count = ik.get('seed_count', summary.get('ik_seed_count'))
    accepted = ik.get('successful_seed_count', summary.get('ik_success_count'))
    if count is not None and accepted is not None:
        lines.append(f'后端接受了 **{accepted}/{count}** 个 IK 候选。')
    if ik.get('seeds'):
        passed = [str(s.get('index')) for s in ik['seeds'] if s.get('tcp_pose_converged') is True]
        if passed:
            lines.append('候选 **'+', '.join(passed)+'** 的 TCP FK 误差满足位姿容差。')
    seed = ik.get('selected_seed_index', summary.get('selected_seed_index'))
    chosen = next((s for s in ik.get('seeds', []) if s.get('index') == seed), {})
    pos = chosen.get('position_error_m', summary.get('best_position_error_m'))
    rot = chosen.get('rotation_error_rad', summary.get('best_rotation_error_rad'))
    ptol = ik.get('position_tolerance_m', summary.get('position_tolerance_m'))
    rtol = ik.get('rotation_tolerance_rad', summary.get('rotation_tolerance_rad'))
    if _finite(pos):
        text = f'选中候选 {seed} 的独立 TCP 位置误差：**{pos*1000:.3f} mm**'
        if _finite(ptol): text += f'；阈值 **{ptol*1000:.3f} mm**'
        lines.append(text+'。')
    if _finite(rot):
        text = f'选中候选姿态误差：{rot*180/np.pi:.3f}°'
        if _finite(rtol): text += f'；阈值 {rtol*180/np.pi:.3f}°'
        lines.append(text+'。')
    required, maximum = reach.get('required_shoulder_wrist_m'), reach.get('max_shoulder_wrist_m')
    if _finite(required) and _finite(maximum):
        lines.append(f'精确目标肩—腕距离 **{required*1000:.3f} mm**；模型最大 **{maximum*1000:.3f} mm**。')
        bound = reach.get('tolerance_target_outside_envelope')
        if bound is True: lines.append('目标在允许的位姿容差内仍超出模型伸展范围。')
    start = evidence.get('start') or {}
    if start.get('checked'):
        def flag(k): return '是' if start.get(k) is True else '否' if start.get(k) is False else '未记录'
        lines.append('失败起点检查：场景碰撞='+flag('scene_collision')+'，自碰撞='+flag('self_collision')+'，越限='+flag('joint_limit_violation')+'。')
    probe = goal.get('world_obstruction_probe') or {}
    if probe.get('world_collision_disabled_for_probe') is True:
        lines.append('关闭世界障碍的 IK 对照：'+('成功' if probe.get('relaxed_ik_success') is True else
            '仍失败' if probe.get('relaxed_ik_success') is False else '未记录结果')+'；保留自碰撞和关节限位。')
    reason, _ = collision_reason(summary)
    if reason: lines.append('已记录约束归属：'+reason)
    for fact in summary.get('diagnostic_facts') or evidence.get('facts') or []:
        lines.append('- '+str(fact))
    reference = row.get('plan_ref') or row.get('result_ref') or row.get('source')
    if reference: lines.append('原始证据：`'+str(reference)+'`')
    return '\n\n'.join(lines)
