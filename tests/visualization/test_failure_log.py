"""日志必须把模块、索引和已证实约束绑定到同一失败点。"""
import json
from types import SimpleNamespace

import numpy as np

from gene_agent.feedback.failure_location import exception_origin, failure_paths
from gene_agent.visualization.failure_log import failure_log_lines
from gene_agent.visualization.realworld_failed_plans import viewer_failures, failed_plan_entries, detailed_failure_markdown
from gene_agent.visualization.realworld_dashboard import RealworldDashboard


def test_sampled_waypoint_keeps_original_index_and_collision_owner():
    raw = dict(diagnostic_trajectories=[dict(trajectory_index=2,
        positions_rad=[[i / 10] for i in range(8)],
        first_invalid_waypoint=6, checked_waypoint_indices=[0, 3, 6],
        checked_validity=[True, True, False], check_scope='sampled_only_not_continuous_path_proof')],
        solver_diagnostic=dict(trajectory_index=2, first_invalid_waypoint=6,
            collision_check=dict(scene_collision=True, self_collision=False,
                colliding_obstacles=['microwave_door'], robot_collision_spheres_world=[
                    dict(link='right_link_6', sphere_index=8, collision_types=['scene'],
                         colliding_obstacles=['microwave_door'])])),
        failure_origin=dict(kind='solver_result', module='gene_agent.motion.curobo.core', function='SynchronousPlanner._solve'))
    row = dict(raw_motion_result=raw, start_joint_names=['q'], source='insert/stage.json')
    text = '\n'.join(failure_log_lines(row))
    assert 'index=6（第7点' in text and '已抽查' in text
    assert '[0.6]' in text and 'microwave_door' in text and 'right_link_6' in text
    assert 'gene_agent.motion.curobo.core.SynchronousPlanner._solve' in text
    assert '点位时间' not in text  # 后端优化结点没有保存时间，不能造出秒数。
    assert 'collision' not in raw['diagnostic_trajectories'][0]  # 展示不改写证据。
    raw['solver_diagnostic']['trajectory_index'] = 0
    assert not failure_paths(raw)[0].get('collision')  # 不把轨迹0的碰撞证据套到轨迹2。


def test_postcheck_point_has_saved_time_and_unknown_reason_is_explicit():
    raw = dict(positions_rad=[[0.], [.2], [.4]], interpolation_dt_s=.025,
        collision_verification=dict(first_invalid_index=1))
    text = '\n'.join(failure_log_lines(dict(raw_motion_result=raw)))
    assert 'index=1（第2点' in text and 't=0.025000 s' in text
    assert '点 index=1 未通过关节配置约束检查' in text
    assert '不能' not in text


def test_optimizer_knots_do_not_borrow_interpolated_path_times():
    raw = dict(positions_rad=[[0.], [.1], [.2]], interpolation_dt_s=.025,
        failure_evidence=dict(returned_paths=[dict(positions_rad=[[0.], [.2]],
            first_invalid_waypoint=1)]))
    assert 'times_s' not in failure_paths(raw)[0]
    assert '点位时间' not in '\n'.join(failure_log_lines(dict(raw_motion_result=raw)))


def test_saved_validity_recovers_bad_index_and_pivot_reports_first_threshold_crossing():
    raw = dict(failure_evidence=dict(returned_paths=[dict(positions_rad=[[0.], [.1], [.2]],
        waypoint_validity=[True, False, True], collision=dict(scene_collision=True,
        colliding_obstacles=['door']))]))
    text = '\n'.join(failure_log_lines(dict(raw_motion_result=raw)))
    assert 'index=1' in text and '发生场景碰撞' in text and 'door' in text
    raw = dict(status='pivot_path_rejected', positions_rad=[[0.], [.1], [.2]],
        tcp_path_world_m=[[0.,0.,0.], [.006,0.,0.], [.5,0.,0.]], interpolation_dt_s=.025,
        pivot_path_metrics=dict(max_excursion_allowed_m=.005, max_path_length_allowed_m=.05))
    text = '\n'.join(failure_log_lines(dict(raw_motion_result=raw)))
    assert 'index=1' in text and '6.000 mm，超过上限 5.000 mm' in text
    assert 't=0.025000 s' in text and '[0.006, 0.0, 0.0]' in text
    assert '未保存' not in text and '不能确认' not in text


def test_ik_failure_reports_goal_without_inventing_a_trajectory():
    target = np.eye(4); target[:3, 3] = [.3, -.2, .5]
    row = dict(raw_motion_result=dict(failure_category='goal_ik_no_solution',
        failure_detail=dict(stage='goal_ik'), failure_evidence=dict(target=target.tolist())))
    text = detailed_failure_markdown(row)
    assert 'IK 失败请求终点' in text and '0.3' in text
    assert 'IK 在上述目标位姿求解失败' in text and 'IK 失败位置 world xyz(m)' in text
    assert '没有可标注' not in text and '不证明' not in text
    assert 'index=0' not in text


def _raise_in_module():
    raise ValueError('bad backend input')


def test_exception_origin_is_throwing_frame_and_stack_reaches_dashboard(tmp_path):
    import traceback
    try:
        _raise_in_module()
    except ValueError as error:
        origin, stack = exception_origin(error), traceback.format_exc()
    assert origin['module'] == __name__ and origin['function'] == '_raise_in_module'
    assert origin['file'] == 'tests/visualization/test_failure_log.py'
    assert origin['line'] > 0
    raw = dict(failure_origin=origin, raw_error=stack)
    app = RealworldDashboard.__new__(RealworldDashboard)
    app.timeline = SimpleNamespace(root=tmp_path)
    app.failures = [dict(phase_id='insert', terminal=False, raw_motion_result=raw)]
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    app._refresh_runtime_log()
    assert '异常抛出模块' in app.runtime_log.content and '_raise_in_module' in app.runtime_log.content
    assert 'ValueError: bad backend input' in app.runtime_log.content
    assert '[WARN] [insert]' in app.runtime_log.content


def test_failed_stage_without_recording_is_discovered_and_rendered(tmp_path):
    origin = dict(kind='solver_result', module='gene_agent.motion.curobo.core', function='SynchronousPlanner._solve')
    raw = dict(success=False, backend='curobo', metrics={}, failure=dict(kind='path_not_found',
        summary='not solved', backend_status='failed', details=dict(failure_origin=origin,
            positions_rad=[[.1], [.2]], interpolation_dt_s=.025,
            collision_verification=dict(first_invalid_index=1,
                collision_diagnostic=dict(self_collision=True)))))
    stage = dict(success=False, stage_name='insert', target_world_tcp=np.eye(4).tolist(),
        stage=dict(request=dict(start=dict(joint_names=['q'], positions_rad=[.1])), result=raw))
    (tmp_path/'stage.json').write_text(json.dumps(stage))
    rows = viewer_failures(tmp_path, [])
    assert len(rows) == 1 and rows[0]['raw_motion_result']['failure_origin'] == origin
    assert rows[0]['terminal'] is False
    path = next(row for row in failed_plan_entries(tmp_path, rows) if row['entry_kind'] == 'failed_trajectory')
    assert path['invalid_sample_index'] == 1
    assert path['failure_annotations'][0]['kind'] == 'self'
    assert path['times_s'].tolist() == [0., .025]
    assert 'index=1' in detailed_failure_markdown(rows[0])


def test_live_candidate_rejection_only_updates_progress_before_task_stops(tmp_path):
    (tmp_path/'task_result.json').write_text(json.dumps(dict(mode='plan_only')))
    (tmp_path/'planning_progress.json').write_text(json.dumps(dict(status='planning',
        step_id='insert_bowl', stage='preplace', stage_status='failed', failure=dict(
            result=dict(success=False, backend='curobo', metrics={}, failure=dict(
                kind='goal_ik_no_solution', summary='no solution', details=dict(
                    failure_category='goal_ik_no_solution', failure_origin=dict(kind='solver_result',
                        module='gene_agent.motion.curobo.core', function='SynchronousPlanner._solve')))),
            target_tcp_pose_world=np.eye(4).tolist()))))
    app = RealworldDashboard.__new__(RealworldDashboard)
    app.timeline, app.failures = SimpleNamespace(root=tmp_path), []
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    app._refresh_runtime_log()
    assert '[INFO] [insert_bowl]' in app.runtime_log.content
    assert '候选未采用，继续筛选' in app.runtime_log.content
    assert '[WARN]' not in app.runtime_log.content and '[ERROR]' not in app.runtime_log.content
    assert 'IK 失败请求终点' not in app.runtime_log.content and 'curobo.core' not in app.runtime_log.content


def _failed_composite():
    target = np.eye(4).tolist()
    origin = dict(kind='solver_result', module='gene_agent.motion.curobo.core',
                  function='SynchronousPlanner._solve', operation='pivot_tcp')
    result = dict(success=False, backend='curobo', metrics=dict(pivot_path_metrics=dict(
        max_excursion_m=.52394, max_excursion_allowed_m=.005)),
        failure=dict(kind='constraint_violation', summary='旋转 TCP 轨迹超出活动范围',
            backend_status='pivot_path_rejected', details=dict(failure_origin=origin,
                joint_names=['q'], positions_rad=[[.1], [.2]], interpolation_dt_s=.025)))
    request = dict(start=dict(joint_names=['q'], positions_rad=[.1]),
                   target=dict(matrix=target))
    return dict(success=False, stage_name='approach', stage=dict(name='approach',
        result={**result, 'backend':'composite', 'metrics':{}},
        request=None, details=dict(approach_composition=dict(segments=[dict(
            phase='approach_align', request=request, result=result)]))))


def test_composite_failure_preserves_substage_metrics_target_and_returned_path():
    from gene_agent.feedback.failure_contract import raw_motion_result
    saved = _failed_composite()
    raw = raw_motion_result(saved)
    assert raw['pivot_path_metrics']['max_excursion_m'] == .52394
    text = '\n'.join(failure_log_lines(dict(raw_motion_result=dict(details=saved))))
    assert '下层运动规划失败：approach_align' in text
    assert 'pivot_path_rejected' in text and '0.52394' in text and '0.005' in text
    assert 'gene_agent.motion.curobo.core.SynchronousPlanner._solve' in text
    assert '共 2 点' in text and 'T_world_tcp=' in text
    assert '后端未保存返回路径' not in text


def test_legacy_task_failure_recovers_archived_substage_without_rewriting_run(tmp_path):
    stage_path = tmp_path/'pick_bowl/approach/stage.json'
    stage_path.parent.mkdir(parents=True)
    stage_text = json.dumps(_failed_composite())
    stage_path.write_text(stage_text)
    report = dict(mode='plan_only', first_failure=dict(step_id='pick_bowl',
        code='motion_planning_failed', message='pick_bowl/approach',
        details=dict(stage_name='approach'), traceback='PlanningFailed: pick_bowl/approach',
        failure_origin=dict(kind='python_exception', exception_type='PlanningFailed',
            module='gene_agent.realworld.microwave.plan_only', function='motion')))
    task_text = json.dumps(report)
    (tmp_path/'task_result.json').write_text(task_text)
    rows = viewer_failures(tmp_path, [])
    task = next(row for row in rows if row.get('error_id') == 'task_failure')
    text = detailed_failure_markdown(task)
    assert 'pivot_path_rejected' in text and 'approach_align' in text
    assert '失败返回模块：gene_agent.motion.curobo.core.SynchronousPlanner._solve' in text
    assert '任务停止位置：gene_agent.realworld.microwave.plan_only.motion' in text
    assert '后端未保存返回路径' not in text
    child = next(row for row in rows if row.get('plan_ref'))
    assert child['terminal'] and child['phase_id'] == 'pick_bowl/approach/approach_align'
    assert child['start_joint_names'] == ['q']
    entries = failed_plan_entries(tmp_path, [child])
    path = next(row for row in entries if row['entry_kind'] == 'failed_trajectory')
    assert path['positions_rad'].tolist() == [[.1], [.2]]
    app = RealworldDashboard.__new__(RealworldDashboard)
    app.timeline, app.failures = SimpleNamespace(root=tmp_path), []
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    app._refresh_runtime_log()
    assert 'approach_align' in app.runtime_log.content and '0.52394' in app.runtime_log.content
    assert (tmp_path/'task_result.json').read_text() == task_text
    assert stage_path.read_text() == stage_text
