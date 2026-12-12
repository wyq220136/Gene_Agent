"""失败标注只消费同一请求的证据，不改写过程或重新规划。"""
from types import SimpleNamespace

import mujoco
import numpy as np

from gene_agent.visualization.curobo_failure import _fork_segments
from gene_agent.visualization.realworld_dashboard import RealworldDashboard
from gene_agent.visualization.realworld_failed_plans import (
    COLORS, collision_sphere_annotations, failed_plan_entries,
    selected_failure_entries, show_failure_annotations,
)


def marker_app():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint name="right_joint_1" type="hinge"/>
      <geom size=".01" mass="1"/><site name="tcp" pos=".1 0 .2"/>
    </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[:] = .7
    calls, removed = [], []
    def add(kind, path, *args, **kwargs):
        calls.append((kind, path, args, kwargs))
        return SimpleNamespace(remove=lambda: removed.append(path))
    app = RealworldDashboard.__new__(RealworldDashboard)
    app.model, app.dynamic_data, app.base_qpos = model, data, data.qpos.copy()
    app.scene = {'robot_metadata': {'tcp_sites': {'right': 'tcp'}}}
    app.server = SimpleNamespace(scene=SimpleNamespace(
        add_line_segments=lambda p, **kw: add('fork', p, **kw),
        add_label=lambda p, *args, **kw: add('label', p, *args, **kw),
        add_icosphere=lambda p, **kw: add('sphere', p, **kw)))
    app.timeline = SimpleNamespace(root=None, trajectories=[])
    app.dynamic_handles = []
    return app, calls, removed


def failure(raw, target=None):
    return dict(phase_id='pick/approach', result_ref='pick/approach/stage.json',
        target_tcp_pose_world=target, start_joint_names=['right_joint_1'],
        start_joint_positions_rad=[0.], raw_motion_result=raw, summary={})


def collision_path():
    return dict(trajectory_index=3, positions_rad=[[0.], [.2], [.4]],
        first_invalid_waypoint=1, waypoint_validity=[True, False, False],
        collision=dict(scene_collision=True, colliding_obstacles=['door'],
            robot_collision_spheres_world=[dict(center_world_m=[.25, .15, .3],
                radius_m=.027, link='right_link_4', sphere_index=8,
                collision_types=['scene_collision'], colliding_obstacles=['door'])]))


def test_collision_marks_exact_waypoint_orientation_and_actual_sphere_radius():
    app, calls, removed = marker_app()
    path = collision_path()
    row = failed_plan_entries(None, [failure(dict(success=False,
        failure_evidence=dict(returned_paths=[path])))])[0]
    assert row['entry_kind'] == 'failed_trajectory'
    assert '未执行，3点' in row['label']
    before = app.dynamic_data.qpos.copy()
    show_failure_annotations(app, row)
    forks = [c for c in calls if c[0] == 'fork']
    assert len(forks) == 2
    scratch = mujoco.MjData(app.model)
    scratch.qpos[:] = .2
    mujoco.mj_forward(app.model, scratch)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = scratch.site('tcp').xmat.reshape(3, 3), scratch.site('tcp').xpos
    np.testing.assert_allclose(forks[0][3]['points'], pose[:3,3]+1.8*(np.asarray(_fork_segments(pose))-pose[:3,3]))
    assert forks[0][3]['thickness'] == .010
    assert forks[0][3]['colors'] == COLORS['scene']
    assert forks[1][3]['colors'] == COLORS['unknown']  # 其他坏点没有逐点归属。
    spheres = [c for c in calls if c[0] == 'sphere']
    assert len(spheres) == 1 and spheres[0][3]['radius'] == .027
    np.testing.assert_array_equal(spheres[0][3]['position'], [.25, .15, .3])
    labels = [c[2][0] for c in calls if c[0] == 'label']
    assert any('index=1（第2帧）' in text for text in labels)
    assert any('right_link_4/球 #8' in text and 'door' in text for text in labels)
    np.testing.assert_array_equal(app.dynamic_data.qpos, before)
    show_failure_annotations(app, None)
    assert len(removed) == len(calls) and not app.plan_failure_handles


def test_ik_failure_marks_requested_pose_without_inventing_a_path():
    app, calls, _ = marker_app()
    target = np.eye(4)
    target[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    target[:3, 3] = [.3, .2, .1]
    rows = failed_plan_entries(None, [failure(dict(success=False,
        failure_category='goal_ik_no_solution'), target)])
    assert len(rows) == 1 and rows[0]['entry_kind'] == 'failed_target'
    show_failure_annotations(app, rows[0])
    forks = [c for c in calls if c[0] == 'fork']
    assert len(forks) == 1 and forks[0][3]['colors'] == COLORS['ik']
    np.testing.assert_allclose(forks[0][3]['points'], target[:3,3]+1.8*(np.asarray(_fork_segments(target))-target[:3,3]))
    assert any('目标IK求解失败' in c[2][0] for c in calls if c[0] == 'label')
    assert not any(c[0] == 'sphere' for c in calls)


def test_missing_radius_does_not_draw_arbitrary_sized_collision_sphere():
    app, calls, _ = marker_app()
    check = collision_path()['collision']
    del check['robot_collision_spheres_world'][0]['radius_m']
    annotations = collision_sphere_annotations(check, '点 #1')
    show_failure_annotations(app, dict(failure_annotations=annotations))
    assert len(calls) == 1 and calls[0][0] == 'label'
    assert '缺少半径' in calls[0][2][0]


def test_collision_evidence_stays_on_its_path_and_synthetic_path_is_hidden():
    paths = [collision_path(), dict(trajectory_index=7, positions_rad=[[.5], [.6]],
        first_invalid_waypoint=1), dict(trajectory_index=9, synthetic=True,
        positions_rad=[[0.], [.8]], first_invalid_waypoint=1)]
    rows = failed_plan_entries(None, [failure(dict(success=False,
        failure_evidence=dict(returned_paths=paths)))])
    assert [r['diagnostic_path_index'] for r in rows] == [3, 7]
    assert any(a.get('marker') == 'collision_sphere' for a in rows[0]['failure_annotations'])
    assert not any(a.get('marker') == 'collision_sphere' for a in rows[1]['failure_annotations'])
    assert rows[1]['failure_annotations'][0]['kind'] == 'unknown'


def test_outer_failure_reuses_child_evidence_and_paths_are_opt_in():
    app, calls, _ = marker_app()
    child = failure(dict(success=False, failure_evidence=dict(returned_paths=[collision_path()])))
    outer = dict(phase_id='pick', result_ref='task_result.json', failure_state=True,
        qpos_snapshot=[.7], start_joint_names=['right_joint_1'], start_joint_positions_rad=[.7])
    app.failures = [outer, child]
    rows = selected_failure_entries(None, app.failures, outer)
    assert len(rows) == 1 and rows[0]['phase_id'] == child['phase_id']
    assert [r['entry_kind'] for r in app._plan_entries()] == ['failed_state']
    app.plan_diagnostics = SimpleNamespace(value=True)
    assert [r['entry_kind'] for r in app._plan_entries()] == ['failed_state', 'failed_trajectory']
    app._show_failure_markers(outer)
    assert not app.dynamic_handles
    assert not any('diagnostic_path_' in c[1] for c in calls)
    app.failure_paths = SimpleNamespace(value=True)
    calls.clear()
    app._show_failure_markers(outer)
    assert len(app.dynamic_handles) == 2  # 一条独立路径及其来源标签。
    path_calls = [c for c in calls if 'diagnostic_path_' in c[1]]
    assert len(path_calls) == 2 and '未执行，3点' in path_calls[1][3]['text']
    assert 'stage.json' in path_calls[1][3]['text']


def test_pivot_shape_failure_has_own_reason_and_no_false_collision():
    app, calls, _ = marker_app()
    q = [[0.], [.2], [.4]]
    raw = dict(success=False, status='pivot_path_rejected', positions_rad=q,
        message='pivot translation excursion exceeded', tcp_path_world_m=[[0., 0., 0.], [.5, 0., 0.], [.1, 0., 0.]])
    row = failed_plan_entries(None, [failure(raw)])[0]
    assert row['failure_annotations'][0]['sample_index'] == 1
    assert row['failure_annotations'][0]['kind'] == 'constraint'
    show_failure_annotations(app, row)
    assert any('原位旋转TCP路径偏移超限' in c[2][0] for c in calls if c[0] == 'label')
    assert not any('未记录' in c[2][0] for c in calls if c[0] == 'label')
    assert not any(c[0] == 'sphere' for c in calls)
