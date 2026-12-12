"""整过程回放覆盖阶段交接、失败停止状态、任意跳帧和视图3～7。"""
import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from gene_agent.visualization.realworld_dashboard import RealworldDashboard
from gene_agent.visualization.realworld_timeline import load_plan_only_process


def process_record(tmp_path, *, failed=False):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="right"><joint name="right_joint_1"/><geom size=".03" mass="1"/>
        <body name="right_gripper"><joint name="gripper" type="slide"/><geom size=".01" mass="1"/></body>
      </body>
      <body name="microwave" pos="1 0 0"><geom type="box" size=".2 .2 .2"/>
        <body name="microwave_door"><joint name="door"/><geom type="box" size=".2 .02 .2" mass="1"/></body>
      </body>
      <body name="bowl" pos=".3 0 0"><freejoint/><geom size=".04" mass="1"/></body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    initial = data.qpos.copy()
    door = int(model.joint('door').qposadr[0])
    bowl = int(model.jnt_qposadr[model.body('bowl').jntadr[0]])
    def sample(t):
        return dict(time_s=t, joint_names=['right_joint_1'],
            joint_positions_rad=[float(data.qpos[0])], qpos=data.qpos.tolist())
    stages = []
    def commit(name, change):
        before = sample(0.)
        change()
        stages.append(dict(name=name, status='planned', planned_replay_samples=[before, sample(.2)]))
    commit('open_door', lambda: data.qpos.__setitem__(door, .7))
    commit('pick/close', lambda: data.qpos.__setitem__(1, .01))
    def lift():
        data.qpos[0] = .3
        data.qpos[bowl] = .5
    commit('pick/lift', lift)
    commit('place/release', lambda: data.qpos.__setitem__(1, .04))
    commit('place/retreat', lambda: data.qpos.__setitem__(0, .6))
    if failed:
        # 后端拒绝路径不进入过程；只显示实际已提交前缀和保存的停止状态。
        stages.append(dict(name='failed_attempt', status='rejected_candidate', planned_replay_samples=[],
            result=dict(positions_rad=[[99.]])))
        stages.append(dict(name='task/failed', status='failed', planned_replay_samples=[sample(0.)]))
    path = tmp_path/'plan_preview.json'
    path.write_text(json.dumps(dict(source_format='microwave_plan_only', stages=stages)))
    return model, initial, load_plan_only_process(path)


@pytest.mark.parametrize('failed', [False, True])
def test_full_process_keeps_object_and_gripper_state_across_stages(tmp_path, failed):
    model, initial, row = process_record(tmp_path, failed=failed)
    assert len(row['times_s']) == (11 if failed else 10)
    assert np.all(np.diff(row['times_s']) >= 0)
    assert row['phase_names'][-1] == ('task/failed' if failed else 'place/retreat')
    assert np.max(row['positions_rad']) == .6
    door = model.joint('door').qposadr[0]
    assert np.all(row['qpos_samples'][1:, door] == .7)
    bowl = model.jnt_qposadr[model.body('bowl').jntadr[0]]
    assert np.all(row['qpos_samples'][5:, bowl] == .5)
    np.testing.assert_array_equal(row['qpos_samples'][0], initial)


def make_app(model, initial, row, tmp_path):
    app = RealworldDashboard.__new__(RealworldDashboard)
    app.model, app.dynamic_data, app.base_qpos = model, mujoco.MjData(model), initial
    app.timeline = SimpleNamespace(process=row, frames=[], root=tmp_path)
    app.failures = [dict(phase_id='task/failed', result_ref='task_result.json',
        target_tcp_pose_world=np.eye(4).tolist(), selected_joint_positions_rad=[9.],
        start_joint_positions_rad=[8.], start_joint_names=['right_joint_1'], summary={})]
    app.failure_select = SimpleNamespace(value='000 · task/failed')
    app.failure_candidate = SimpleNamespace(value=True)
    app.failure_info = SimpleNamespace(content='')
    app.process_frame = SimpleNamespace(value=0)
    app.process_info = SimpleNamespace(content='')
    app.process_cloud, app.process_rgb = object(), None
    app.robot_root = SimpleNamespace(visible=False)
    app.robot = SimpleNamespace(visual_handles={i:SimpleNamespace(visible=True) for i in range(model.ngeom)},
        update_visuals=lambda data: None)
    app.dynamic_handles = []
    def handle(*args, **kwargs):
        return SimpleNamespace(remove=lambda: None)
    app.server = SimpleNamespace(scene=SimpleNamespace(add_frame=handle, add_label=handle,
                                                       add_line_segments=handle))
    return app


@pytest.mark.parametrize('panel', range(2, 7))
def test_panels_three_through_seven_seek_full_process_without_state_reset(tmp_path, panel):
    model, initial, row = process_record(tmp_path, failed=True)
    app = make_app(model, initial, row, tmp_path)
    app.panel = panel
    # 在阶段间跳转、回到初态、再到失败点：显示状态不依赖上一次访问顺序。
    for index in (0, 5, 8, 1, 10):
        app.process_frame.value = index
        app._process()
        np.testing.assert_array_equal(app.dynamic_data.qpos, row['qpos_samples'][index])
        assert row['phase_names'][index] in app.process_info.content
    if panel == 6:
        assert '不覆盖回放状态' in app.failure_info.content
        assert not app._failure_qpos_snapshot_used
    elif panel in (4, 5):
        assert len(app.dynamic_handles) == 9  # 三个物体各有 axis、名称和 bbox。


def test_process_playback_crosses_stage_boundaries_and_stops_without_looping(tmp_path):
    model, initial, row = process_record(tmp_path, failed=True)
    app = make_app(model, initial, row, tmp_path)
    app.panel, app.last_tick, app.playing, app.dirty = 5, 10., True, False
    app.process_speed, app.process_fps = SimpleNamespace(value=2.), SimpleNamespace(value=20)
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    app._advance_playback(10.25, row, app.process_frame, app.process_speed, app.process_fps)
    assert row['phase_names'][app.process_frame.value] == 'pick/lift'
    app._advance_playback(11., row, app.process_frame, app.process_speed, app.process_fps)
    assert app.process_frame.value == len(row['times_s'])-1 and not app.playing
    app._advance_playback(12., row, app.process_frame, app.process_speed, app.process_fps)
    assert app.process_frame.value == len(row['times_s'])-1
    app.select_panel(6)
    assert app.process_frame.value == len(row['times_s'])-1
    app.rewind_process()
    assert app.process_frame.value == 0 and not app.playing


def test_refresh_loads_process_even_without_perception_frames_and_updates_prefix(tmp_path):
    from gene_agent.visualization.realworld_timeline import RealworldTimeline
    run = tmp_path
    bundle = run/'initial_scene'
    bundle.mkdir()
    (bundle/'manifest.json').write_text(json.dumps(dict(file_map={})))
    _, _, first = process_record(tmp_path)
    scene = dict(provenance=dict(T_world_sdk=np.eye(4).tolist()), snapshot={})
    timeline = RealworldTimeline(bundle, scene)
    assert not timeline.frames
    assert timeline.process['phase_names'] == first['phase_names']
    process_record(tmp_path, failed=True)
    assert timeline.refresh_reports()
    assert timeline.process['phase_names'][-1] == 'task/failed'
    assert not timeline.refresh_reports()


def test_first_failed_stage_is_the_end_of_both_process_and_phase_list(tmp_path):
    from gene_agent.visualization.realworld_pick_debug import _load_trajectories
    model, initial, row = process_record(tmp_path, failed=True)
    preview = tmp_path/'plan_preview.json'
    saved = json.loads(preview.read_text())
    saved['stages'][-2]['status'] = 'failed'
    saved['stages'].append(saved['stages'][0])  # 失败后的残留阶段不进入回放。
    preview.write_text(json.dumps(saved))
    process = load_plan_only_process(preview)
    assert len(process['times_s']) == 10
    phases = _load_trajectories(tmp_path, tmp_path/'none', {})
    assert len(phases) == 5 and phases[-1]['label'] == 'place/retreat'
    app = make_app(model, initial, row, tmp_path)
    app.timeline.trajectories = phases
    target = np.eye(4).tolist()
    app.failures = [dict(phase_id='insert', result_ref='task_result.json', failure_state=True,
        terminal=True, qpos_snapshot=initial.tolist(), start_joint_names=['right_joint_1'],
        start_joint_positions_rad=[0.]), dict(phase_id='insert/approach', result_ref='stage.json',
        target_tcp_pose_world=target, start_joint_names=['right_joint_1'],
        raw_motion_result=dict(positions_rad=[[0.], [.2]]))]
    app.plan_diagnostics = SimpleNamespace(value=True)
    entries = app._plan_entries()
    assert len(entries) == 6 and entries[-1]['label'] == 'insert/approach · 规划失败'
    assert entries[-1]['entry_kind'] == 'failed_target'
    np.testing.assert_array_equal(entries[-1]['base_qpos_snapshot'], initial)
    app.failures = [app.failures[-1]]
    assert len(app._plan_entries()) == 5  # 尚在筛选的失败候选不追加为终止阶段。
