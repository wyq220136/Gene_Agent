"""失败视图画保存的目标/FK，不把候选当实测；不连接机器人。"""
from types import SimpleNamespace
import mujoco
import numpy as np
from gene_agent.visualization import realworld_dashboard as module


def test_playback_uses_saved_time_speed_and_fps_and_stops_at_last_frame():
    app = module.RealworldDashboard.__new__(module.RealworldDashboard)
    row = dict(label='pull', source='plan_preview.json', entry_kind='trajectory',
               positions_rad=np.zeros((5, 1)), times_s=np.array([0., .2, .5, 1., 2.]))
    app._selected_plan = lambda: row
    app.plan_frame = SimpleNamespace(value=0)
    app.plan_speed = SimpleNamespace(value=2.)
    app.plan_fps = SimpleNamespace(value=10)
    app.last_tick, app.playing, app.dirty = 10., True, False
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    app._advance_plan_playback(10.05)
    assert app.plan_frame.value == 0 and not app.dirty  # 未达到显示帧间隔。
    app._advance_plan_playback(10.25)
    assert app.plan_frame.value == 2  # .25 秒墙钟 × 2 倍速 = .5 秒轨迹时间。
    app._advance_plan_playback(11.)
    assert app.plan_frame.value == 4 and not app.playing
    app.playing = True
    app._advance_plan_playback(12.)
    assert app.plan_frame.value == 4 and not app.playing  # 末帧不会取模回到起点。
    app.rewind_plan()
    assert app.plan_frame.value == 0 and not app.playing
    app.plan_speed.value, app.plan_fps.value = .5, 20
    app.last_tick = 12.
    app._advance_plan_playback(12.4)
    assert app.plan_frame.value == 1  # 改帧率不改变播放速度。


def test_task_exception_keeps_failure_position_and_prints_original_error(tmp_path):
    import json
    from gene_agent.visualization.realworld_failed_plans import (
        viewer_failures, failed_plan_entries, detailed_failure_markdown)
    message = "KeyError: 'push_open/06_push_05'"
    traceback = 'Traceback (most recent call last):\n  File "plan_only.py", line 108\n'+message
    report = dict(mode='plan_only', first_failure=dict(step_id='open_door_first',
        code='planning_exception', message=message, traceback=traceback),
        predicted_final=dict(qpos=[.3], joint_names=['right_joint_1'], joint_positions_rad=[.3]))
    (tmp_path/'task_result.json').write_text(json.dumps(report), encoding='utf-8')
    failures = viewer_failures(tmp_path, [])
    assert viewer_failures(tmp_path, failures) == failures
    rows = failed_plan_entries(tmp_path, failures)
    assert len(rows) == 1 and rows[0]['entry_kind'] == 'failed_state'
    np.testing.assert_array_equal(rows[0]['qpos_samples'], [[.3]])
    assert traceback in detailed_failure_markdown(rows[0])
    assert rows[0]['failure_annotations'][0]['text'] == message
    app = module.RealworldDashboard.__new__(module.RealworldDashboard)
    app.timeline, app.failures = SimpleNamespace(root=tmp_path), failures
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    app._refresh_runtime_log()
    assert '[ERROR] [open_door_first]' in app.runtime_log.content
    assert message in app.runtime_log.content and 'plan_only.py' in app.runtime_log.content
    before = app.runtime_log.content
    app._refresh_runtime_log()
    assert app.runtime_log.content == before  # 跟随刷新不能无限重复打印同一异常。


def test_planning_log_shows_active_candidate_after_hold_and_completion(tmp_path):
    import json
    app = module.RealworldDashboard.__new__(module.RealworldDashboard)
    app.timeline, app.failures = SimpleNamespace(root=tmp_path), []
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    (tmp_path / 'task_result.json').write_text(json.dumps(dict(mode='plan_only', status='planning')))
    path = tmp_path / 'planning_progress.json'
    path.write_text(json.dumps(dict(status='planning', step_id='insert_bowl',
        candidate_index=12, candidate_count=30, stage='preplace', stage_status='planning')))
    app._refresh_runtime_log()
    assert '[INFO] [insert_bowl]' in app.runtime_log.content
    assert '13/30' in app.runtime_log.content and 'preplace' in app.runtime_log.content
    before = app.runtime_log.content
    app._refresh_runtime_log()
    assert app.runtime_log.content == before
    path.write_text(json.dumps(dict(status='planned')))
    (tmp_path / 'task_result.json').write_text(json.dumps(dict(mode='plan_only',
        planning_success=True, completed_steps=13, step_order=list(range(13)))))
    app._refresh_runtime_log()
    assert '完整任务规划完成：13/13' in app.runtime_log.content


def test_completed_task_ignores_stale_failure_progress_and_saved_candidate_rows(tmp_path):
    import json
    app = module.RealworldDashboard.__new__(module.RealworldDashboard)
    app.timeline = SimpleNamespace(root=tmp_path)
    app.failures = [dict(phase_id='insert_bowl/retreat_lift', terminal=False, result_ref='candidate/stage.json')]
    app._log_lines, app._log_keys = [], set()
    app.runtime_log = SimpleNamespace(content='')
    (tmp_path/'task_result.json').write_text(json.dumps(dict(mode='plan_only', status='planned',
        planning_success=True, completed_steps=13, step_order=list(range(13)), first_failure=None)))
    (tmp_path/'planning_progress.json').write_text(json.dumps(dict(status='planning',
        step_id='insert_bowl', stage='retreat_lift', stage_status='failed',
        failure=dict(result=dict(success=False)))))
    app._refresh_runtime_log()
    assert '完整任务规划完成：13/13' in app.runtime_log.content
    assert '[WARN]' not in app.runtime_log.content and '[ERROR]' not in app.runtime_log.content
    assert '规划中' not in app.runtime_log.content and 'retreat_lift' not in app.runtime_log.content


def test_failed_target_uses_fork_without_connector_and_candidate_keeps_own_state():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="q" type="hinge"/><geom size=".01" mass="1"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model)
    lines=[];updates=[]
    scene=SimpleNamespace(add_line_segments=lambda path,**kw:lines.append((path,kw)) or SimpleNamespace(remove=lambda:None),
        add_label=lambda *a,**kw:SimpleNamespace(remove=lambda:None))
    app=module.RealworldDashboard.__new__(module.RealworldDashboard)
    target=np.eye(4);target[:3,3]=[.3,.2,.1]
    fk=target.copy();fk[2,3]-=.012
    app.failures=[dict(phase_id='handle_pull/06_pull_25',source_frame_number=77,
        target_tcp_pose_world=target.tolist(),selected_fk_tcp_pose_world=fk.tolist(),
        selected_joint_positions_rad=[.4],start_joint_positions_rad=[.1],start_joint_names=['q'],
        result_ref='door/phase_06/result.json',summary={},missing_evidence=['no video'])]
    app.failure_select=SimpleNamespace(value='000 · phase')
    app.failure_candidate=SimpleNamespace(value=True)
    app.failure_info=SimpleNamespace(content='')
    app.timeline=SimpleNamespace(frames=[])
    app.frame=SimpleNamespace(value=0)
    app.dynamic_handles=[]
    app.server=SimpleNamespace(scene=scene)
    app.model=model;app.dynamic_data=data;app.base_qpos=data.qpos.copy()
    app.robot=SimpleNamespace(update_visuals=lambda data:updates.append(data.qpos.copy()))
    app.robot_root=SimpleNamespace(visible=False)
    app._failure()
    from gene_agent.visualization.curobo_failure import _fork_segments
    assert len(lines) == 1 and lines[0][0].endswith('/gripper')
    np.testing.assert_allclose(lines[0][1]['points'], target[:3,3]+1.8*(np.asarray(_fork_segments(target))-target[:3,3]))
    assert lines[0][1]['thickness'] == .010
    np.testing.assert_allclose(updates[-1],[.4])
    assert '失败 IK 数值候选' in app.failure_info.content
    app.failure_candidate.value=False
    app._failure()
    np.testing.assert_allclose(updates[-1],[.1])


def test_viser_capture_keeps_pixels_and_provenance_without_touching_run(tmp_path):
    import json
    from PIL import Image
    output=tmp_path/'diagnosis/captures'
    run=tmp_path/'historical_run';run.mkdir()
    original=run/'result.json';original.write_text('{"success":false}')
    before=original.read_bytes()
    app=module.RealworldDashboard.__new__(module.RealworldDashboard)
    pixels=np.full((480,640,3),[20,100,180],dtype=np.uint8)
    client=SimpleNamespace(camera=SimpleNamespace(position=[1,2,3],wxyz=[1,0,0,0],fov=1.),
        get_render=lambda **kw:pixels.copy())
    app.tick=lambda:None;app.capture_output=output;app.panel=0
    app.timeline=SimpleNamespace(root=run,frames=[])
    app.scene={'snapshot':{'snapshot_sha256':'initial'}}
    app.capture_notice=SimpleNamespace(content='')
    app.capture_view(SimpleNamespace(client=client))
    picture=next(output.glob('*.png'))
    np.testing.assert_array_equal(np.asarray(Image.open(picture)),pixels)
    record=json.loads(picture.with_suffix('.json').read_text())
    assert record['source']=='viser_reconstruction'
    assert record['source_frame_number'] is None
    assert record['base_scene_snapshot_sha256']=='initial'
    assert original.read_bytes()==before
    assert list(run.iterdir())==[original]


def test_plan_target_overlay_switches_pose_and_clears_missing_target():
    app=module.RealworldDashboard.__new__(module.RealworldDashboard)
    calls=[];removed=[]
    def add(kind,path,*args,**kwargs):
        calls.append((kind,path,args,kwargs))
        return SimpleNamespace(remove=lambda:removed.append(path))
    app.server=SimpleNamespace(scene=SimpleNamespace(
        add_frame=lambda p,**kw:add('frame',p,**kw),
        add_label=lambda p,*a,**kw:add('label',p,*a,**kw),
        add_icosphere=lambda p,**kw:add('sphere',p,**kw)))
    app.plan_target_handles=[];app.plan_target_info=SimpleNamespace(content='')
    target=np.eye(4);target[:3,3]=[.3,.2,.1]
    app._show_plan_target({'target_tcp_pose_world':target,'target_source':'stage.json'})
    np.testing.assert_allclose(calls[0][3]['position'],[.3,.2,.1])
    assert calls[1][2]==('规划目标 TCP',)
    assert '[0.30000, 0.20000, 0.10000]' in app.plan_target_info.content
    target=target.copy();target[2,3]=.2
    app._show_plan_target({'target_tcp_pose_world':target,'target_source':'next.json'})
    assert len(removed)==3
    np.testing.assert_allclose(calls[-3][3]['position'],[.3,.2,.2])
    app._show_plan_target({'target_tcp_pose_world':None})
    assert len(removed)==6 and app.plan_target_handles==[]
    assert '未记录' in app.plan_target_info.content


def test_planning_view_includes_failed_target_without_fabricating_a_path(monkeypatch):
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="right_joint_1" type="hinge"/><geom size=".01" mass="1"/><site name="tcp" pos=".1 0 0"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model)
    app=module.RealworldDashboard.__new__(module.RealworldDashboard)
    target=np.eye(4);target[:3,3]=[.1537,.2679,.0923]
    success_target=np.eye(4);success_target[:3,3]=[.2,.3,.4]
    app.timeline=SimpleNamespace(trajectories=[dict(label='handle_pull/08_retreat',
        positions_rad=np.array([[0.],[.1]]),joint_names=('right_joint_1',),times_s=np.array([0.,1.]),
        target_tcp_pose_world=success_target,target_source='retreat.json',source='retreat.json')])
    app.failures=[dict(phase_id='task/handle_to_push/return_default_tcp',target_tcp_pose_world=target,
        result_ref='handle_to_push/result.json',plan_ref='handle_to_push/plan.json',
        start_joint_names=['right_joint_1'],start_joint_positions_rad=[.4],
        summary={'conclusion':'起点手指与门板重叠'})]
    entries=app._plan_entries()
    assert len(entries)==2 and entries[1]['entry_kind']=='failed_target'
    assert 'positions_rad' not in entries[1] and '无轨迹' in entries[1]['label']
    app.plan=SimpleNamespace(value='001 · '+entries[1]['label'])
    app.plan_frame=SimpleNamespace(value=0,max=1,disabled=False)
    app.plan_play=SimpleNamespace(disabled=False)
    app.plan_info=SimpleNamespace(content='');app.plan_target_info=SimpleNamespace(content='')
    app.previous_path=0;app.playing=True;app.panel=1;app.dirty=False
    removed=[];markers=[];updates=[]
    def handle(path,**kwargs):
        markers.append((path,kwargs));return SimpleNamespace(remove=lambda:removed.append(path))
    app.server=SimpleNamespace(scene=SimpleNamespace(add_frame=handle,add_line_segments=handle,
        add_label=lambda path,text,**kwargs:handle(path,**kwargs),add_icosphere=handle))
    app.plan_target_handles=[];app.path_handle=SimpleNamespace(remove=lambda:removed.append('old_path'))
    app.data=data;app.model=model;app.base_qpos=data.qpos.copy()
    app.scene={'robot_metadata':{'tcp_sites':{'right':'tcp'}}}
    app.static=SimpleNamespace(geometry=SimpleNamespace(update_visuals=lambda d:updates.append(d.qpos.copy()),
        set_robot_spheres_visible=lambda value:None))
    app._planning()
    assert app.path_handle is None and 'old_path' in removed
    assert app.plan_frame.disabled and app.plan_play.disabled and not app.playing
    assert '未生成轨迹、未执行' in app.plan_info.content
    assert '起点手指与门板重叠' in app.plan_info.content
    assert '未生成轨迹 / 未执行' in app.plan_target_info.content
    np.testing.assert_allclose(updates[-1],[.4])
    from gene_agent.visualization.curobo_failure import _fork_segments
    assert markers[0][0].endswith('/gripper')
    np.testing.assert_allclose(markers[0][1]['points'],target[:3,3]+1.8*(np.asarray(_fork_segments(target))-target[:3,3]))
    app.toggle_play();assert not app.playing
    # 返回成功轨迹后恢复播放；不能残留失败目标或旧路径。
    monkeypatch.setattr(module,'_add_line_segments_compat',lambda *a,**kw:SimpleNamespace(remove=lambda:None))
    app.plan.value='000 · '+entries[0]['label'];app.change_plan();app._planning()
    assert not app.plan_frame.disabled and not app.plan_play.disabled and app.path_handle is not None
    np.testing.assert_array_equal(markers[-3][1]['position'],success_target[:3,3])


def test_follow_refresh_keeps_failed_goal_selected_when_new_trajectory_arrives():
    app=module.RealworldDashboard.__new__(module.RealworldDashboard)
    app.timeline=SimpleNamespace(trajectories=[])
    app.failures=[dict(phase_id='return_home',target_tcp_pose_world=np.eye(4),result_ref='result.json')]
    app.plan=SimpleNamespace(value='000 · return_home · 目标（无轨迹）',options=(),disabled=False)
    app.previous_path=0;app.dirty=False
    app.timeline.trajectories.append({'label':'new_path'})
    app._refresh_plan_options()
    assert app.plan.value=='001 · return_home · 目标（无轨迹）'
    assert app._selected_plan()['entry_kind']=='failed_target'
    assert app.previous_path is None and app.dirty
