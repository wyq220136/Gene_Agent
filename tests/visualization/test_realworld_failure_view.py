"""失败视图画保存的目标/FK，不把候选当实测；不连接机器人。"""
from types import SimpleNamespace
import mujoco
import numpy as np
from gene_agent.visualization import realworld_dashboard as module


def test_failed_target_fk_error_line_and_candidate_are_consistent(monkeypatch):
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="q" type="hinge"/><geom size=".01" mass="1"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model)
    frames=[];lines=[];updates=[]
    scene=SimpleNamespace(add_frame=lambda path,**kw:frames.append((path,kw)) or SimpleNamespace(remove=lambda:None),
        add_label=lambda *a,**kw:SimpleNamespace(remove=lambda:None))
    monkeypatch.setattr(module,'_add_line_segments_compat',lambda server,path,**kw:lines.append(kw) or SimpleNamespace(remove=lambda:None))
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
    np.testing.assert_allclose(frames[0][1]['position'],target[:3,3])
    np.testing.assert_allclose(frames[1][1]['position'],fk[:3,3])
    np.testing.assert_allclose(lines[0]['points'],[[fk[:3,3],target[:3,3]]])
    np.testing.assert_allclose(updates[-1],[.4])
    assert '不是实测终态' in app.failure_info.content and '同帧点云缺失' in app.failure_info.content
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
    app.server=SimpleNamespace(scene=SimpleNamespace(add_frame=handle,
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
    np.testing.assert_array_equal(markers[0][1]['position'],target[:3,3])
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
