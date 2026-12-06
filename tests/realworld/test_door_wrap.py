"""换边目标、原生碰撞范围及逐段实测起点合同。"""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gene_agent.realworld.microwave import door_wrap as wrap
from gene_agent.skills.library.door.sequence import DoorPhase
from gene_agent.tasks.policies.microwave_task.planning.door_scene import door_stage_collision_options


@pytest.mark.parametrize('yaw',[0.,28.,120.,180.])
def test_normal_escape_and_whole_tool_free_edge_clearance(monkeypatch,yaw):
    r=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
    center=np.array([.3,.4,.1]);n=r@np.array([0.,-1.,0.]);t=r@np.array([1.,0.,0.])
    pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=center+.14*t+.003*n+np.array([0.,0.,.08])
    goal=pose.copy();goal[:3,3]-=.10*n
    phase=DoorPhase('push_open/00_pre_contact','push_open','pre_contact',goal,.5,.02,'plan','avoid_door')
    corners=np.array(list(product((-1.,1.),repeat=3)))
    # 腕部已在门顶以上，不能为了它再横移20cm；越顶仍必须包含它。
    points=np.vstack([corners*np.array([.015,.015,.01]),
        corners*np.array([.07,.07,.04])+[0.,0.,.25]])
    monkeypatch.setattr(wrap,'observed_tcp_pose',lambda _:pose)
    monkeypatch.setattr(wrap,'tool_envelope_tcp',lambda _:(points,['pads','wrist']))
    geometry={'outward_world':n,'toward_free_edge_xy':t[:2],
        'free_edge_xy':(center+.18*t)[:2],'top_world_z_m':.21}
    monkeypatch.setattr(wrap,'opened_door_geometry',lambda _:geometry)
    geom=SimpleNamespace(id=0,size=np.array([.18,.008,.11]))
    frozen=SimpleNamespace(model=SimpleNamespace(geom=lambda _:geom),
        data=SimpleNamespace(geom=lambda _:SimpleNamespace(xpos=center,xmat=r.reshape(9))))
    monkeypatch.setattr(wrap,'frozen_geometry',lambda _:frozen)
    routes,evidence=wrap.wrap_phase_routes({}, {'phases':(phase,)},departure_tilt_deg=5.)
    escape,outside,turn,inside=routes[0][1]
    delta=escape.tcp_pose_world[:3,3]-pose[:3,3]
    np.testing.assert_allclose(delta,n*evidence['escape_distance_m'],atol=1e-12)
    assert .03<=np.linalg.norm(delta)<.06
    for waypoint in (outside,turn,inside):
        assert (waypoint.tcp_pose_world[:3,3]-(center+.18*t))@t > .02
        assert door_stage_collision_options(waypoint)['moving_body_names']==()
    assert door_stage_collision_options(escape)['moving_body_names']==('microwave_door',)
    assert all(p.contact_policy=='avoid_door' for p in routes[1][1][1:])
    assert evidence['tool_geoms']==['pads','wrist']


def test_execution_reuses_all_selected_segments_without_replanning(tmp_path,monkeypatch):
    scene={'snapshot':{'snapshot_sha256':'actual0'}}
    after=[{'snapshot':{'snapshot_sha256':'actual1'}},{'snapshot':{'snapshot_sha256':'actual2'}}]
    base=DoorPhase('x','push_open','wrap','avoid',.5,.02,'plan','avoid_door')
    phases=[replace(base,phase_id=f'wrap{i}') for i in range(2)]
    plans=[{'success':True,'skill_stage_ref':f'stage{i}','stage_collision_snapshot_sha256':f'planned{i}'} for i in range(2)]
    monkeypatch.setattr(wrap,'plan_push_open_wrap',lambda *a,**kw:{'success':True,'selected':'free_edge',
        'steps':[{'phase':p,'plan':r} for p,r in zip(phases,plans)]})
    monkeypatch.setattr(wrap,'load_planned_door_skill_stage',lambda path:SimpleNamespace(name=path))
    calls=[]
    def plan(*args,**kwargs):
        pytest.fail('execution must not replan a selected segment')
    monkeypatch.setattr(wrap,'plan_observed_door_stage',plan)
    def observe():calls.append('sdk');return after[len([c for c in calls if c=='sdk'])-1]
    observe.after_door_phase=lambda _:pytest.fail('no per-command camera refresh')
    class Runtime:
        def run_motion_stage(self,stage,*,execute):
            assert execute and stage.name.startswith('stage');calls.append('execute')
            return {'success':True,'status':'executed'}
    final,report=wrap.execute_push_open_wrap(scene,{},observe=observe,make_runtime=lambda _:Runtime(),
        planner_pool=object(),output_dir=tmp_path)
    assert report['success'] and final is after[-1]
    assert calls==['execute','sdk','execute','sdk']


def test_no_execution_when_whole_wrap_probe_fails(tmp_path,monkeypatch):
    monkeypatch.setattr(wrap,'plan_push_open_wrap',lambda *a,**kw:{'success':False,'selected':None,'steps':[]})
    original={}
    def forbidden(*a,**kw):pytest.fail('failed route must not issue hardware commands')
    scene,result=wrap.execute_push_open_wrap(original,{},observe=forbidden,make_runtime=forbidden,
        planner_pool=object(),output_dir=tmp_path)
    assert scene is original and not result['success']


@pytest.mark.parametrize('preplanned',[True,False])
@pytest.mark.parametrize('execution_success',[True,False])
def test_preplanned_wrap_saves_into_new_nested_directory(tmp_path,monkeypatch,preplanned,execution_success):
    """覆盖首次运行的handoff_wrap；预规划分支不得依赖规划器创建目录。"""
    import json
    output=tmp_path/'new_run'/'push_open'/'handoff_wrap'
    initial={'snapshot':{'snapshot_sha256':'before'}}
    after={'snapshot':{'snapshot_sha256':'after'}}
    phase=SimpleNamespace(phase_id='push_open/wrap_inside_edge')
    plan={'success':True,'skill_stage_ref':'frozen_stage','stage_collision_snapshot_sha256':'planned'}
    selected={'success':True,'selected':'free_edge_tilt_5','steps':[{'phase':phase,'plan':plan}]}
    calls=[]
    def probe(*a,**kw):
        assert not preplanned
        calls.append('probe')
        return selected
    monkeypatch.setattr(wrap,'plan_push_open_wrap',probe)
    monkeypatch.setattr(wrap,'load_planned_door_skill_stage',lambda _:object())
    class Runtime:
        def run_motion_stage(self,stage,*,execute):
            assert execute
            calls.append('execute')
            return {'success':execution_success,'status':'executed' if execution_success else 'failed'}
    def observe():
        calls.append('observe')
        return after
    final,report=wrap.execute_push_open_wrap(initial,{},observe=observe,make_runtime=lambda _:Runtime(),
        planner_pool=object(),output_dir=output,preplanned=selected if preplanned else None)
    saved=json.loads((output/'wrap_execution.json').read_text())
    assert saved['success'] is execution_success
    assert saved['executions'][0]['execution']['success'] is execution_success
    assert final is (after if execution_success else initial)
    assert calls==([] if preplanned else ['probe'])+['execute']+(['observe'] if execution_success else [])
    if not execution_success:assert saved['failure_stage']==phase.phase_id


def test_invalid_wrap_output_stops_before_hardware_commands(tmp_path):
    output=tmp_path/'handoff_wrap'
    output.write_text('path is already a file')
    def forbidden(*a,**kw):pytest.fail('invalid recording directory must stop before hardware')
    selected={'success':True,'selected':'free_edge','steps':[
        {'phase':SimpleNamespace(phase_id='wrap'),'plan':{'success':True,'stage_collision_snapshot_sha256':'x','skill_stage_ref':'x'}}]}
    with pytest.raises(FileExistsError):
        wrap.execute_push_open_wrap({}, {},observe=forbidden,make_runtime=forbidden,
            planner_pool=object(),output_dir=output,preplanned=selected)
