"""验证松爪后直接上抬、门顶净空和绕自由边的真机交接合同。"""
from copy import deepcopy
from types import SimpleNamespace
import json
import numpy as np
import pytest

from gene_agent.motion.model import (JointState, JointTrajectory, PlanningSceneRef,
    MotionRequest, MotionResult, MotionFailure, MotionFailureKind, MotionOperation, PlannerMode)
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.skills.library.door.sequence import DoorPhase
from gene_agent.realworld.microwave import door
from gene_agent.realworld.microwave.door_clearance import (
    opened_door_geometry, handle_pull_retreat_pose, door_wrap_poses)


def _base_pose():
    pose=np.eye(4);pose[:3,3]=[.65,.55,.4]
    return pose


def _door_records():
    records = []
    for name, position, size in (
        ('microwave_door_panel_collision', [.25, .3, .15], [.18, .008, .11]),
        ('microwave_floor_collision', [.25, .5, .02], [.18, .14, .01]),
        ('microwave_handle_grip_collision', [.40, .3, .15], [.007, .006, .08]),
    ):
        pose = np.eye(4); pose[:3, 3] = position
        records.append(dict(geom_name=name, T_world_geom=pose.tolist(), geom_size=size))
    return records


@pytest.mark.parametrize('mode,planning_success,execution_success',[
    (None,True,True),('development',True,True),(None,False,True),(None,True,False)])
def test_wrap_motion_uses_real_motion_types_and_runtime_signature(
        tmp_path,monkeypatch,mode,planning_success,execution_success):
    import gene_agent.realworld.planning as planning
    import gene_agent.tasks.policies.microwave_task.planning.door_scene as scenes
    tcp=np.eye(4);tcp[:3,3]=[.25,.3,.4]
    scene={'snapshot':{'active_group':'right','snapshot_sha256':'source'},
           'provenance':{'gripper_widths_m':{'right':.0792},'door_angle_rad':.5}}
    events=[];received=[]
    start=JointState(tuple(f'right_joint_{i}' for i in range(1,8)),(0.,)*7)
    ref=PlanningSceneRef(0,'handoff','door wrap')
    resolved=PlannerMode(mode or PlannerMode.CUDA_GRAPH_BENCHMARK)
    def export(actual,phase,*,output_dir):
        assert actual is scene and isinstance(phase,DoorPhase)
        assert phase.contact_policy=='avoid_door' and phase.motion_kind=='linear_tcp'
        assert phase.gripper_width_m==.0792
        events.append('export')
        return {**scene,'snapshot':{**scene['snapshot'],'snapshot_sha256':'handoff'}}
    def plan(request):
        assert isinstance(request,MotionRequest)
        assert request.start is start and request.scene is ref
        assert request.operation is MotionOperation.LINEAR_TCP
        assert request.planner_mode is resolved and request.seed==123
        np.testing.assert_array_equal(request.target.matrix,tcp)
        received.append(request);events.append('plan')
        return MotionResult(request.request_id,request.operation,planning_success,'curobo',resolved,.1,
            goal_state=start if planning_success else None,
            trajectory=JointTrajectory(start.joint_names,(0.,1.),(start.positions_rad,start.positions_rad)) if planning_success else None,
            failure=None if planning_success else MotionFailure(MotionFailureKind.PATH_NOT_FOUND,'blocked'))
    def context(actual,*,group,planner_pool,seed,planner_mode):
        assert group=='right' and planner_mode is resolved
        events.append('context')
        return {'start':start,'scene':ref,'planner':SimpleNamespace(plan=plan)}
    class Runtime:
        def run_motion_stage(self,stage:SkillStage,*,execute=False):
            assert isinstance(stage,SkillStage) and isinstance(stage.result,MotionResult)
            assert stage.request is received[-1] and execute and stage.status=='planned'
            events.append('execute')
            return {'success':execution_success,'status':'executed' if execution_success else 'failed'}
    def runtime(snapshot):
        assert snapshot=='handoff';return Runtime()
    monkeypatch.setattr(scenes,'export_observed_door_stage_scene',export)
    monkeypatch.setattr(planning,'prepare_plan_only_context',context)
    result=door._run_clearance_motion(scene=scene,target=tcp,
        phase_id='push_open/reposition_outside_edge',contact_policy='avoid_door',
        make_runtime=runtime,planner_pool=object(),output_dir=tmp_path,seed=123,
        planner_mode=mode,details={'source':'handle_to_push_free_edge_wrap'})
    assert result['success'] is (planning_success and execution_success)
    assert events==['export','context','plan']+(['execute'] if planning_success else [])
    assert json.loads((tmp_path/'transition_result.json').read_text())['success']==result['success']


@pytest.mark.parametrize('angle',[0.,.5,-1.2,np.pi])
@pytest.mark.parametrize('tilt',[0.,np.deg2rad(15.)])
@pytest.mark.parametrize('start_z',[.20,.65])
def test_direct_lift_clears_tilted_door_and_wrap_preserves_height(angle,tilt,start_z):
    from itertools import product
    c,s=np.cos(angle),np.sin(angle);ct,st=np.cos(tilt),np.sin(tilt)
    transform=np.eye(4)
    transform[:3,:3]=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@np.array([[1.,0.,0.],[0.,ct,-st],[0.,st,ct]])
    transform[:3,3]=[.3,-.2,.1]
    records=_door_records()
    for row in records:row['T_world_geom']=(transform@row['T_world_geom']).tolist()
    scene={'snapshot':{'records':records}}
    before=deepcopy(scene)
    tcp=transform@np.eye(4);tcp[:3,3]=[.4,.29,start_z]
    inner=tcp.copy();inner[:3,3]=[.38,.35,.21]
    panel=np.asarray(records[0]['T_world_geom']);size=np.asarray(records[0]['geom_size'])
    corners=np.array([panel[:3,3]+panel[:3,:3]@(size*sign) for sign in product((-1.,1.),repeat=3)])
    actual_top=corners[:,2].max()
    lifted,details=handle_pull_retreat_pose(scene,tcp,nominal_lift_m=.015)
    np.testing.assert_array_equal(lifted[:2,3],tcp[:2,3])
    np.testing.assert_array_equal(lifted[:3,:3],tcp[:3,:3])
    assert lifted[2,3]==pytest.approx(max(start_z+.065,actual_top+.05))
    assert details['door_top_world_z_m']==pytest.approx(actual_top)
    assert details['actual_lift_m']==pytest.approx(lifted[2,3]-start_z)
    waypoints,geometry=door_wrap_poses(scene,lifted,inner)
    n,tangent=geometry['outward_xy'],geometry['toward_free_edge_xy']
    outer,inside=waypoints
    assert np.dot(outer[:2,3]-geometry['center_xy'],n)>=.08-1e-12
    assert np.dot(inside[:2,3]-geometry['center_xy'],n)<=-.08+1e-12
    for alpha in np.linspace(0.,1.,11):
        point=(1-alpha)*outer[:2,3]+alpha*inside[:2,3]
        assert np.dot(point-geometry['free_edge_xy'],tangent)>=.08-1e-12
    for target in waypoints:
        np.testing.assert_array_equal(target[:3,:3],tcp[:3,:3])
        assert target[2,3]==lifted[2,3]
    # Even a lower measured lift endpoint must not lower the wrap targets below the door top.
    for target in door_wrap_poses(scene,tcp,inner)[0]:
        assert target[2,3]>=actual_top+.05-1e-12
    assert scene==before


@pytest.mark.parametrize('failed_step',[None,0,1])
def test_wrap_uses_measured_start_after_each_segment_without_visual_hooks(tmp_path,monkeypatch,failed_step):
    tcp = np.eye(4); tcp[:3,3] = [.4,.25,.2]
    inner = tcp.copy(); inner[:3,3] = [.38,.35,.21]
    def observed(pose,revision):
        return {'snapshot':{'records':_door_records(),'snapshot_sha256':str(revision)},
                'provenance':{'tcp_poses_world':{'right':pose.tolist()}},}
    initial = observed(tcp,0); initial['snapshot']['active_group']='right'
    pending = []; calls = []; hooks=[]
    def run(**kwargs):
        index = len(calls)
        assert kwargs['scene']['snapshot']['snapshot_sha256'] == str(index)
        assert kwargs['contact_policy'] == 'avoid_door'
        calls.append(kwargs)
        if index == failed_step:
            return {'success':False,'execution':{'failure':{'code':'blocked','message':'blocked'}}}
        next_scene = observed(kwargs['target'],index+1)
        next_scene['snapshot']['active_group']='right'; pending.append(next_scene)
        return {'success':True}
    def observe(): return pending.pop(0)
    observe.after_door_phase=lambda *_:hooks.append('unexpected_visual_keyframe')
    monkeypatch.setattr(door,'_run_clearance_motion',run)
    report, actual = door._run_open_door_wrap(scene=initial,inner_target=inner,
        observe_collision_scene=observe,make_runtime=None,planner_pool=None,
        output_dir=tmp_path,seed=123,planner_mode=None)
    assert report['success'] is (failed_step is None)
    assert len(calls) == (2 if failed_step is None else failed_step+1)
    assert actual['snapshot']['snapshot_sha256'] == str(2 if failed_step is None else failed_step)
    assert not hooks and not pending
    if failed_step is not None: assert report['first_failure']['code']=='blocked'


def test_finished_subtask_does_not_repeat_retreat(tmp_path,monkeypatch):
    events=[];observations=[]
    def observe():
        value={'frame':len(observations)};observations.append(value);return value
    observe.after_door_phase=lambda phase:events.append(phase)
    def skill(**kwargs):
        assert kwargs['wrap_open_handoff'] is (kwargs['skill_id']=='push_open')
        kwargs['observe_collision_scene']()
        events.append(kwargs['skill_id']+'_complete')
        return {'success':True,'status':'executed','postcondition':{
            'status':'pass','source':'observed_door_angle'}}
    monkeypatch.setattr(door,'run_observed_door_skill',skill)
    result=door.run_observed_door_subtask(part='open',observe_collision_scene=observe,
        make_runtime=lambda _:None,planner_pool=object(),output_dir=tmp_path,config_path='unused',
        execute=True,max_microwave_translation_m=.005,max_microwave_rotation_rad=.1,
        max_start_error_rad=.02,max_gripper_width_error_m=.005,max_door_angle_error_rad=.05)
    assert result['success']
    assert events==['handle_pull_complete','post_contact','push_open_complete']
    assert len(observations)==2


@pytest.mark.parametrize('part,execute',[('close',True),('open',False)])
def test_other_paths_keep_original_observer_and_never_retreat(tmp_path,monkeypatch,part,execute):
    observe=lambda:None
    def skill(**kwargs):
        assert kwargs['observe_collision_scene'] is observe
        return {'success':False,'status':'validated_prefix','first_failure':{'code':'not_executed'}}
    monkeypatch.setattr(door,'run_observed_door_skill',skill)
    door.run_observed_door_subtask(part=part,observe_collision_scene=observe,
        make_runtime=lambda _:None,planner_pool=object(),output_dir=tmp_path,config_path='unused',
        execute=execute,max_microwave_translation_m=.005,max_microwave_rotation_rad=.1,
        max_start_error_rad=.02,max_gripper_width_error_m=.005,max_door_angle_error_rad=.05)
