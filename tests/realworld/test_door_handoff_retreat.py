"""验证松爪后短上抬、绕自由边换位及姿态交接的真机合同。"""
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


@pytest.mark.parametrize('motion_kind',['plan','linear_tcp'])
@pytest.mark.parametrize('mode,planning_success,execution_success',[
    (None,True,True),('development',True,True),(None,False,True),(None,True,False)])
def test_wrap_motion_uses_real_motion_types_and_runtime_signature(
        tmp_path,monkeypatch,mode,planning_success,execution_success,motion_kind):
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
        assert phase.contact_policy=='avoid_door' and phase.motion_kind==motion_kind
        assert phase.gripper_width_m==.0792
        events.append('export')
        return {**scene,'snapshot':{**scene['snapshot'],'snapshot_sha256':'handoff'}}
    def plan(request):
        assert isinstance(request,MotionRequest)
        assert request.start is start and request.scene is ref
        assert request.operation is MotionOperation(motion_kind)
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
        planner_mode=mode,details={'source':'handle_to_push_free_edge_wrap'},motion_kind=motion_kind)
    assert result['success'] is (planning_success and execution_success)
    assert events==['export','context','plan']+(['execute'] if planning_success else [])
    assert json.loads((tmp_path/'transition_result.json').read_text())['success']==result['success']


@pytest.mark.parametrize('angle',[0.,.5,-1.2,np.pi])
@pytest.mark.parametrize('tilt',[0.,np.deg2rad(15.)])
@pytest.mark.parametrize('start_z',[.20,.65])
def test_short_lift_and_wrap_go_around_edge_with_continuous_orientation(angle,tilt,start_z):
    from itertools import product
    from scipy.spatial.transform import Rotation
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
    inner[:3,:3]=tcp[:3,:3]@Rotation.from_euler("x",60.,degrees=True).as_matrix()
    panel=np.asarray(records[0]['T_world_geom']);size=np.asarray(records[0]['geom_size'])
    corners=np.array([panel[:3,3]+panel[:3,:3]@(size*sign) for sign in product((-1.,1.),repeat=3)])
    actual_top=corners[:,2].max()
    lifted,details=handle_pull_retreat_pose(scene,tcp,nominal_lift_m=.015)
    np.testing.assert_array_equal(lifted[:2,3],tcp[:2,3])
    np.testing.assert_array_equal(lifted[:3,:3],tcp[:3,:3])
    assert lifted[2,3]==pytest.approx(start_z+.015)
    assert details['actual_lift_m']==pytest.approx(lifted[2,3]-start_z)
    waypoints,geometry=door_wrap_poses(scene,lifted,inner)
    n,tangent=geometry['outward_xy'],geometry['toward_free_edge_xy']
    outer,inside=waypoints
    assert np.dot(outer[:2,3]-geometry['center_xy'],n)>=.08-1e-12
    assert np.dot(inside[:2,3]-geometry['center_xy'],n)<=-.08+1e-12
    for alpha in np.linspace(0.,1.,11):
        point=(1-alpha)*outer[:2,3]+alpha*inside[:2,3]
        assert np.dot(point-geometry['free_edge_xy'],tangent)>=.08-1e-12
    expected_height=max(lifted[2,3],inner[2,3])
    assert outer[2,3]==pytest.approx(.5*(lifted[2,3]+expected_height))
    assert inside[2,3]==expected_height
    angle=Rotation.from_matrix(tcp[:3,:3].T@outer[:3,:3]).magnitude()
    assert angle==pytest.approx(np.deg2rad(30.))
    np.testing.assert_allclose(inside[:3,:3],inner[:3,:3],atol=1e-12)
    if start_z==.20:
        # A low TCP is allowed to go around the free edge instead of being forced over the top.
        assert max(outer[2,3],inside[2,3])<actual_top+.05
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
        assert kwargs['motion_kind'] == 'plan'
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


@pytest.mark.parametrize('nominal,expected',[(.014956453082817872,.014956453082817872),(.12,.02)])
def test_short_lift_caps_large_nominal_displacement_without_inspecting_objects(nominal,expected):
    tcp=np.eye(4);tcp[:3,3]=[.248678899,.318414435,.161028233]
    target,details=handle_pull_retreat_pose({},tcp,nominal_lift_m=nominal)
    np.testing.assert_array_equal(target[:2,3],tcp[:2,3])
    np.testing.assert_array_equal(target[:3,:3],tcp[:3,:3])
    assert target[2,3]==pytest.approx(tcp[2,3]+expected)
    assert details['actual_lift_m']==expected and details['max_lift_m']==.02
