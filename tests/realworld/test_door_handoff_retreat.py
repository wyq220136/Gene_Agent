"""仅验证松爪后、上抬前退让的类型合同，禁止阶段结束后重复后退。"""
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
    opened_door_geometry, outward_retreat_pose, outward_retreat_candidates, door_wrap_poses)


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


@pytest.mark.parametrize('mode,success_at,failure_kind,execution_success',[
    (None,0,'goal_ik_no_solution',True),('development',0,'goal_ik_no_solution',True),
    (None,None,'start_collision',True),(None,1,'goal_ik_no_solution',True),
    (None,2,'goal_ik_no_solution',True),(None,None,'goal_ik_no_solution',True),
    (None,1,'goal_ik_no_solution',False)])
def test_handoff_uses_real_motion_types_and_runtime_signature(
        tmp_path,monkeypatch,mode,success_at,failure_kind,execution_success):
    import gene_agent.realworld.planning as planning
    import gene_agent.tasks.policies.microwave_task.planning.door_scene as scenes
    tcp=np.eye(4);tcp[:3,:3]=np.diag([1.,-1.,-1.]);tcp[:3,3]=[.25,.3,.18]
    reference=tcp.copy();reference[:3,3]=[.4,.2,.19]
    scene={'snapshot':{'active_group':'right','snapshot_sha256':'source','records':_door_records(),
                       'base_from_world':np.linalg.inv(_base_pose()).tolist()},
           'provenance':{'tcp_poses_world':{'right':tcp.tolist()},
                         'gripper_widths_m':{'right':.0792},'door_angle_rad':.5}}
    before=deepcopy(scene)
    events=[];received=[]
    start=JointState(tuple(f'right_joint_{i}' for i in range(1,8)),(0.,)*7)
    ref=PlanningSceneRef(0,'handoff','door-contact transition')
    resolved=PlannerMode(mode or PlannerMode.CUDA_GRAPH_BENCHMARK)
    def export(actual,phase,*,output_dir):
        assert actual is scene and isinstance(phase,DoorPhase)
        assert phase.contact_policy=='door_contact'
        assert phase.motion_kind=='linear_tcp'
        assert phase.gripper_width_m==.0792
        events.append('export')
        return {**scene,'snapshot':{**scene['snapshot'],'snapshot_sha256':'handoff'}}
    def plan(request):
        assert isinstance(request,MotionRequest)
        assert isinstance(request.start,JointState)
        assert isinstance(request.scene,PlanningSceneRef)
        assert request.scene is ref and request.operation is MotionOperation.LINEAR_TCP
        assert request.planner_mode is resolved and request.seed==123
        target=request.target.matrix
        assert target[2,3]==tcp[2,3]
        distance=(.05,.03,.02)[len(received)]
        np.testing.assert_allclose(target[:3,3]-tcp[:3,3],[0.,-distance,0.])
        np.testing.assert_array_equal(target[:3,:3],tcp[:3,:3])
        assert request.start is start and request.approximate_ik_budget is None
        success=len(received)==success_at
        received.append(request);events.append('plan')
        return MotionResult(request.request_id,request.operation,success,'curobo',resolved,.1,
            goal_state=start if success else None,
            trajectory=JointTrajectory(start.joint_names,(0.,1.),(start.positions_rad,start.positions_rad)) if success else None,
            failure=None if success else MotionFailure(MotionFailureKind(failure_kind),'blocked'))
    def context(actual,*,group,planner_pool,seed,planner_mode):
        assert group=='right' and planner_mode is resolved
        assert actual['snapshot']['snapshot_sha256']==ref.snapshot_sha256
        events.append('context')
        return {'start':start,'scene':ref,'planner':SimpleNamespace(plan=plan)}
    class Runtime:
        def run_motion_stage(self,stage:SkillStage,*,execute=False):
            assert isinstance(stage,SkillStage) and isinstance(stage.result,MotionResult)
            assert stage.request is received[-1] and stage.result.request_id==stage.request.request_id
            assert execute is True and stage.status=='planned'
            events.append('execute')
            return {'success':execution_success,'status':'executed' if execution_success else 'failed',
                    **({} if execution_success else {'failure':{'code':'execution_failed'}})}
    def runtime(snapshot):
        assert snapshot=='handoff'
        return Runtime()
    monkeypatch.setattr(scenes,'export_observed_door_stage_scene',export)
    monkeypatch.setattr(planning,'prepare_plan_only_context',context)
    result=door._run_pre_lift_retreat(scene=scene,handle_result={'stages':[
        {'phase_id':'handle_pull/01_pregrasp','plan':{'requested_tcp_pose_world':reference.tolist()}}]},
        make_runtime=runtime,planner_pool=object(),output_dir=tmp_path,seed=123,planner_mode=mode)
    expected_count=success_at+1 if success_at is not None else (1 if failure_kind=='start_collision' else 3)
    success=success_at is not None and execution_success
    assert result['success'] is success
    assert events==['export','context']+['plan']*expected_count+(['execute'] if success_at is not None else [])
    assert len(result['candidate_attempts'])==expected_count
    assert len({request.request_id for request in received})==expected_count
    assert result['selected_candidate_index']==success_at
    assert json.loads((tmp_path/'transition_result.json').read_text())['success'] is success
    assert scene==before


@pytest.mark.parametrize('angle',[0., .5, -1.2, np.pi])
def test_retreat_follows_outward_normal_and_wrap_follows_edge_under_world_transform(angle):
    records = _door_records()
    c, s = np.cos(angle), np.sin(angle)
    transform = np.eye(4); transform[:2,:2] = [[c,-s],[s,c]]
    transform[:3,3] = [.3,-.2,.1]
    for row in records:
        row['T_world_geom'] = (transform @ row['T_world_geom']).tolist()
    scene = {'snapshot':{'records':records,
                         'base_from_world':np.linalg.inv(transform@_base_pose()).tolist()}}
    before = deepcopy(scene)
    tcp = np.eye(4); tcp[:3,3] = [.4,.29,.2]; tcp = transform @ tcp
    inner = np.eye(4); inner[:3,3] = [.38,.35,.21]; inner = transform @ inner
    outward, retreat_geometry = outward_retreat_pose(scene,tcp)
    candidates,_=outward_retreat_candidates(scene,tcp)
    assert len({tuple(row['target'].ravel()) for row in candidates})==3
    geometry=opened_door_geometry(scene)
    direction=geometry['outward_world']
    np.testing.assert_allclose(retreat_geometry['outward_world'],direction)
    for row in candidates:
        step=row['target'][:3,3]-tcp[:3,3]
        np.testing.assert_allclose(step,row['outward_m']*direction,atol=1e-12)
        np.testing.assert_allclose(np.cross(step,direction),0.,atol=1e-12)
        assert np.dot(step,direction)>0.
        np.testing.assert_array_equal(row['target'][:3,:3],tcp[:3,:3])
    # 基座位置改变不影响门板法向撤离。
    shifted=deepcopy(scene);shifted['snapshot']['base_from_world']=np.eye(4).tolist()
    np.testing.assert_array_equal(outward_retreat_pose(shifted,tcp)[0],outward)
    n, tangent = geometry['outward_xy'], geometry['toward_free_edge_xy']
    assert np.dot(n,np.asarray(records[1]['T_world_geom'])[:2,3]-geometry['center_xy']) < 0.
    waypoints, _ = door_wrap_poses(scene,outward,inner)
    outer, inside = waypoints
    assert np.dot(outer[:2,3]-geometry['center_xy'],n) >= .08-1e-12
    assert np.dot(inside[:2,3]-geometry['center_xy'],n) <= -.08+1e-12
    # 跨越门板平面的整段均在自由边之外8cm，不穿过门板。
    for alpha in np.linspace(0.,1.,11):
        point = (1-alpha)*outer[:2,3]+alpha*inside[:2,3]
        assert np.dot(point-geometry['free_edge_xy'],tangent) >= .08-1e-12
    for target in (outward,*waypoints):
        np.testing.assert_array_equal(target[:3,:3],tcp[:3,:3])
        assert target[2,3] == tcp[2,3]
    assert scene == before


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


def test_retreat_uses_full_outward_normal_of_tilted_panel():
    tilt=np.deg2rad(15.);c,s=np.cos(tilt),np.sin(tilt)
    transform=np.eye(4);transform[:3,:3]=[[1.,0.,0.],[0.,c,-s],[0.,s,c]]
    records=_door_records()
    for row in records:row['T_world_geom']=(transform@row['T_world_geom']).tolist()
    scene={'snapshot':{'records':records}}
    tcp=np.eye(4);tcp[:3,3]=[.4,.29,.2]
    candidates,geometry=outward_retreat_candidates(scene,tcp)
    expected=transform[:3,:3]@np.array([0.,-1.,0.])
    np.testing.assert_allclose(geometry['outward_world'],expected)
    for row in candidates:
        np.testing.assert_allclose(row['target'][:3,3]-tcp[:3,3],row['outward_m']*expected)
        np.testing.assert_array_equal(row['target'][:3,:3],tcp[:3,:3])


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
    monkeypatch.setattr(door,'_run_pre_lift_retreat',lambda **_:pytest.fail('post-skill duplicate retreat'))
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
    monkeypatch.setattr(door,'_run_pre_lift_retreat',lambda **_:pytest.fail('unexpected retreat'))
    door.run_observed_door_subtask(part=part,observe_collision_scene=observe,
        make_runtime=lambda _:None,planner_pool=object(),output_dir=tmp_path,config_path='unused',
        execute=execute,max_microwave_translation_m=.005,max_microwave_rotation_rad=.1,
        max_start_error_rad=.02,max_gripper_width_error_m=.005,max_door_angle_error_rad=.05)
