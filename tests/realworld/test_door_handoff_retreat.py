"""仅验证拉门和推门之间退让的类型合同、调用顺序及观测次数。"""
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


@pytest.mark.parametrize('mode,success',[(None,True),('development',True),(None,False)])
def test_handoff_uses_real_motion_types_and_runtime_signature(tmp_path,monkeypatch,mode,success):
    import gene_agent.realworld.planning as planning
    import gene_agent.tasks.policies.microwave_task.planning.door_scene as scenes
    tcp=np.eye(4);tcp[:3,:3]=np.diag([1.,-1.,-1.]);tcp[:3,3]=[.25,.3,.18]
    reference=tcp.copy();reference[:3,3]=[.4,.2,.19]
    scene={'snapshot':{'active_group':'right','snapshot_sha256':'source'},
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
        assert np.isclose(np.linalg.norm(target[:2,3]-tcp[:2,3]),.05)
        np.testing.assert_array_equal(target[:3,:3],tcp[:3,:3])
        received.append(request);events.append('plan')
        return MotionResult(request.request_id,request.operation,success,'curobo',resolved,.1,
            goal_state=start if success else None,
            trajectory=JointTrajectory(start.joint_names,(0.,1.),(start.positions_rad,start.positions_rad)) if success else None,
            failure=None if success else MotionFailure(MotionFailureKind.START_COLLISION,'blocked'))
    def context(actual,*,group,planner_pool,seed,planner_mode):
        assert group=='right' and planner_mode is resolved
        assert actual['snapshot']['snapshot_sha256']==ref.snapshot_sha256
        return {'start':start,'scene':ref,'planner':SimpleNamespace(plan=plan)}
    class Runtime:
        def run_motion_stage(self,stage:SkillStage,*,execute=False):
            assert isinstance(stage,SkillStage) and isinstance(stage.result,MotionResult)
            assert stage.request is received[0] and stage.result.request_id==stage.request.request_id
            assert execute is True and stage.status=='planned'
            events.append('execute')
            return {'success':True,'status':'executed'}
    def runtime(snapshot):
        assert snapshot=='handoff'
        return Runtime()
    monkeypatch.setattr(scenes,'export_observed_door_stage_scene',export)
    monkeypatch.setattr(planning,'prepare_plan_only_context',context)
    result=door._run_handle_to_push_retreat(scene=scene,handle_result={'stages':[
        {'phase_id':'handle_pull/01_pregrasp','plan':{'requested_tcp_pose_world':reference.tolist()}}]},
        make_runtime=runtime,planner_pool=object(),output_dir=tmp_path,seed=123,planner_mode=mode)
    assert result['success'] is success
    assert events==(['export','plan','execute'] if success else ['export','plan'])
    assert json.loads((tmp_path/'transition_result.json').read_text())['success'] is success
    assert scene==before


@pytest.mark.parametrize('retreat_success',[True,False])
def test_retreat_is_only_between_completed_handle_and_push_without_capture(tmp_path,monkeypatch,retreat_success):
    events=[];observations=[]
    def observe():
        value={'frame':len(observations)};observations.append(value);return value
    observe.after_door_phase=lambda phase:events.append(phase)
    def skill(**kwargs):
        name=kwargs['skill_id'];kwargs['observe_collision_scene']()
        events.append(name+'_complete')
        return {'success':True,'status':'executed','postcondition':{
            'status':'pass','source':'observed_door_angle'}}
    def retreat(**kwargs):
        assert kwargs['scene'] is observations[-1]
        assert len(observations)==1
        assert events==['handle_pull_complete']
        events.append('retreat')
        return {'phase_id':'handle_to_push/retreat','success':retreat_success,'status':'executed' if retreat_success else 'failed'}
    monkeypatch.setattr(door,'run_observed_door_skill',skill)
    monkeypatch.setattr(door,'_run_handle_to_push_retreat',retreat)
    result=door.run_observed_door_subtask(part='open',observe_collision_scene=observe,
        make_runtime=lambda _:None,planner_pool=object(),output_dir=tmp_path,config_path='unused',
        execute=True,max_microwave_translation_m=.005,max_microwave_rotation_rad=.1,
        max_start_error_rad=.02,max_gripper_width_error_m=.005,max_door_angle_error_rad=.05)
    assert result['success'] is retreat_success
    assert events==(['handle_pull_complete','retreat','post_contact','push_open_complete']
                    if retreat_success else ['handle_pull_complete','retreat'])
    assert len(observations)==(2 if retreat_success else 1)


@pytest.mark.parametrize('part,execute',[('close',True),('open',False)])
def test_other_paths_keep_original_observer_and_never_retreat(tmp_path,monkeypatch,part,execute):
    observe=lambda:None
    def skill(**kwargs):
        assert kwargs['observe_collision_scene'] is observe
        return {'success':False,'status':'validated_prefix','first_failure':{'code':'not_executed'}}
    monkeypatch.setattr(door,'run_observed_door_skill',skill)
    monkeypatch.setattr(door,'_run_handle_to_push_retreat',lambda **_:pytest.fail('unexpected retreat'))
    door.run_observed_door_subtask(part=part,observe_collision_scene=observe,
        make_runtime=lambda _:None,planner_pool=object(),output_dir=tmp_path,config_path='unused',
        execute=execute,max_microwave_translation_m=.005,max_microwave_rotation_rad=.1,
        max_start_error_rad=.02,max_gripper_width_error_m=.005,max_door_angle_error_rad=.05)
