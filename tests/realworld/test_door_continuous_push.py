"""整链先规划，只有一次执行和一次末帧观测；不连接硬件。"""
from dataclasses import replace
from types import SimpleNamespace
import math
import numpy as np
import pytest
from gene_agent.motion.model import JointState,JointTrajectory,MotionRequest,MotionResult,MotionOperation,PlanningSceneRef,PoseTarget
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.skills.library.door.sequence import DoorPhase
from gene_agent.realworld.microwave import door,door_macro,door_push_chain as chain


def stage(index,start,end):
    names=('q',);target=PoseTarget('world_tcp',np.eye(4))
    request=MotionRequest('r'+str(index),MotionOperation.LINEAR_TCP,'right',JointState(names,(start,)),
        target,PlanningSceneRef(index,'snapshot'+str(index),'saved'))
    trajectory=JointTrajectory(names,(0.,.5,1.),((start,),((start+end)/2,),(end,)))
    result=MotionResult(request.request_id,request.operation,True,'curobo',request.planner_mode,.2,
        goal_state=JointState(names,(end,)),trajectory=trajectory)
    return SkillStage(f'push_open/push_{index}','planned',target,request,result)


def test_combination_keeps_saved_path_and_continuous_strict_time():
    a,b=stage(1,0.,.1),stage(2,.1,.2)
    combined=chain.combine_push_stages([a,b])
    assert combined.result.trajectory.times_s==(0.,.5,1.,1.5,2.)
    np.testing.assert_allclose(np.asarray(combined.result.trajectory.positions_rad).ravel(),[0.,.05,.1,.15,.2])
    assert combined.request.start==a.request.start
    np.testing.assert_array_equal(combined.request.target.matrix,b.request.target.matrix)
    assert combined.details['source_phase_ids']==[a.name,b.name]
    assert combined.result.backend=='curobo'


def test_gap_and_unplanned_stage_are_rejected_instead_of_interpolated():
    with pytest.raises(ValueError,match='边界不连续'):
        chain.combine_push_stages([stage(1,0.,.1),stage(2,.15,.2)])
    with pytest.raises(ValueError,match='整个推门链'):
        chain.combine_push_stages([stage(1,0.,.1),SkillStage('bad','not_executed')])
    with pytest.raises(ValueError,match='plan_only'):
        chain.combine_push_stages([replace(stage(1,0.,.1),details={'execution_forbidden':True})])


def scene(frame,angle,q):
    return {'snapshot':{'snapshot_sha256':'snapshot1','active_group':'right'},
        'robot_metadata':{'joint_groups':{'right':['q']}},
        'provenance':{'joint_positions_by_group_rad':{'right':[q]},'gripper_widths_m':{'right':.02},
            'door_angle_rad':math.radians(angle),'source_frame_number':frame,'source_timestamp_ms':float(frame),
            'perception_refresh':{'refreshed_object_ids':['Microwave/Microwave_0'],'estimated_object_ids':[]}}}


@pytest.mark.parametrize('task_wrapped',[True,False])
@pytest.mark.parametrize('visual_feedback',[True,False])
@pytest.mark.parametrize('approved',[True,False])
@pytest.mark.parametrize('final_angle,success',[(79.,True),(90.,False)])
def test_whole_push_plans_once_executes_once_observes_once_at_end(tmp_path,monkeypatch,approved,final_angle,success,visual_feedback,task_wrapped):
    events=[];phases=tuple(DoorPhase(f'push_open/push_{i}','push_open',f'push_{i}',np.eye(4),math.radians(a),.02,'linear_tcp','door_contact') for i,a in enumerate([45.,65.,80.],1))
    targets={'phases':phases,'resolved_config':{'push_visual_feedback':{'enabled':visual_feedback}}};sources={p.phase_id:stage(i, .1*(i-1),.1*i) for i,p in enumerate(phases,1)}
    observations=[scene(1,26.,0.),scene(2,final_angle,.3)]
    def observe():events.append('observe');return observations.pop(0)
    observe.after_door_phase=lambda phase:events.append('measure_after:'+phase.phase_id)
    if visual_feedback:
        import time
        observe.make_push_angle_reader=lambda _:lambda:dict(angle_rad=math.radians(78),
            frame_number=3,observed_at_unix_ms=time.time()*1000,predicted=False)
    if approved:
        def approve(*a):events.append('approve');return True
        observe.approve_macro=approve
    if task_wrapped:
        from gene_agent.realworld.scene_drift import bind_live_scene_guard, SceneDriftLimits
        observe,_=bind_live_scene_guard(observe,lambda _:None,
            limits=SceneDriftLimits(.01,.05,.02,.005,.03))
    monkeypatch.setattr(door,'build_observed_door_skill_targets',lambda *a,**kw:targets)
    monkeypatch.setattr(door,'rebase_observed_door_skill_targets',lambda *a,**kw:{**targets,'target_rebase':{}})
    def macro(actual,current,index,**kw):
        events.append('plan_macro')
        assert actual['provenance']['source_frame_number']==1 and index==0
        for phase in phases:events.append('planned:'+phase.phase_id)
        return {'success':True,'macro':'push','targets':targets,'samples':[],
            'plans':{p.phase_id:{'success':True,'skill_stage_ref':p.phase_id} for p in phases},'selection':{}}
    monkeypatch.setattr(door_macro,'plan_door_macro',macro)
    monkeypatch.setattr(chain,'load_planned_door_skill_stage',lambda name:sources[name])
    monkeypatch.setattr(door,'select_observed_door_phase_candidate',lambda *a,**kw:pytest.fail('no per-point selection after complete planning'))
    class Runtime:
        execution_guard=None
        def run_motion_stage(self,combined,*,execute):
            assert execute and combined.name=='push_open/continuous_push'
            assert len(combined.details['source_phase_ids'])==3
            events.append('execute_chain')
            if visual_feedback:
                from gene_agent.realworld.motion_feedback import MotionFeedbackStop
                with pytest.raises(MotionFeedbackStop):self.execution_guard()
                return {'success':True,'status':'feedback_stopped','planned_endpoint_reached':False}
            return {'success':True,'status':'executed'}
    result=door.run_observed_door_skill(skill_id='push_open',observe_collision_scene=observe,
        make_runtime=lambda _:Runtime(),planner_pool=object(),output_dir=tmp_path,config_path='unused',execute=True,
        max_microwave_translation_m=.02,max_microwave_rotation_rad=.1,max_start_error_rad=.02,
        max_gripper_width_error_m=.005,max_door_angle_error_rad=math.radians(5))
    assert result['success'] is success,result
    assert events.count('plan_macro')==events.count('execute_chain')==1
    assert events.count('observe')==2
    assert [e for e in events if e.startswith('measure_after:')]==['measure_after:push_open/push_3']
    assert events.index('planned:push_open/push_3')<events.index('execute_chain')
    assert len(result['stages'])==1
    assert result['push_execution_mode']==('plan_once_continuous_with_visual_stop' if visual_feedback
        else 'plan_once_execute_once_observe_at_end')
    if visual_feedback:
        assert result['stages'][0]['execution']['planned_endpoint_reached'] is False
        assert result['stages'][0]['visual_feedback']['stop_evidence']
    if not success:assert '超过' in result['first_failure']['message']


def test_failed_chain_planning_sends_no_commands(tmp_path,monkeypatch):
    phase=DoorPhase('push_open/push_1','push_open','push_1',np.eye(4),math.radians(80),.02,'linear_tcp','door_contact')
    monkeypatch.setattr(door,'build_observed_door_skill_targets',lambda *a,**kw:{'phases':(phase,)})
    monkeypatch.setattr(door_macro,'plan_door_macro',lambda *a,**kw:{'success':False,'failure_phase':phase.phase_id,'failure_category':'goal_ik_no_solution'})
    def forbidden(*a):pytest.fail('failed whole-chain plan must not create runtime')
    result=door.run_observed_door_skill(skill_id='push_open',observe_collision_scene=lambda:scene(1,26,0.),
        make_runtime=forbidden,planner_pool=object(),output_dir=tmp_path,config_path='unused',execute=True,
        max_microwave_translation_m=.02,max_microwave_rotation_rad=.1,max_start_error_rad=.02,
        max_gripper_width_error_m=.005,max_door_angle_error_rad=math.radians(5))
    assert not result['success'] and result['first_failure']['code']=='goal_ik_no_solution'


def test_combined_stage_passes_real_runtime_preflight_and_one_robot_dispatch():
    from gene_agent.realworld.runtime import RealWorldRuntime
    combined=chain.combine_push_stages([stage(1,0.,.1),stage(2,.1,.2)])
    calls=[]
    class Robot:
        group='right'
        def read_joint_state(self):return JointState(('q',),(0.,))
        def preflight_trajectory(self,path,**kw):
            calls.append('preflight');assert len(path.times_s)==5
        def execute_trajectory(self,path,**kw):
            calls.append('execute');assert path is combined.result.trajectory
            assert kw['max_start_error_rad']==.02
            return JointState(('q',),path.positions_rad[-1])
    runtime=RealWorldRuntime(Robot(),scene_snapshot_sha256='snapshot1',max_start_error_rad=.02,
        tcp_height_fn=lambda q:.2,min_tcp_z_m=.08)
    result=runtime.run_motion_stage(combined,execute=True)
    assert result['success'] and result['measured_end']['positions_rad']==[.2]
    assert calls==['preflight','execute']
