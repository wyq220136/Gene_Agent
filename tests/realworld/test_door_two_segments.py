"""固定45°中间检查，段内连续推门；设备和规划服务均为离线替身。"""
import math
from dataclasses import replace
import numpy as np
import pytest
from gene_agent.realworld.microwave import door, door_macro, door_push_chain as chain
from gene_agent.realworld.microwave.door_planning import push_step_with_checkpoint
from gene_agent.skills.library.door.sequence import DoorPhase
from gene_agent.knowledge.operation.door_push import _door_angles
from tests.realworld.test_door_continuous_push import stage, scene


@pytest.mark.parametrize('start',[25.,26.404,32.,44.,45.,52.])
def test_waypoint_sampling_hits_fixed_45_and_85_from_actual_start(start):
    step=push_step_with_checkpoint(start,85.,5.,45.)
    angles=np.degrees(_door_angles(math.radians(start),math.radians(85),math.radians(step)))
    assert max(np.diff(angles))<=5.+1e-8
    assert angles[0]==pytest.approx(start) and angles[-1]==pytest.approx(85.)
    if start<45:assert any(abs(a-45.)<1e-8 for a in angles)


@pytest.mark.parametrize('approved',[True,False])
@pytest.mark.parametrize('middle,frame,fresh,final,expected',[
    (46.,2,True,84.,'continue'),(60.,2,True,95.,'continue'),
    (35.,2,True,70.,'continue'),(90.,2,True,90.,'skip_remaining'),
    (46.,1,True,85.,'stale'),(46.,2,False,85.,'missing')])
def test_two_dispatches_adjust_output_and_handoff_error_instead_of_rejecting_angle(
        tmp_path,monkeypatch,approved,middle,frame,fresh,final,expected):
    events=[];planned_stages={};builds=[];segments=[]
    phases=tuple(DoorPhase(f'push_open/push_{i}','push_open',f'push_{i}',np.eye(4),
        math.radians(a),.02,'linear_tcp','door_contact') for i,a in enumerate([35.,45.,65.,85.],1))
    targets={'phases':phases,'resolved_config':{'push_open_checkpoint_deg':45.,
        'push_visual_feedback':{'enabled':True}}}
    states=[scene(1,26.,0.),scene(frame,middle,.2),scene(3,final,.4)]
    if not fresh:states[1]['provenance']['perception_refresh']['refreshed_object_ids']=[]
    def observe():events.append('observe');return states.pop(0)
    observe.make_push_angle_reader=lambda _:pytest.fail('must not start in-motion vision')
    observe.after_door_phase=lambda phase:events.append('measure:'+phase.phase_id)
    if approved:observe.approve_macro=lambda *a:events.append('approve') or True
    def build(actual,**kw):
        if 'feedback_target_deg' not in kw:return targets
        builds.append((actual,kw['feedback_target_deg']))
        phase=replace(phases[-1],phase_id='push_open/new_push',name='push_1',
            door_angle_rad=math.radians(kw['feedback_target_deg']))
        return {'phases':(phase,),'resolved_config':{'push_open_checkpoint_deg':None}}
    monkeypatch.setattr(door,'build_observed_door_skill_targets',build)
    monkeypatch.setattr(door,'rebase_observed_door_skill_targets',lambda current,*a,**k:{**current,'target_rebase':{}})
    def plan(actual,current,index,**kw):
        events.append('plan')
        assert actual['provenance']['source_frame_number']==(1 if not segments else 2)
        checkpoint=chain.push_checkpoint_phase(current,index);selected=[];plans={}
        q=actual['provenance']['joint_positions_by_group_rad']['right'][0]
        for phase in current['phases'][index:]:
            selected.append(phase)
            ref=phase.phase_id+str(len(segments));planned_stages[ref]=stage(len(planned_stages)+1,q,q+.1);q+=.1
            plans[phase.phase_id]={'success':True,'skill_stage_ref':ref}
            if checkpoint is not None and phase.phase_id==checkpoint.phase_id:break
        segments.append(selected)
        return {'success':True,'macro':'push','targets':current,'samples':[],
            'plans':plans,'selection':{}}
    monkeypatch.setattr(door_macro,'plan_door_macro',plan)
    monkeypatch.setattr(chain,'load_planned_door_skill_stage',lambda ref:planned_stages[ref])
    class Runtime:
        def run_motion_stage(self,combined,*,execute):
            events.append('execute');return {'success':True,'status':'executed'}
    result=door.run_observed_door_skill(skill_id='push_open',observe_collision_scene=observe,
        make_runtime=lambda _:Runtime(),planner_pool=object(),output_dir=tmp_path,config_path='unused',execute=True,
        max_microwave_translation_m=.02,max_microwave_rotation_rad=.1,max_start_error_rad=.02,
        max_gripper_width_error_m=.005,max_door_angle_error_rad=math.radians(5))
    valid=expected in {'continue','skip_remaining'}
    assert result['success'] is valid,result
    assert events.count('execute')==(2 if expected=='continue' else 1)
    assert events.count('observe')==(3 if expected=='continue' else 2)
    assert result['stages'][0]['source_phase_ids']==[p.phase_id for p in phases[:2]]
    if valid:
        feedback=result['stages'][0]['checkpoint_feedback']
        assert feedback['signed_error_deg']==pytest.approx(middle-45.)
        handoff=result['door_angle_handoff']
        assert handoff['signed_error_deg']==pytest.approx((final if expected=='continue' else middle)-85.)
        assert result['postcondition']['status']=='pass'
        assert result['postcondition']['evidence']['completion_semantics']=='measured_angle_handoff'
        assert result['first_failure'] is None
        if expected=='continue':
            assert len(builds)==1 and builds[0][0]['provenance']['door_angle_rad']==math.radians(middle)
            assert builds[0][1]==pytest.approx(math.degrees(feedback['command_target_rad']))
            if middle>45:assert middle<builds[0][1]<85.
            else:assert builds[0][1]==pytest.approx(85.)
        else:assert builds==[]
    else:assert result['first_failure']['code']=='door_checkpoint_observation_missing'
    assert not list(tmp_path.rglob('feedback_summary.json'))


def test_real_macro_plans_only_to_current_fixed_checkpoint(tmp_path,monkeypatch):
    """覆盖生产宏规划的截止点，而不依赖GPU、机器人或大场景资产。"""
    import mujoco
    from types import SimpleNamespace
    from gene_agent.motion.model import JointTrajectory
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="q"/><geom size=".01" mass="1"/></body><body><joint name="microwave_door_joint"/><geom size=".01" mass="1"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model)
    frozen=SimpleNamespace(model=model,data=data,robot_metadata={})
    monkeypatch.setattr(door_macro,'frozen_geometry',lambda scene:frozen)
    monkeypatch.setattr(door_macro,'predicted_scene',lambda actual,*a:{'snapshot':actual['snapshot'],
        'provenance':{**actual['provenance']}})
    monkeypatch.setattr(door_macro,'select_observed_door_phase_candidate',lambda actual,targets,**kw:(targets,None))
    planned=[];paths={}
    phases=tuple(DoorPhase(f'push_open/push_{i}','push_open',f'push_{i}',np.eye(4),
        math.radians(a),.02,'linear_tcp','door_contact') for i,a in enumerate([35.,45.,65.,85.],1))
    targets={'phases':phases,'resolved_config':{'push_open_checkpoint_deg':45.}}
    def plan(actual,current,phase_id,**kw):
        planned.append(phase_id)
        paths[phase_id]=SimpleNamespace(result=SimpleNamespace(trajectory=JointTrajectory(
            ('q',),(0.,.01),((float(data.qpos[0]),),(float(data.qpos[0])+.01,)))))
        return {'success':True,'skill_stage_ref':phase_id}
    monkeypatch.setattr(door_macro,'plan_observed_door_stage',plan)
    monkeypatch.setattr(door_macro,'load_planned_door_skill_stage',lambda name:paths[name])
    initial={'snapshot':{'active_group':'right','snapshot_sha256':'same'},'provenance':{'door_angle_rad':math.radians(25)}}
    first=door_macro.plan_door_macro(initial,targets,0,planner_pool=None,output_dir=tmp_path/'first')
    assert first['success'] and planned==[p.phase_id for p in phases[:2]]
    planned.clear()
    second=door_macro.plan_door_macro(initial,targets,2,planner_pool=None,output_dir=tmp_path/'second')
    assert second['success'] and planned==[p.phase_id for p in phases[2:]]
