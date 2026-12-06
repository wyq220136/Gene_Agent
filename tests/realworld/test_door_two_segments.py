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
    (46.,2,True,84.,'pass'),(46.,2,True,95.,'final_fail'),
    (60.,2,True,85.,'checkpoint_fail'),(46.,1,True,85.,'stale_fail'),
    (46.,2,False,85.,'missing_fail')])
def test_two_dispatches_with_a_measured_checkpoint_and_no_in_motion_reader(
        tmp_path,monkeypatch,approved,middle,frame,fresh,final,expected):
    events=[]
    phases=tuple(DoorPhase(f'push_open/push_{i}','push_open',f'push_{i}',np.eye(4),
        math.radians(a),.02,'linear_tcp','door_contact') for i,a in enumerate([35.,45.,65.,85.],1))
    targets={'phases':phases,'resolved_config':{'push_open_checkpoint_deg':45.,
        'push_visual_feedback':{'enabled':True}}}  # 旧文件仍写true也不启用实时线程。
    sources={p.phase_id:stage(i,.1*(i-1),.1*i) for i,p in enumerate(phases,1)}
    states=[scene(1,26.,0.),scene(frame,middle,.2),scene(3,final,.4)]
    if not fresh:states[1]['provenance']['perception_refresh']['refreshed_object_ids']=[]
    def observe():events.append('observe');return states.pop(0)
    observe.make_push_angle_reader=lambda _:pytest.fail('must not start in-motion vision')
    observe.after_door_phase=lambda phase:events.append('measure:'+phase.phase_id)
    if approved:observe.approve_macro=lambda *a:events.append('approve') or True
    monkeypatch.setattr(door,'build_observed_door_skill_targets',lambda *a,**k:targets)
    monkeypatch.setattr(door,'rebase_observed_door_skill_targets',lambda current,*a,**k:{**current,'target_rebase':{}})
    def plan(actual,current,index,**kw):
        events.append('plan:'+str(index))
        # 第二段从45°检查后的实际机器人和门状态生成，不能提前发令。
        assert actual['provenance']['source_frame_number']==(1 if index==0 else 2)
        assert actual['provenance']['joint_positions_by_group_rad']['right']==([0.] if index==0 else [.2])
        assert index==0 or events[-2]=='observe'
        checkpoint=chain.push_checkpoint_phase(current,index)
        selected=[]
        for phase in phases[index:]:
            selected.append(phase)
            if checkpoint is not None and phase.phase_id==checkpoint.phase_id:break
        return {'success':True,'macro':'push','targets':targets,'samples':[],
            'plans':{p.phase_id:{'success':True,'skill_stage_ref':p.phase_id} for p in selected},'selection':{}}
    monkeypatch.setattr(door_macro,'plan_door_macro',plan)
    monkeypatch.setattr(chain,'load_planned_door_skill_stage',lambda name:sources[name])
    class Runtime:
        def run_motion_stage(self,combined,*,execute):
            events.append('execute:'+','.join(combined.details['source_phase_ids']))
            return {'success':True,'status':'executed'}
    result=door.run_observed_door_skill(skill_id='push_open',observe_collision_scene=observe,
        make_runtime=lambda _:Runtime(),planner_pool=object(),output_dir=tmp_path,config_path='unused',execute=True,
        max_microwave_translation_m=.02,max_microwave_rotation_rad=.1,max_start_error_rad=.02,
        max_gripper_width_error_m=.005,max_door_angle_error_rad=math.radians(5))
    checkpoints_ok=expected in {'pass','final_fail'}
    assert result['success'] is (expected=='pass'),result
    assert len([e for e in events if e.startswith('execute:')])==(2 if checkpoints_ok else 1)
    assert len([e for e in events if e.startswith('plan:')])==(2 if checkpoints_ok else 1)
    assert events.count('observe')==(3 if checkpoints_ok else 2)
    assert result['stages'][0]['source_phase_ids']==[p.phase_id for p in phases[:2]]
    if checkpoints_ok:
        assert result['stages'][1]['source_phase_ids']==[p.phase_id for p in phases[2:]]
        assert result['stages'][0]['checkpoint']['status']=='pass'
        assert result['push_execution_mode']=='two_segments_with_fixed_checkpoint'
    else:
        assert result['first_failure']['code']==('door_checkpoint_failed' if expected=='checkpoint_fail'
            else 'door_checkpoint_observation_missing')
    if expected=='final_fail':assert '超过' in result['first_failure']['message']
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
