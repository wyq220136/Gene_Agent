"""闭环推门达到角度即停止；预测角或旧帧不能驱动下一段。"""
from types import SimpleNamespace
import math
import numpy as np
import pytest
from gene_agent.realworld.microwave import door as module
from gene_agent.skills.library.door.sequence import DoorPhase


def state(frame,angle,q):
    return {'snapshot':{'snapshot_sha256':str(frame),'active_group':'right'},
        'provenance':{'joint_positions_by_group_rad':{'right':[q]},'gripper_widths_m':{'right':.02},
            'door_angle_rad':math.radians(angle),'source_frame_number':frame,'source_timestamp_ms':float(frame),
            'perception_refresh':{'refreshed_object_ids':['Microwave/Microwave_0'],'estimated_object_ids':[]}},
        'robot_metadata':{'joint_groups':{'right':['q']}}}


@pytest.mark.parametrize('angles,frames,expected_calls,expected_success,decision',[
    ([50.,78.],[2,3],2,True,'stop_reached'),
    ([90.],[2],1,False,'stop_over_target'),
    ([50.],[1],1,False,'stop_unknown')])
def test_feedback_stops_remaining_pushes(tmp_path,monkeypatch,angles,frames,expected_calls,expected_success,decision):
    phases=tuple(DoorPhase(f'push_open/{i:02d}_push_{i}', 'push_open',f'push_{i}',np.eye(4),math.radians(a),.02,'linear_tcp','door_contact') for i,a in enumerate([45.,65.,80.]))
    targets={'phases':phases};scenes=[state(1,26.,0.)]+[state(f,a,.1*(i+1)) for i,(a,f) in enumerate(zip(angles,frames))]
    monkeypatch.setattr(module,'build_observed_door_skill_targets',lambda *a,**kw:targets)
    monkeypatch.setattr(module,'rebase_observed_door_skill_targets',lambda *a,**kw:{**targets,'target_rebase':{}})
    monkeypatch.setattr(module,'select_observed_door_phase_candidate',lambda scene,t,**kw:(t,None))
    monkeypatch.setattr(module,'plan_observed_door_stage',lambda *a,**kw:{'success':True,'stage_collision_snapshot_sha256':'saved','skill_stage_ref':kw['phase_id']})
    monkeypatch.setattr(module,'load_planned_door_skill_stage',lambda ref:SimpleNamespace(name=ref))
    calls=[]
    class Runtime:
        def run_motion_stage(self,stage,*,execute):
            calls.append(stage.name);return {'success':True,'status':'executed'}
    report=module.run_observed_door_skill(skill_id='push_open',observe_collision_scene=lambda:scenes.pop(0),
        make_runtime=lambda _:Runtime(),planner_pool=object(),output_dir=tmp_path,config_path='unused',execute=True,
        max_microwave_translation_m=.02,max_microwave_rotation_rad=.1,max_start_error_rad=.02,
        max_gripper_width_error_m=.005,max_door_angle_error_rad=math.radians(5.))
    assert len(calls)==expected_calls and report['success'] is expected_success,report
    assert report['stages'][-1]['open_angle_feedback']['action']==decision
    if decision=='stop_over_target':assert '超过' in report['first_failure']['message']
    if decision=='stop_unknown':assert report['status']=='unknown'


def test_predicted_angle_does_not_allow_continued_push():
    before=state(1,26.,0.)['provenance'];after=state(2,50.,.1)['provenance']
    after['perception_refresh']={'estimated_object_ids':['Microwave/Microwave_0'],'refreshed_object_ids':[]}
    result=module.push_open_feedback(before,after,target_rad=math.radians(80),tolerance_rad=math.radians(5))
    assert result['action']=='stop_unknown'


@pytest.mark.parametrize('angle,success',[(78.,True),(90.,False)])
def test_already_open_never_issues_push_commands(tmp_path,monkeypatch,angle,success):
    phase=DoorPhase('push_open/push_01','push_open','push_01',np.eye(4),math.radians(80.),.02,'linear_tcp','door_contact')
    monkeypatch.setattr(module,'build_observed_door_skill_targets',lambda *a,**kw:{'phases':(phase,)})
    def forbidden(*a,**kw):pytest.fail('already open must not create hardware runtime')
    result=module.run_observed_door_skill(skill_id='push_open',observe_collision_scene=lambda:state(1,angle,0.),
        make_runtime=forbidden,planner_pool=object(),output_dir=tmp_path,config_path='unused',execute=True,
        max_microwave_translation_m=.02,max_microwave_rotation_rad=.1,max_start_error_rad=.02,
        max_gripper_width_error_m=.005,max_door_angle_error_rad=math.radians(5.))
    assert result['hardware_commands']==0 and result['success'] is success
    if not success:assert '超过' in result['first_failure']['message']
