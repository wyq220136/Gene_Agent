"""Complete door macro approval; no GUI or hardware in contract tests."""
from types import SimpleNamespace
import numpy as np
import pytest
from gene_agent.realworld.microwave import door,door_macro
from gene_agent.skills.library.door.sequence import DoorPhase

def scene():
    return {'snapshot':{'snapshot_sha256':'same','active_group':'right','world_frame':'world'},
        'robot_metadata':{'joint_groups':{'right':['j1','j2']}},
        'provenance':{'physics_stepped':False,'pose_frame_verified':True,'collision_snapshot_sha256':'same',
            'scene_config_sha256':'asset','aligned_object_poses_world':{'Microwave/Microwave_0':np.eye(4).tolist()},
            'joint_positions_by_group_rad':{'right':[0.,0.]},'gripper_widths_m':{'right':.02},
            'door_angle_rad':.5,'source_frame_number':1,'source_timestamp_ms':1.}}

@pytest.mark.parametrize('approve',[True,False])
def test_approve_once_per_complete_macro_and_never_replan_after_approval(tmp_path,monkeypatch,approve):
    events=[];s=scene();pose=np.eye(4)
    phases=tuple(DoorPhase('handle_pull/'+n,'handle_pull',n,pose,.5,.02,
        'gripper' if n in {'open','release'} else 'plan','door_contact')
        for n in ['open','pull_08','pull_17','release','retreat'])
    targets={'skill_id':'handle_pull','phases':phases,'collision_snapshot_sha256':'same',
        'target_anchor':{'microwave_pose_world':pose.tolist(),'scene_config_sha256':'asset',
            'active_group':'right','world_frame':'world'}}
    def observe():return s
    def approval(actual,label,samples):
        events.append('approve:'+label.rsplit('/',1)[-1]);assert len(samples)==12;return approve
    observe.approve_macro=approval
    def macro(actual,current,index,**kw):
        label=door_macro.macro_name(current['phases'][index]);events.append('plan:'+label)
        plans={p.phase_id:{'success':True,'stage_collision_snapshot_sha256':'same','skill_stage_ref':p.phase_id}
            for p in phases if door_macro.macro_name(p)==label and p.motion_kind!='gripper'}
        return {'success':True,'macro':label,'targets':targets,'plans':plans,'selection':{},
            'clearance':None,'samples':[{'qpos':[0.,0.]}]*12}
    monkeypatch.setattr(door_macro,'plan_door_macro',macro)
    monkeypatch.setattr(door,'build_observed_door_skill_targets',lambda *a,**kw:targets)
    def forbidden(*a,**kw):pytest.fail('approved motion must use saved macro plan')
    monkeypatch.setattr(door,'select_observed_door_phase_candidate',forbidden)
    monkeypatch.setattr(door,'plan_observed_door_stage',forbidden)
    monkeypatch.setattr(door,'load_planned_door_skill_stage',lambda p:SimpleNamespace(name=p))
    class Runtime:
        def run_gripper_stage(self,phase,**kw):
            events.append('execute:'+phase.split('/')[-1])
            return {'success':True,'status':'executed','source_format':'realworld_gripper_stage','measured_end_width_m':.02}
        def run_motion_stage(self,stage,*,execute):
            events.append('execute:'+stage.name.split('/')[-1])
            return {'success':True,'status':'executed','source_format':'realworld_motion_stage',
                'measured_end':{'joint_names':['j1','j2'],'positions_rad':[0.,0.]}}
    result=door.run_observed_door_skill(skill_id='handle_pull',observe_collision_scene=observe,
        make_runtime=lambda _:Runtime(),planner_pool=object(),output_dir=tmp_path,config_path='unused',
        execute=True,max_microwave_translation_m=.03,max_microwave_rotation_rad=.3,
        max_start_error_rad=.02,max_gripper_width_error_m=.005,max_door_angle_error_rad=.1)
    if not approve:
        assert events==['plan:pull','approve:pull'] and result['status']=='cancelled'
    else:
        assert events==['plan:pull','approve:pull','execute:open','execute:pull_08','execute:pull_17','execute:release',
            'plan:retreat','approve:retreat','execute:retreat']
        assert result['success'],result.get('first_failure')

def test_door_approval_granularity_is_not_a_waypoint():
    def p(skill,name):return SimpleNamespace(skill_id=skill,name=name)
    assert {door_macro.macro_name(p('handle_pull',n)) for n in ['open','pregrasp','grasp','close','pull_08','pull_17','pull_25','release']}=={'pull'}
    assert door_macro.macro_name(p('handle_pull','retreat'))=='retreat'
    assert {door_macro.macro_name(p('push_open',n)) for n in ['prepare_width','pre_contact','contact','push_01','push_04']}=={'push'}
