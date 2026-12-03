"""真机拉门后的两条操作分支；不恢复仿真接触/帧/角度门限。"""
from copy import deepcopy
import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from gene_agent.realworld.microwave import door, door_handoff as handoff
from gene_agent.skills.library.door.sequence import DoorPhase


def scene(name, q=(0., 0.), width=.0792):
    return {"snapshot":{"snapshot_sha256":name,"active_group":"right","world_frame":"world"},
        "provenance":{"physics_stepped":False,"pose_frame_verified":True,
            "collision_snapshot_sha256":name,"scene_config_sha256":"asset",
            "aligned_object_poses_world":{"Microwave/Microwave_0":np.eye(4).tolist()},
            "joint_positions_by_group_rad":{"right":list(q)},"gripper_widths_m":{"right":width},
            "door_angle_rad":.56,"source_frame_number":10,"source_timestamp_ms":10.},
        "robot_metadata":{"joint_groups":{"right":["j1","j2"]}}}


def targets():
    goal=np.eye(4);goal[:3,3]=[.25,.3,.2]
    return {"skill_id":"push_open","collision_snapshot_sha256":"start",
        "target_anchor":{"microwave_pose_world":np.eye(4).tolist(),"scene_config_sha256":"asset",
            "active_group":"right","world_frame":"world"},
        "phases":(DoorPhase("push_open/prepare_width","push_open","prepare_width",goal,.56,.02,"gripper","avoid_door"),
                  DoorPhase("push_open/00_pre_contact","push_open","pre_contact",goal,.56,.02,"plan","avoid_door"))}


@pytest.mark.parametrize('probe_success',[True,False,'exception'])
def test_native_path_probe_only_selects_branch_and_does_not_change_real_scene(tmp_path,monkeypatch,probe_success):
    original=scene('start');before=deepcopy(original);goal_targets=targets();calls=[]
    compact=scene('compact',width=.02)
    def predict(actual,width,output):
        assert actual is original and width==.02;calls.append('frozen_geometry');return compact
    def plan(actual,current,**kw):
        assert actual is compact and current['collision_snapshot_sha256']=='compact'
        assert 'precontact_contact_policy' not in current
        assert current['planning_role']=='branch_probe'
        assert kw['phase_id']=='push_open/00_pre_contact'
        calls.append('native_path_plan')
        if probe_success=='exception':raise RuntimeError('native probe failed')
        return {'success':probe_success,'failure_category':None if probe_success else 'path_not_found'}
    monkeypatch.setattr(handoff,'compact_gripper_scene',predict)
    monkeypatch.setattr(handoff,'plan_observed_door_stage',plan)
    result=handoff.choose_push_open_handoff(original,goal_targets,planner_pool=object(),output_dir=tmp_path)
    assert result['selected']==('direct_prepare_main_path' if probe_success is True else 'safe_return_default_then_prepare')
    assert original==before and 'precontact_contact_policy' not in goal_targets
    assert calls==['frozen_geometry','native_path_plan']
    assert (tmp_path/'handoff_strategy.json').is_file()
    if probe_success=='exception':assert 'RuntimeError' in result['probe']['message']


def test_compact_prediction_changes_only_private_gripper_qpos_without_physics(tmp_path,monkeypatch):
    xml=tmp_path/'scene.xml'
    xml.write_text('<mujoco><worldbody><body><joint name="arm"/><geom size=".01" mass="1"/></body><body><joint name="gp" type="slide"/><geom size=".01" mass="1"/></body><body><joint name="gn" type="slide"/><geom size=".01" mass="1"/></body></worldbody></mujoco>')
    model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model)
    data.qpos[:]=[.3,.0396,.0396]
    original={'scene_xml_path':str(xml),'snapshot':{'active_group':'right','qpos_snapshot':data.qpos.tolist()},
        'robot_metadata':{'grippers':{'right':{'mode':'parallel_slide_proxy','joint_names':['gp','gn'],
            'width_range_m':[0.,.08]}}}}
    before=deepcopy(original)
    monkeypatch.setattr(handoff.mujoco,'mj_step',lambda *a,**kw:pytest.fail('must not advance physics'))
    def export(actual,frozen,output):
        np.testing.assert_allclose(frozen.data.qpos,[.3,.01,.01])
        return {'provenance':{}}
    monkeypatch.setattr(handoff,'predicted_scene',export)
    result=handoff.compact_gripper_scene(original,.02,tmp_path/'compact')
    assert original==before and result['provenance']['prediction_kind']=='compact_gripper_fk_only'



@pytest.mark.parametrize('gripper_success,wrap_success',[(True,True),(True,False),(False,True)])
def test_prepare_then_selected_goal_wrap_then_actual_precontact(tmp_path,monkeypatch,gripper_success,wrap_success):
    from gene_agent.realworld.microwave import door_wrap
    events=[];start=scene('start');compact=scene('compact_actual',(.2,.3),.0196)
    inside=scene('inside_actual',(.3,.4),.0196);final=scene('done',(.4,.5),.0196)
    states=[start]+([compact] if gripper_success else [start])+([final] if gripper_success and wrap_success else [])
    def observe():events.append('sdk');return states.pop(0)
    observe.after_door_phase=lambda _:None
    monkeypatch.setattr(door,'build_observed_door_skill_targets',lambda *a,**kw:targets())
    def select(actual,current,**kw):
        if 'pre_contact' in kw['phase_id']:events.append('select_formal_goal')
        return current,None
    monkeypatch.setattr(door,'select_observed_door_phase_candidate',select)
    def wrap(actual,current,**kw):
        assert actual is compact and actual['provenance']['gripper_widths_m']['right']==.0196
        events.append('wrap_selected_goal')
        return inside,{'success':wrap_success,'selected':'free_edge_tilt_5'}
    monkeypatch.setattr(door_wrap,'execute_push_open_wrap',wrap)
    def plan(actual,current,**kw):
        assert actual is inside and current['collision_snapshot_sha256']=='inside_actual'
        events.append('plan_actual_inside');return {'success':True,'stage_collision_snapshot_sha256':'planned','skill_stage_ref':'planned'}
    monkeypatch.setattr(door,'plan_observed_door_stage',plan)
    monkeypatch.setattr(door,'load_planned_door_skill_stage',lambda _:SimpleNamespace(name='precontact'))
    class Runtime:
        def run_gripper_stage(self,phase_id,**kw):
            assert kw['target_width_m']==.02;events.append('prepare20')
            return {'success':gripper_success,'status':'executed' if gripper_success else 'failed',
                'source_format':'realworld_gripper_stage','measured_end_width_m':.0196,
                'failure':{'code':'gripper_execution_failed','message':'stopped'}}
        def run_motion_stage(self,stage,*,execute):
            assert execute;events.append('execute_precontact')
            return {'success':True,'status':'executed','source_format':'realworld_motion_stage',
                'measured_end':{'joint_names':['j1','j2'],'positions_rad':[.4,.5]}}
    result=door.run_observed_door_skill(skill_id='push_open',select_push_handoff=True,
        observe_collision_scene=observe,make_runtime=lambda _:Runtime(),planner_pool=object(),
        output_dir=tmp_path,config_path='unused',execute=True,max_microwave_translation_m=.025,
        max_microwave_rotation_rad=.3,max_start_error_rad=.02,max_gripper_width_error_m=.005,
        max_door_angle_error_rad=.05)
    actions=[x for x in events if x!='sdk']
    expected=['prepare20']+(['select_formal_goal','wrap_selected_goal'] if gripper_success else [])
    if gripper_success and wrap_success:expected+=['plan_actual_inside','execute_precontact']
    assert actions==expected and result['success'] is (gripper_success and wrap_success)
    assert not states
