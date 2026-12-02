"""真机交接删减只影响指定策略，不把未规划结果作为可执行轨迹。"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gene_agent.realworld.checks import execution_handoff_error
from gene_agent.motion.curobo.runtime_bridge import CuroboRuntimeBridge
from gene_agent.realworld.microwave import door_planning
from gene_agent.skills.library.door.sequence import DoorPhase
from gene_agent.tasks.policies.microwave_task.planning.door_scene import door_stage_collision_options


def test_common_handoff_does_not_require_new_frame_or_repeat_sdk_endpoint():
    assert execution_handoff_error({}, {}, {}, max_joint_error_rad=.02,
                                   max_width_error_m=.005) is None


@pytest.mark.parametrize('linear',[False,True])
def test_preferred_path_delegates_to_curobo_instead_of_extra_collision_check(linear):
    calls=[]
    def solve(names,start,target,*,target_frame):
        calls.append((names,start,target_frame));return {'success':True}
    def extra(*a,**k):pytest.fail('不应查询另一套碰撞检查')
    planner=SimpleNamespace(independent_collision_checks=False,plan=solve,
        plan_linear_tcp=solve,validate_joint_trajectory=extra,fk_batch=extra)
    proxy=SimpleNamespace(linear_tcp_stages={'retreat'} if linear else set())
    result=CuroboRuntimeBridge._preferred_plan(proxy,'retreat',planner,
        {'joint_names':['j1'],'joint_positions_rad':[.1]},np.eye(4))
    assert result['success'] and calls==[(('j1',),(.1,),'world_tcp')]
    assert result['preferred_trajectory_validation']['collision_postcheck_performed'] is False


@pytest.mark.parametrize('skill,expected_moving',[
    ('push_open',('microwave_door',)),('push_close',())])
def test_only_open_precontact_allows_remaining_door_contact(tmp_path,monkeypatch,skill,expected_moving):
    path=tmp_path/'config.json';data=json.dumps({'schema_version':1}).encode();path.write_bytes(data)
    phase=DoorPhase(f'{skill}/00_pre_contact',skill,'pre_contact',np.eye(4),.5,.08,'plan','avoid_door')
    targets={'collision_snapshot_sha256':'source','skill_id':skill,'phases':(phase,),
        'config_path':str(path),'config_sha256':hashlib.sha256(data).hexdigest()}
    scene={'snapshot':{'snapshot_sha256':'source','active_group':'right'}}
    class ExportReached(Exception):pass
    def export(actual,chosen,*,output_dir):
        assert actual is scene
        options=door_stage_collision_options(chosen)
        assert options['moving_body_names']==expected_moving
        assert options['disabled_body_names']==()
        raise ExportReached
    monkeypatch.setattr(door_planning,'export_observed_door_stage_scene',export)
    with pytest.raises(ExportReached):
        door_planning.plan_observed_door_stage(scene,targets,phase_id=phase.phase_id,
            planner_pool=None,output_dir=tmp_path/'stage')


@pytest.mark.parametrize('independent',[False,True])
def test_release_prediction_does_not_query_contacts_in_realworld_policy(monkeypatch,independent):
    import mujoco
    from gene_agent.tasks.policies.microwave_task.operations import transfer_scene as transfer
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><joint name="arm"/><geom size=".02" mass="1"/>
        <body><joint name="finger_a" type="slide"/><geom size=".01" mass=".1"/></body>
        <body><joint name="finger_b" type="slide"/><geom size=".01" mass=".1"/></body>
      </body><body name="bowl"><freejoint name="bowl_free"/><geom size=".03" mass=".1"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    robot={'grippers':{'right':{'mode':'parallel_slide_proxy','width_range_m':[0.,.08],
        'joint_names':['finger_a','finger_b']}}}
    frozen=transfer.FrozenGeometry(model,data,robot);queries=[]
    def contact(*args,**kwargs):
        queries.append(True)
        assert independent, '真机不应查询MuJoCo接触'
        return {'success':False}
    monkeypatch.setattr(transfer,'insertion_contact_check',contact)
    released,result=transfer.predict_released_insert_state(frozen,
        {'joint_names':['arm'],'positions_rad':[[0.],[.1]]},np.eye(4),.0792,
        independent_collision_checks=independent)
    if independent:
        assert released is None and not result['success'] and queries
    else:
        assert released is not None and result['success'] and not queries
        assert result['collision_checked'] is False
        assert result['source']=='predicted_insert_endpoint_without_contact_check'


@pytest.mark.parametrize('success',[True,False])
def test_realworld_strategy_consumes_solver_result_without_geometry_veto(tmp_path,monkeypatch,success):
    from gene_agent.realworld.microwave import strategy_planning as strategy
    from gene_agent.motion.model import (JointState,PlanningSceneRef,MotionResult,
        MotionFailure,MotionFailureKind,JointTrajectory)
    start=JointState(('j1',),(0.,));scene={'snapshot':{'snapshot_sha256':'scene'},
        'provenance':{'source_frame_number':10}}
    def solve(*args,**kwargs):return {'success':success}
    def convert(request,raw):
        return MotionResult(request.request_id,request.operation,raw['success'],'curobo',
            request.planner_mode,.1,goal_state=start if success else None,
            trajectory=JointTrajectory(start.joint_names,(0.,1.),((0.,),(.1,))) if success else None,
            failure=None if success else MotionFailure(MotionFailureKind.PATH_NOT_FOUND,'no path'))
    adapter=SimpleNamespace(planner=SimpleNamespace(plan=solve),_convert=convert,
        _record=lambda requests,results:results)
    monkeypatch.setattr(strategy,'prepare_plan_only_context',lambda *a,**k:{
        'start':start,'scene':PlanningSceneRef(0,'scene','full world'),
        'planner':adapter,'planner_cache_hit':True})
    def extra(*a,**k):pytest.fail('真机不应在cuRobo之后做独立几何碰撞拒绝')
    result=strategy.plan_stage(scene,'insert',np.eye(4),planner_pool=None,
        output=tmp_path,geometry_check=extra)
    assert result['success'] is success
    assert result['stage'].result.success is success


@pytest.mark.parametrize('native_success',[True,False])
def test_approximate_realworld_target_is_checked_only_by_native_replan(native_success):
    from gene_agent.motion.curobo.approximate import ApproximateIKBudget, plan_with_approximate_ik
    calls=[]
    def plan(names,start,target,**options):
        calls.append(target.copy())
        if len(calls)==1:
            return {'success':False,'failure_category':'goal_ik_no_solution',
                'ik_diagnostic':{'seeds':[{'constraint_feasible':False,
                    'joint_positions_rad':[.988],'position_error_m':.012,
                    'rotation_error_rad':0.}]}}
        return {'success':native_success,'positions_rad':[[.2],[.988]]}
    def fk(names,q):
        pose=np.eye(4);pose[0,3]=q[0];return pose
    def extra(*a,**k):pytest.fail('unexpected independent collision query')
    planner=SimpleNamespace(independent_collision_checks=False,plan=plan,fk=fk,
        _collision_diagnostic=extra)
    requested=np.eye(4);requested[0,3]=1.
    result=plan_with_approximate_ik(planner,('j1',),(.2,),requested,
        budget=ApproximateIKBudget(.02,.1))
    assert len(calls)==2 and result['success'] is native_success
    if native_success:
        assert result['approximate_ik']['independent_constraint_check'] is False
        assert result['approximate_ik']['constraint_check']['checked'] is False


def test_failure_evidence_does_not_run_independent_collision_queries(monkeypatch):
    from gene_agent.motion.curobo import diagnostics
    def extra(*a,**k):pytest.fail('failure evidence must not query collisions')
    planner=SimpleNamespace(independent_collision_checks=False,
        _configuration_validity=extra)
    budget=diagnostics.DiagnosticBudget(diagnostics.DiagnosticOptions())
    result=diagnostics.check_failed_trajectories(planner,
        [{'positions_rad':[[0.],[.1]]}],budget)
    assert result['sampled_waypoints']==0 and result['checked'] is False
    monkeypatch.setattr(diagnostics,'sphere_collisions',extra)
    monkeypatch.setattr(diagnostics,'candidate_diagnostics',lambda *a,**k:{'nearest_checked':None})
    request=SimpleNamespace(target=SimpleNamespace(matrix=np.eye(4),frame='world_tcp'),
        start=SimpleNamespace(joint_names=('j1',),positions_rad=(0.,)),
        operation=SimpleNamespace(value='plan'))
    report=diagnostics.collect_failure_diagnostics(planner,request,
        {'success':False,'positions_rad':[[0.],[.1]]},{},
        diagnostics.DiagnosticOptions(),context={})
    assert report['collisions'] is None and report['raw_failure']['success'] is False
