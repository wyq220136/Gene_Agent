"""按AffordToolAct实际启用位置复核路径形状；关掉形状复核不放行坏终点。"""
from types import SimpleNamespace
import numpy as np
import pytest

from gene_agent.motion.path_metrics import measure_linear_tcp_path, resolve_linear_path_limits
from gene_agent.realworld.microwave.door_planning import _linear_path_limits_for_phase


@pytest.mark.parametrize('skill,name,enabled',[
    ('handle_pull','pregrasp',False),('handle_pull','grasp',False),
    ('handle_pull','pull_25',False),('handle_pull','retreat',False),
    ('push_open','pre_contact',False),('push_open','contact',True),
    ('push_open','push_01',True),('push_open','retreat',True),
    ('push_open','retract_up',True),('push_open','return_default_tcp',False),
    ('push_close','pre_contact',False),('push_close','contact',True),
    ('push_close','push_03',True),('push_close','retreat',True),
])
def test_stage_scope_matches_afford_real_execution(skill,name,enabled):
    limits=_linear_path_limits_for_phase(SimpleNamespace(skill_id=skill,name=name))
    assert (limits is not None) is enabled
    if enabled:
        assert limits=={'lateral_m':.01,'backward_step_m':None,
                        'cumulative_backward_m':None,'overshoot_m':.01}


def _limits(policy):
    return resolve_linear_path_limits(policy) or {key:None for key in (
        'lateral_m','backward_step_m','cumulative_backward_m','overshoot_m')}


def test_logged_773mm_shape_is_not_rejected_in_disabled_realworld_stage():
    # 用日志中的偏离标量构造路径样例，不冒充原真机轨迹回放。
    points=[[0,0,0],[.025,.0077279194,0],[.05,0,0]]
    metrics=measure_linear_tcp_path(points,points[0],points[-1])
    assert not metrics.satisfies(**_limits('default'),endpoint_m=.005)
    assert metrics.satisfies(**_limits(None),endpoint_m=.005)
    push=_linear_path_limits_for_phase(SimpleNamespace(skill_id='push_open',name='push_01'))
    assert metrics.satisfies(**push,endpoint_m=.005)
    points[1][1]=.012
    metrics=measure_linear_tcp_path(points,points[0],points[-1])
    assert not metrics.satisfies(**push,endpoint_m=.005)


def test_disabled_shape_validation_still_rejects_bad_endpoint():
    metrics=measure_linear_tcp_path([[0,0,0],[.03,.008,0],[.06,0,0]],
                                    [0,0,0],[.05,0,0])
    assert not metrics.satisfies(**_limits(None),endpoint_m=.005)


def test_afford_push_does_not_reject_backtracking_but_keeps_tube_limit():
    metrics=measure_linear_tcp_path([[0,0,0],[.03,0,0],[.02,0,0],[.05,0,0]],
                                    [0,0,0],[.05,0,0])
    assert not metrics.satisfies(**_limits('default'),endpoint_m=.005)
    push=_linear_path_limits_for_phase(SimpleNamespace(skill_id='push_close',name='push_01'))
    assert metrics.satisfies(**push,endpoint_m=.005)


def test_pool_identity_separates_default_disabled_and_push_policy():
    from gene_agent.motion.curobo.session import _planner_key
    scene={'scene_model':{},'records':[],'scope':'policy control'}
    push=_linear_path_limits_for_phase(SimpleNamespace(skill_id='push_close',name='push_01'))
    keys={_planner_key(settings,scene,{}) for settings in (
        {},{'linear_path_limits':None},{'linear_path_limits':push})}
    assert len(keys)==3


def test_adapter_records_effective_disabled_limits_instead_of_hardcoded_5mm():
    from gene_agent.motion.curobo.adapter import CuroboPlannerAdapter
    from gene_agent.motion.model import JointState,PlanningSceneRef,MotionRequest,PoseTarget,MotionOperation
    planner=SimpleNamespace(scene_scope='control',scene_snapshot_sha256='s')
    adapter=CuroboPlannerAdapter(planner,group='right',scene_revision=0)
    request=MotionRequest('r',MotionOperation.LINEAR_TCP,'right',JointState(('j',),(0.,)),
        PoseTarget('world_tcp',np.eye(4)),PlanningSceneRef(0,'s','control'))
    limits={**_limits(None),'endpoint_m':.005,'goal_orientation_rad':.05}
    result=adapter._convert(request,{'success':False,'status':'linear_path_rejected',
        'failure_category':'constraint_violation','duration_s':.1,
        'linear_path_metrics':{'max_lateral_deviation_m':.0077279},
        'linear_path_limits':limits,'linear_path_validation_enabled':False})
    assert result.metrics['linear_path_limits']==limits
    assert result.metrics['linear_path_validation_enabled'] is False


@pytest.mark.parametrize('policy,accepted',[('default',False),(None,True),
    ({'lateral_m':.01,'backward_step_m':None,'cumulative_backward_m':None,'overshoot_m':.01},True)])
@pytest.mark.parametrize('bad_endpoint',[False,True])
def test_composite_approach_obeys_same_stage_policy(policy,accepted,bad_endpoint):
    from gene_agent.motion.model import (JointState,JointTrajectory,MotionRequest,MotionResult,
        PoseTarget,PlanningSceneRef,MotionOperation)
    from gene_agent.skills.library.pick.approach import plan_aligned_approach
    target=np.eye(4);target[0,3]=.05
    request=MotionRequest('r',MotionOperation.LINEAR_TCP,'right',JointState(('j',),(0.,)),
        PoseTarget('world_tcp',target),PlanningSceneRef(0,'s','control'))
    class Planner:
        def __init__(self):self.planner=SimpleNamespace(linear_path_limits=resolve_linear_path_limits(policy))
        def fk(self,state):
            pose=np.eye(4);pose[0,3]=state.positions_rad[0]
            if abs(pose[0,3]-.025)<1e-6:pose[1,3]=.0077279
            return pose
        def plan(self,child):
            end=.06 if bad_endpoint else .05
            return MotionResult(child.request_id,child.operation,True,'test',child.planner_mode,.1,
                goal_state=JointState(('j',),(end,)),
                trajectory=JointTrajectory(('j',),(0.,.1,.2),((0.,),(.025,),(end,))))
    planner=Planner()
    result,details,_=plan_aligned_approach(planner,planner,request,request.scene)
    assert result.success is (accepted and not bad_endpoint)
    assert result.metrics['linear_path_validation_enabled'] is (policy is not None)


@pytest.mark.parametrize('policy,accepted',[('default',False),(None,True),
    ({'lateral_m':.01,'backward_step_m':None,'cumulative_backward_m':None,'overshoot_m':.01},True)])
def test_preferred_trajectory_does_not_reintroduce_disabled_5mm_rule(policy,accepted):
    from gene_agent.motion.curobo.runtime_bridge import CuroboRuntimeBridge
    trajectory={'joint_names':['j'],'positions_rad':[[0.],[.025],[.05]],'times_s':[0.,.1,.2]}
    bridge=SimpleNamespace(preferred_trajectory_by_stage={'approach':trajectory},
        endpoint_tolerance_rad=.03,linear_tcp_stages={'approach'})
    target=np.eye(4);target[0,3]=.05
    class Planner:
        linear_path_limits=resolve_linear_path_limits(policy)
        def fk_batch(self,names,positions):
            poses=np.repeat(np.eye(4)[None],3,axis=0);poses[:,0,3]=positions[:,0]
            poses[1,1,3]=.0077279;return poses
        def fk(self,names,positions):return np.eye(4)
        def validate_joint_trajectory(self,*args):return {'valid':True}
    result=CuroboRuntimeBridge._preferred_plan(bridge,'approach',Planner(),
        {'joint_names':['j'],'joint_positions_rad':[0.],'T_world_tcp':np.eye(4)},target)
    assert result['success'] is accepted
    assert result['preferred_trajectory_validation']['linear_path_validation_enabled'] is (policy is not None)
