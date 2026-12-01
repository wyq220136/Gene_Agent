"""真机松爪后先水平离门；保留仿真 Knowledge 原始目标和下一阶段严格碰撞。"""
from copy import deepcopy
import numpy as np
import pytest

from gene_agent.realworld.microwave.door_planning import _with_handle_release_clearance
from gene_agent.skills.library.door.sequence import DoorPhase
from gene_agent.tasks.policies.microwave_task.planning.door_scene import door_stage_collision_options


def _phase(index,name,position,rotation=None,skill='handle_pull'):
    pose=np.eye(4);pose[:3,3]=position
    if rotation is not None:pose[:3,:3]=rotation
    return DoorPhase(f'{skill}/{index:02d}_{name}',skill,name,pose,.436332,.0792,
                     'gripper' if name=='release' else 'linear_tcp','handle_contact')


@pytest.mark.parametrize('reference',[[.3,-.2,.8],[-.2,.3,.1],[.3,.2,.4]])
def test_release_then_horizontal_outward_then_original_lift(reference):
    # TCP -Z 向上：原本局部 -Z 退15mm不能产生水平净空。
    rotation=np.diag([1.,-1.,-1.])
    phases=(_phase(1,'pregrasp',reference),_phase(7,'release',[.1,.1,.2],rotation),
            _phase(8,'retreat',[.1,.1,.215],rotation))
    before=deepcopy(phases)
    out=_with_handle_release_clearance(phases)
    assert [p.phase_id for p in out][-3:]==[
        'handle_pull/07_release','handle_pull/08_retreat','handle_pull/09_retract_up']
    release,retreat,up=out[-3:]
    direction=np.asarray(reference[:2])-[.1,.1];direction/=np.linalg.norm(direction)
    np.testing.assert_allclose(retreat.tcp_pose_world[:2,3]-release.tcp_pose_world[:2,3],.05*direction)
    assert retreat.tcp_pose_world[2,3]==release.tcp_pose_world[2,3]
    np.testing.assert_allclose(up.tcp_pose_world[:3,3]-retreat.tcp_pose_world[:3,3],[0,0,.015])
    for phase in (retreat,up):
        np.testing.assert_allclose(phase.tcp_pose_world[:3,:3],release.tcp_pose_world[:3,:3])
        assert phase.motion_kind=='linear_tcp'
        assert phase.gripper_width_m==release.gripper_width_m
    for old,original in zip(phases,before):
        np.testing.assert_array_equal(old.tcp_pose_world,original.tcp_pose_world)
    assert door_stage_collision_options(out[-1])==door_stage_collision_options(phases[-1])


def test_push_open_still_uses_normal_door_collision():
    phase=_phase(0,'pre_contact',[0,0,0],skill='push_open')
    out=_with_handle_release_clearance([phase])
    assert out==(phase,)
    assert door_stage_collision_options(out[0])=={'disabled_body_names':(),'moving_body_names':()}


def test_vertical_degenerate_reference_keeps_afford_direction_fallback():
    phases=(_phase(1,'pregrasp',[0,0,.5]),_phase(7,'release',[0,0,.2]),
            _phase(8,'retreat',[0,0,.215]))
    out=_with_handle_release_clearance(phases)
    np.testing.assert_allclose(out[-2].tcp_pose_world[:3,3],[.05,0,.2])
