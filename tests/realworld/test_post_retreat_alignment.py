"""retreat起的动作/交接适配；全部使用替身，不连接设备或推进动力学。"""
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest

from gene_agent.motion.model import JointState
from gene_agent.realworld.runtime import RealWorldRuntime
from gene_agent.realworld.scene_drift import SceneDriftLimits, bind_live_scene_guard
from gene_agent.realworld.microwave.operation_perception import (
    begin_observation_operation, use_operation_observations)
from gene_agent.realworld.microwave import door, door_reposition, task_transitions
from gene_agent.realworld.microwave.door_planning import _prepare_push_open_phases
from gene_agent.skills.library.door.sequence import DoorPhase


def test_command_recheck_is_not_restored_before_or_after_retreat_switch():
    reads = []
    def observe():
        reads.append('capture')
        return {'snapshot': {'active_group': 'right'}, 'provenance': {}}
    def factory(snapshot):
        return RealWorldRuntime(SimpleNamespace(group='right'),
            scene_snapshot_sha256=snapshot, max_start_error_rad=.02,
            tcp_height_fn=lambda q: .2, min_tcp_z_m=0.)
    observer, runtime = bind_live_scene_guard(observe, factory,
        limits=SceneDriftLimits(.02, .2, .02, .005, .1))
    observer()
    assert runtime('planned').pre_execute_scene_check is None
    use_operation_observations(observer)
    assert runtime('planned').pre_execute_scene_check is None
    assert reads == ['capture']


@pytest.mark.parametrize('operation', ['pick_bowl', 'insert', 'extract', 'table', 'knob', 'transition'])
def test_downstream_operation_uses_operation_scoped_state(operation):
    events = []
    def observer():
        raise AssertionError('切换操作不应擅自采集一帧')
    observer.use_operation_state = lambda: events.append('reuse')
    observer.begin_operation = lambda value: events.append(value)
    begin_observation_operation(observer, operation)
    assert events == ['reuse', operation]


@pytest.mark.parametrize('reopen, expected', [(False, None), (True, .01)])
def test_second_open_only_overrides_action_parameter(tmp_path, monkeypatch, reopen, expected):
    config = tmp_path/'door.json'
    config.write_text(json.dumps({'reopen_handle_close_width_m': .01}))
    calls = []
    def skill(**kwargs):
        calls.append(kwargs)
        assert 'check_pull_before_release' not in kwargs
        return {'success': True, 'status': 'executed', 'postcondition': {
            'status': 'pass', 'source': 'observed_door_angle'}}
    monkeypatch.setattr(door, 'run_observed_door_skill', skill)
    result = door.run_observed_door_subtask(part='open', reopen=reopen,
        observe_collision_scene=lambda: {}, make_runtime=None, planner_pool=None,
        output_dir=tmp_path/'run', config_path=config, execute=True,
        max_microwave_translation_m=.025, max_microwave_rotation_rad=.2,
        max_start_error_rad=.02, max_gripper_width_error_m=.005,
        max_door_angle_error_rad=.1)
    assert result['success']
    assert calls[0]['handle_close_width_m'] == expected
    assert calls[1]['handle_close_width_m'] is None


@pytest.mark.parametrize('fail_first', [False, True])
def test_before_knob_preserves_action_order_and_uses_actual_start(tmp_path, monkeypatch, fail_first):
    initial = {'frame': 7, 'q': (0., 0.)}
    actual = {'frame': 7, 'q': (.15, .2)}  # 同一视觉帧，更新后的SDK关节。
    scenes = iter([initial, actual, actual])
    names = ('j1', 'j2')
    joint_goal = JointState(names, (.3, .4))
    targets = (('retreat', np.eye(4), None, .45),
               ('home', np.eye(4), joint_goal, .35))
    monkeypatch.setattr(task_transitions, 'before_knob_targets', lambda scene: (targets, {}))
    events = []
    def plan(scene, name, target, **kwargs):
        assert scene is (initial if name == 'retreat' else actual)
        assert kwargs['joint_target'] is (None if name == 'retreat' else joint_goal)
        events.append('plan_'+name)
        stage = SimpleNamespace(name=name, to_dict=lambda: {'name': name})
        return {'success': not (fail_first and name == 'retreat'),
                'stage': stage, 'stage_collision_snapshot_sha256': 'planned'}
    monkeypatch.setattr(task_transitions, 'plan_stage', plan)
    class Runtime:
        def run_motion_stage(self, stage, *, execute):
            assert execute
            events.append('execute_'+stage.name)
            return {'success': True, 'status': 'executed'}
    result = task_transitions.run_before_knob(observe_collision_scene=lambda: next(scenes),
        make_runtime=lambda _: Runtime(), planner_pool=None, output_dir=tmp_path, execute=True)
    assert result['success'] is not fail_first
    assert events == (['plan_retreat'] if fail_first else
        ['plan_retreat', 'execute_retreat', 'plan_home', 'execute_home'])


def test_profile_reposition_keeps_order_and_compact_width(monkeypatch):
    profile = {'push_waypoints': [{'angle_deg': angle} for angle in [20, 30, 40, 50]],
               'reposition_after_40': {'retreat_world_z_m': .02}}
    pre, contact = np.eye(4), np.eye(4)
    pre[0, 3], contact[0, 3] = .4, .5
    adapter = SimpleNamespace(_load_push_open_profile=lambda: profile,
        push_open_recontact_poses=lambda angle: (pre, contact))
    monkeypatch.setattr(door_reposition, '_geometry_session', lambda case, value: adapter)
    names = ['pre_contact', 'contact', 'push_00', 'push_01', 'push_02', 'push_03']
    phases = tuple(DoorPhase(f'push_open/{i:02d}_{name}', 'push_open', name,
        np.eye(4), .7, .02, 'plan', 'door_contact') for i, name in enumerate(names))
    result = door_reposition.insert_profile_reposition(None, phases, profile)
    result = _prepare_push_open_phases(result)
    assert [phase.name for phase in result] == [
        'prepare_width', *names[:5], 'retract_up', 'new_precontact', 'new_contact', names[-1]]
    assert len(set(phase.phase_id for phase in result)) == len(result)
    assert all(phase.gripper_width_m == .02 for phase in result)
    np.testing.assert_array_equal(next(p.tcp_pose_world for p in result if p.name == 'new_precontact'), pre)


def test_profile_recontact_consumes_current_door_angle(monkeypatch):
    used = []
    expected = np.eye(4); expected[1, 3] = .31
    def contact(angle):
        used.append(angle)
        return expected, np.eye(4)
    monkeypatch.setattr(door_reposition, 'frozen_geometry', lambda scene:
        SimpleNamespace(model=None, data=None))
    monkeypatch.setattr(door_reposition, '_geometry_session', lambda *args:
        SimpleNamespace(push_open_recontact_poses=contact))
    phase = DoorPhase('push_open/new_precontact', 'push_open', 'new_precontact',
        np.eye(4), np.deg2rad(40.), .02, 'plan', 'avoid_door')
    targets = {'push_open_profile': {'reposition_after_40': {}}, 'phases': (phase,)}
    original = deepcopy(targets['phases'][0].tcp_pose_world)
    actual = np.deg2rad(32.)
    result = door_reposition.refresh_profile_reposition(
        {'provenance': {'door_angle_rad': actual}}, targets, 0)
    assert used == [actual]
    assert result['phases'][0].door_angle_rad == actual
    np.testing.assert_array_equal(result['phases'][0].tcp_pose_world, expected)
    np.testing.assert_array_equal(targets['phases'][0].tcp_pose_world, original)


def test_last_joint_goal_keeps_other_joints_and_uses_typed_planning(tmp_path, monkeypatch):
    import mujoco
    from gene_agent.realworld.microwave import knob_planning, strategy_planning
    xml = tmp_path/'robot.xml'
    xml.write_text('''<mujoco><worldbody><body><joint name="j1" type="hinge"/>
        <geom type="sphere" size=".01"/><body pos=".1 0 0">
        <joint name="j2" type="hinge"/><geom type="sphere" size=".01"/>
        <site name="tcp" pos=".1 0 0"/></body></body></worldbody></mujoco>''')
    scene = {'scene_xml_path': str(xml),
        'snapshot': {'active_group': 'right', 'qpos_snapshot': [.1, .2],
                     'snapshot_sha256': 'actual', 'records': [],
                     'gripper_snapshot': {'snapshot_id': 'closed'}},
        'robot_metadata': {'joint_groups': {'right': ['j1', 'j2']}, 'tcp_sites': {'right': 'tcp'}},
        'provenance': {'joint_positions_by_group_rad': {'right': [.1, .2]}}}
    original = deepcopy(scene)
    def contact_scene(model,data,metadata,group,output_dir,**kwargs):
        assert group=='right' and kwargs['disabled_body_names']==('knob_0',)
        # 本测试只验证末关节目标与发给正式规划器的场景接线；微型机器人
        # 不包含真实微波炉资产，实际场景导出另由scene_shadow覆盖。
        np.testing.assert_allclose(data.qpos,[.1,.2])
        return {**scene['snapshot'],'snapshot_sha256':'contact'}
    monkeypatch.setattr(knob_planning,'export_collision_scene',contact_scene)
    def plan(actual, name, target, **kwargs):
        assert name == 'rotate'
        assert actual['provenance']['derived_from_collision_snapshot_sha256'] == 'actual'
        assert actual['provenance']['joint_positions_by_group_rad'] == scene['provenance']['joint_positions_by_group_rad']
        assert isinstance(kwargs['joint_target'], JointState)
        np.testing.assert_allclose(kwargs['joint_target'].positions_rad, [.1, .5])
        assert np.asarray(target).shape == (4, 4)
        return {'success': True}
    monkeypatch.setattr(strategy_planning, 'plan_stage', plan)
    result = knob_planning.plan_observed_knob_joint_rotation(scene,
        SimpleNamespace(name='rotate', joint_delta_rad=.3),
        planner_pool=None, output_dir=tmp_path)
    assert result['success']
    assert scene == original
