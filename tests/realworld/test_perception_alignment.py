"""闭门初态拟合、配置机器人初态与真机/预览共享物体输入。"""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from test_automatic_microwave_setup import prepared, prepared_no_knob
from gene_agent.realworld.microwave import door_plane
from gene_agent.realworld.microwave.perception_setup import (
    MICROWAVE, resolve_closed_reference, load_perception_setup, save_json)


@pytest.mark.parametrize('tilt_deg', [-6., 6.])
def test_loading_preserves_perceived_geometry_without_rewriting_inputs(prepared_no_knob, tilt_deg):
    path, setup = prepared_no_knob
    rotation = Rotation.from_euler('xyz', [tilt_deg, -1., 90.], degrees=True).as_matrix()
    root = np.asarray(setup['closed_reference_poses_sdk'][MICROWAVE]) @ np.asarray(setup['assets']['alignment'])
    root[:3, :3] = rotation
    setup['closed_reference_poses_sdk'][MICROWAVE] = (root @ np.linalg.inv(setup['assets']['alignment'])).tolist()
    table = np.eye(4); table[:3, :3] = rotation
    table[:3, 3] = [.1, .2, -.25]
    setup['table']['table_pose_world'] = table.tolist()
    setup['microwave_pose_disambiguation']['observed_up_sdk'] = rotation[:, 2].tolist()
    setup['microwave_frame_reconstruction'] = {'applied': True}
    save_json(path, setup)
    original_bytes = path.read_bytes()
    original = deepcopy(setup)
    _, loaded = load_perception_setup(path)
    assert path.read_bytes() == original_bytes
    assert setup == original
    for key in ('camera', 'assets', 'input_sha256'):
        assert loaded[key] == original[key]
    from gene_agent.realworld.microwave.perception_setup import BOWL
    assert loaded['closed_reference_poses_sdk'][BOWL] == original['closed_reference_poses_sdk'][BOWL]
    assert loaded['table'] == original['table']
    assert loaded['closed_reference_poses_sdk'] == original['closed_reference_poses_sdk']
    assert loaded['microwave_pose_disambiguation'] == original['microwave_pose_disambiguation']
    assert 'geometry_level_assumption' not in loaded
    from gene_agent.realworld.microwave.operation_perception import OperationPerception
    # 现场和冻结预览均保留同一完整感知姿态，不在初始化时压平倾角。
    for source in (loaded, original):
        runtime = OperationPerception(source)
        np.testing.assert_allclose(runtime.reader.root, root, atol=1e-12)
        assert runtime.reader.setup['table'] == loaded['table']
    assert resolve_closed_reference(loaded, path.parent / 'capture') == loaded


def test_initial_frame_uses_absolute_plane_while_tracking_keeps_increment_limit(
        prepared_no_knob, tmp_path, monkeypatch):
    _, setup = prepared_no_knob
    observer = door_plane.DoorPlaneObserver(setup['assets'])
    pose = np.asarray(setup['closed_reference_poses_sdk'][MICROWAVE])
    center = (pose @ observer.door.pose)[:3, 3]
    old_normal = (pose @ observer.door.pose)[:3, 2]
    normal = Rotation.from_euler('z', 21., degrees=True).apply(old_normal)
    across = np.cross(normal, [0., 0., 1.])
    points = np.asarray([center + x * across + [0., 0., z]
        for x in np.linspace(-.04, .04, 16) for z in np.linspace(-.06, .06, 16)])
    monkeypatch.setattr(door_plane, '_load_rgbd_points', lambda *a, **k: points)
    monkeypatch.setattr(door_plane, 'select_door_region_points',
                        lambda *a, **k: (np.ones(len(points), dtype=bool), np.zeros(4)))
    (tmp_path / 'camera.json').write_text('{}')
    (tmp_path / 'rgb.png').touch(); (tmp_path / 'depth.png').touch()

    tracked, tracking = observer.correct(pose, tmp_path, np.eye(4))
    assert not tracking['applied']
    assert tracking['max_yaw_correction_deg'] == 15.
    np.testing.assert_array_equal(tracked, pose)

    rebuilt, diagnostic = observer.reconstruct_closed(pose, tmp_path, np.eye(4), [0., 0., 1.])
    assert diagnostic['applied'], diagnostic
    assert diagnostic['door_plane']['inlier_fraction'] == 1.
    assert diagnostic['door_plane']['yaw_correction_deg'] == pytest.approx(21.)
    root = rebuilt @ np.asarray(setup['assets']['alignment'])
    np.testing.assert_allclose(root[:3, 2], [0., 0., 1.], atol=1e-12)
    handle = np.asarray(setup['assets']['alignment']) @ np.asarray(setup['assets']['T_asset_handle'])
    np.testing.assert_allclose((rebuilt @ handle)[:3, 3], (pose @ handle)[:3, 3], atol=1e-12)
    actual_normal = (rebuilt @ observer.door.pose)[:3, 2]
    assert abs(actual_normal @ normal) == pytest.approx(1.)


def test_shared_reference_repairs_old_record_without_rewriting_it(prepared_no_knob, monkeypatch, tmp_path):
    _, setup = prepared_no_knob
    setup['microwave_frame_reconstruction'] = {'applied': False}
    original = deepcopy(setup)
    replacement = np.asarray(setup['closed_reference_poses_sdk'][MICROWAVE]).copy()
    root = replacement @ np.asarray(setup['assets']['alignment'])
    root[:3, :3] = Rotation.from_euler('xyz', [6., -2., 30.], degrees=True).as_matrix()
    replacement = root @ np.linalg.inv(setup['assets']['alignment'])
    replacement[:3, 3] += [.001, .002, .003]
    monkeypatch.setattr(door_plane.DoorPlaneObserver, 'reconstruct_closed',
                        lambda *a: (replacement, {'applied': True, 'door_plane': {'applied': True}}))
    result = resolve_closed_reference(setup, tmp_path)
    assert setup == original
    np.testing.assert_array_equal(result['closed_reference_poses_sdk'][MICROWAVE], replacement)
    from gene_agent.realworld.microwave.operation_perception import OperationPerception
    runtime = OperationPerception(result)
    np.testing.assert_allclose(runtime.reader.root,
        replacement @ np.asarray(result['assets']['alignment']))
    assert resolve_closed_reference(result, tmp_path) == result  # 不重复应用变换。


@pytest.mark.parametrize('runtime_translation', [0., .01])
@pytest.mark.parametrize('tilt_deg', [0., 6.])
def test_frozen_scene_and_planner_use_configured_initial_state_without_sdk(
        prepared_no_knob, tmp_path, monkeypatch, runtime_translation, tilt_deg):
    from gene_agent.realworld.microwave import frozen_preview as preview
    _, setup = prepared_no_knob
    capture = tmp_path / 'capture'
    capture.mkdir()
    setup['reference_frame'] = {'frame_number': 73, 'captured_at_unix_ms': 12345.}
    setup['microwave_frame_reconstruction'] = {'applied': True}
    rotation = Rotation.from_euler('x', tilt_deg, degrees=True).as_matrix()
    table = np.asarray(setup['table']['table_pose_world']); table[:3, :3] = rotation
    setup['table']['table_pose_world'] = table.tolist()
    root = np.asarray(setup['closed_reference_poses_sdk'][MICROWAVE]) @ np.asarray(setup['assets']['alignment'])
    root[:3, :3] = rotation
    setup['closed_reference_poses_sdk'][MICROWAVE] = (root @ np.linalg.inv(setup['assets']['alignment'])).tolist()
    setup = resolve_closed_reference(setup, capture)
    actual_initial = preview.OperationPerception(setup)
    # 模拟真机初始化返回了修正后的参考，确保离线端不绕过它重读原注册 pose。
    actual_initial.poses[MICROWAVE][0, 3] += runtime_translation
    actual_initial.reader.root[0, 3] += runtime_translation
    actual_initial.anchor['T_world_scene_asset'] = actual_initial.reader.root.tolist()
    monkeypatch.setattr(preview, 'OperationPerception', lambda *a, **k: actual_initial)
    source = tmp_path / 'perception_setup.json'
    monkeypatch.setattr(preview, 'load_perception_setup', lambda _: (source, setup))
    monkeypatch.setattr(preview, 'planning_options', lambda *a, **k: {})
    # 使用真实 pool/factory 分派，只替换需要 GPU 的底层构造；覆盖本次
    # insert 路径姿态参数误传给基础 SynchronousPlanner 的异常。
    from gene_agent.motion.curobo.core import SynchronousPlanner
    from gene_agent.motion.curobo.orientation_constraint import OrientationConstrainedPlanner
    from gene_agent.realworld.microwave.strategy_planning import held_orientation
    monkeypatch.setattr(SynchronousPlanner, '__init__', lambda self, **kwargs: None)
    monkeypatch.setattr(SynchronousPlanner, 'close', lambda self: None)
    monkeypatch.setattr(preview.SceneArchive, 'add_perception', lambda *a: None)
    def planned(scene, **kwargs):
        constraint = held_orientation(np.eye(4))
        lease = kwargs['planner_pool'].acquire(
            {'path_orientation_constraint': constraint}, scene['snapshot'])
        assert isinstance(lease.planner, OrientationConstrainedPlanner)
        assert lease.planner.path_orientation_constraint == constraint
        import mujoco
        model = mujoco.MjModel.from_xml_path(scene['scene_xml_path'])
        qpos = scene['snapshot']['qpos_snapshot']
        width = json.loads(Path('config/robots/gripper_parallel_slide_proxy.json').read_text(
            encoding='utf-8'))['home_width_m']
        for side in ('left', 'right'):
            expected = json.loads(Path(f'config/robots/realman_{side}_default_pose.json').read_text(
                encoding='utf-8'))['joints_rad']
            actual = [qpos[model.joint(f'{side}_joint_{i}').qposadr[0]] for i in range(1, 8)]
            np.testing.assert_array_equal(actual, expected)
            assert scene['provenance']['gripper_widths_m'][side] == width
        np.testing.assert_allclose(scene['provenance']['aligned_object_poses_world'][MICROWAVE],
                                   actual_initial.reader.root, atol=1e-12)
        assert scene['provenance']['microwave_root_anchor'] == actual_initial.anchor
        np.testing.assert_allclose(actual_initial.reader.root[:3, :3], rotation, atol=1e-12)
        table_record = next(row for row in scene['snapshot']['records'] if row['geom_name'] == 'scene_table')
        np.testing.assert_allclose(table_record['T_world_geom'], table, atol=1e-8)
        assert scene['provenance']['robot_state_source'] == 'configured_initial_pose'
        assert not list(capture.glob('*state*.json'))
        return {'status': 'wiring_verified_not_a_planning_success'}
    monkeypatch.setattr(preview, 'plan_microwave_task1', planned)
    import builtins
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith(('Robotic_Arm', 'RealMan')):
            pytest.fail('offline preview imported hardware SDK')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    (tmp_path / 'preview').mkdir()
    assert preview.plan_frozen_perception(tmp_path, tmp_path / 'preview')['status'].startswith('wiring_verified')
