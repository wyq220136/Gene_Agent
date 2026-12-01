"""标定门框的 ROI 应排除炉顶/门窗，不放宽平面采纳门限。"""
import numpy as np
from test_automatic_microwave_setup import prepared, prepared_no_knob
from gene_agent.realworld.microwave import door_plane as module
from gene_agent.realworld.microwave.perception_setup import MICROWAVE


def test_calibrated_door_roi_excludes_outer_clutter(prepared_no_knob, monkeypatch, tmp_path):
    _, record = prepared_no_knob
    observer = module.DoorPlaneObserver(record['assets'])
    pose = np.asarray(record['closed_reference_poses_sdk'][MICROWAVE])
    handle_in_door = np.linalg.inv(observer.door.pose) @ observer.handle.pose
    half_grip_height = np.max(np.abs(observer.handle.local_vertices[:, 2]))
    # 与把手相邻的门板，及旧 40 mm 外扩才会收入的非平面边缘。
    center = handle_in_door[0, 3]
    xs = np.linspace(center - .07, center - .04, 20)
    ys = np.linspace(-.04, .04, 18)
    panel = np.array([[x, y, 0.] for x in xs for y in ys])
    rng = np.random.default_rng(71)
    clutter = np.column_stack((rng.choice(xs, 700),
        rng.uniform(half_grip_height + .015, half_grip_height + .035, 700),
        rng.uniform(-.035, .035, 700)))
    local = np.vstack((panel, clutter))
    door = pose @ observer.door.pose
    points = local @ door[:3, :3].T + door[:3, 3]
    broad, _ = module.select_door_region_points(points, pose, observer.door, observer.handle)
    assert broad[len(panel):].any(), '对照：旧 ROI 确实混入边缘点'
    monkeypatch.setattr(module, '_load_rgbd_points', lambda *a, **kw: points)
    (tmp_path / 'camera.json').write_text('{}')
    (tmp_path / 'rgb.png').touch()
    (tmp_path / 'depth.png').touch()
    corrected, diagnostic = observer.correct(pose, tmp_path, np.eye(4))
    assert diagnostic['applied'], diagnostic
    assert diagnostic['selected_point_count'] == len(panel)
    assert diagnostic['inlier_fraction'] == 1.
    assert diagnostic['max_yaw_correction_deg'] == 15.
    np.testing.assert_allclose(corrected, pose, atol=1e-12)


def test_clutter_only_roi_cannot_create_a_plane(prepared_no_knob, monkeypatch, tmp_path):
    _, record = prepared_no_knob
    observer = module.DoorPlaneObserver(record['assets'])
    pose = np.asarray(record['closed_reference_poses_sdk'][MICROWAVE])
    door = pose @ observer.door.pose
    local = np.array([[x, y, 0.] for x in np.linspace(.08, .12, 20)
                      for y in np.linspace(.095, .105, 20)])
    monkeypatch.setattr(module, '_load_rgbd_points', lambda *a, **kw:
                        local @ door[:3, :3].T + door[:3, 3])
    (tmp_path / 'camera.json').write_text('{}')
    (tmp_path / 'rgb.png').touch()
    (tmp_path / 'depth.png').touch()
    corrected, diagnostic = observer.correct(pose, tmp_path, np.eye(4))
    assert not diagnostic['applied']
    assert diagnostic['reason'] == 'door_plane_occluded_or_sparse'
    np.testing.assert_array_equal(corrected, pose)
