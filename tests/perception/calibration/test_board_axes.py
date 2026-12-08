"""人工板可见面与 SDK 轴向合同；不连接设备。"""
import numpy as np
import pytest
from gene_agent.perception_modules.camera.calibration.board_axes import chessboard_points, validate_manual_up


def test_surface_frame_is_right_handed_and_visible():
    cv2 = pytest.importorskip("cv2")
    points = chessboard_points((11, 8), .015, "surface_up")
    assert points[1, 0] > 0 and points[11, 1] < 0
    # 实际相机位于板上方；板 +Z 朝向相机，R 绕 X 半转。
    T = np.eye(4); T[:3,:3] = np.diag([1., -1., -1.]); T[:3,3] = [.1, .2, 1.]
    K = np.array([[900.,0,640],[0,900,360],[0,0,1]])
    pixels, _ = cv2.projectPoints(points, cv2.Rodrigues(T[:3,:3])[0], T[:3,3], K, np.zeros(5))
    ok, rv, tv = cv2.solvePnP(points, pixels, K, np.zeros(5))
    assert ok
    fitted = np.eye(4); fitted[:3,:3] = cv2.Rodrigues(rv)[0]; fitted[:3,3] = tv.ravel()
    np.testing.assert_allclose(fitted, T, atol=1e-6)
    validate_manual_up(np.linalg.inv(fitted), np.eye(4))
    # 同一图像沿用旧的行正向点序，会得到朝背面的 Z；人工 SDK 对轴路线必须拒绝。
    _, rv, tv = cv2.solvePnP(chessboard_points((11,8), .015), pixels, K, np.zeros(5))
    fitted[:3,:3] = cv2.Rodrigues(rv)[0]; fitted[:3,3] = tv.ravel()
    with pytest.raises(ValueError, match="camera_sdk_axis_inconsistent"):
        validate_manual_up(np.linalg.inv(fitted), np.eye(4))


def test_inconsistent_manual_result_is_not_written(tmp_path):
    import json
    from gene_agent.perception_modules.camera.calibration.single_arm_calibration import calibrate_single_arm_from_positions
    camera = np.eye(4); camera[2,3] = -.85
    (tmp_path/'camera_to_board.json').write_text(json.dumps({'camera_to_board':camera.tolist(), 'origin_confirmed':True,'captured_at_ns':123}))
    target=tmp_path/'cam_param.json';target.write_text('{"serial":"unchanged"}')
    with pytest.raises(ValueError, match="camera_sdk_axis_inconsistent"):
        calibrate_single_arm_from_positions(tmp_path,'right',[.2,.3,-.1],[.16,.05,-.175],board_unchanged_confirmed=True)
    assert target.read_text() == '{"serial":"unchanged"}'
