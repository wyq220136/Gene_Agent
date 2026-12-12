"""人工平放板坐标：X 沿角点列，Y 逆角点行，Z 朝向可见面。"""
import numpy as np


def chessboard_points(pattern_size, square_size, board_frame="opencv_rows_positive"):
    cols, rows = pattern_size
    points = np.array([[j*square_size, i*square_size, 0.] for i in range(rows)
                       for j in range(cols)], dtype=np.float32)
    if board_frame == "surface_up":
        points[:, 1] *= -1
    elif board_frame != "opencv_rows_positive":
        raise ValueError("未知棋盘格坐标约定")
    return points


def fit_board_to_sdk(board_points_m, sdk_points_m):
    """由对应 TCP 测点最小二乘求 T_SDK_BOARD；允许共面，但不能共线。"""
    board = np.asarray(board_points_m, dtype=float)
    sdk = np.asarray(sdk_points_m, dtype=float)
    if (board.ndim != 2 or board.shape[1:] != (3,) or len(board) < 3
            or sdk.shape != board.shape
            or not np.isfinite(board).all() or not np.isfinite(sdk).all()):
        raise ValueError("板和 SDK 测点必须是对应的有限 Nx3 米坐标，且至少 3 点")
    a = board - board.mean(axis=0)
    b = sdk - sdk.mean(axis=0)
    for points in (a, b):
        singular = np.linalg.svd(points, compute_uv=False)
        if singular[1] <= max(1e-9, singular[0] * 1e-6):
            raise ValueError("板和 SDK 测点必须至少包含 3 个不共线点，请分散选点")
    u, singular, vt = np.linalg.svd(a.T @ b)
    if singular[1] <= max(1e-18, singular[0] * 1e-6):
        raise ValueError("测点对应关系退化，请核对板点与 SDK 点的顺序")
    # 列向量约定 p_SDK = R @ p_BOARD + t；排除反射，保留右手旋转。
    correction = np.eye(3)
    correction[2, 2] = 1. if np.linalg.det(vt.T @ u.T) > 0 else -1.
    pose = np.eye(4)
    pose[:3, :3] = vt.T @ correction @ u.T
    pose[:3, 3] = sdk.mean(axis=0) - pose[:3, :3] @ board.mean(axis=0)
    residuals = np.linalg.norm(board @ pose[:3, :3].T + pose[:3, 3] - sdk, axis=1)
    return pose, {
        "point_count": len(board), "residuals_m": residuals.tolist(),
        "rms_m": float(np.sqrt(np.mean(residuals**2))),
        "max_error_m": float(residuals.max()),
    }


def validate_manual_up(camera_to_board, board_to_sdk):
    """人工板轴与 SDK 同向的前提必须与相机观察侧相容，不能自动翻转外参。"""
    camera_to_board = np.asarray(camera_to_board, dtype=float)
    board_to_sdk = np.asarray(board_to_sdk, dtype=float)
    if (camera_to_board.shape != (4, 4) or board_to_sdk.shape != (4, 4)
            or not np.isfinite(camera_to_board).all() or not np.isfinite(board_to_sdk).all()):
        raise ValueError("人工标定矩阵必须为有限的 4x4")
    if camera_to_board[2, 3] <= 0 or board_to_sdk[2, 2] <= 0:
        raise ValueError("camera_sdk_axis_inconsistent: 人工标定要求板 +Z 朝可见上表面并与 SDK +Z 同向；"
                         "当前相机在板 -Z 侧。请用 surface_up 点序重新采集，按显示的 +X/+Y/+Z 测量；不能把旧测量直接翻轴。")
