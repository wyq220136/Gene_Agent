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
