"""读取已有 FoundationPose 输出，构造带来源的真机场景快照。

pose.json 保存的是相机坐标系中的物体 pose；相机参数里的
``<side>_extrinsic_matrix`` 是 ``T_sdk_camera``。这里只做坐标组合和
来源核对，不重新运行分割或姿态估计，也不假定历史文件是实时感知。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from gene_agent.knowledge.geometry import validate_pose


def recorded_timestamp(value) -> float | str | None:
    """保存原时间字段；非有限值用 JSON 字符串表示，缺失值保留 null。"""
    if value is None or isinstance(value, str):
        return value
    if math.isfinite(value):
        return float(value)
    return str(float(value))


def usable_timestamp(value) -> float | None:
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def timestamps_conflict(first, second) -> bool:
    """同次冻结图的两个可用采样时间才参与来源核对。"""
    a, b = usable_timestamp(first), usable_timestamp(second)
    return a is not None and b is not None and not math.isclose(a, b, rel_tol=0., abs_tol=1.)


def elapsed_seconds(start_ms, end_ms) -> float | None:
    start, end = usable_timestamp(start_ms), usable_timestamp(end_ms)
    return None if start is None or end is None else (end - start) / 1000.


@dataclass(frozen=True)
class ObservedScene:
    """SDK base 下的具名物体位姿与来源。

    默认全部同帧；操作范围复用必须在 perception_refresh 中逐对象保存原观测，
    pose_frame_verified 只表示来源/变换已核对，不把复用状态解释为当前帧测量。
    """

    side: str
    camera_id: str
    frame_number: int
    timestamp_ms: float | str | None
    T_sdk_camera: np.ndarray
    object_poses_sdk: Mapping[str, np.ndarray]
    sources: Mapping[str, str]
    pose_frame_verified: bool
    # 非同帧的静态复用必须逐对象保留原始来源，不能冒充新测量。
    perception_refresh: Mapping | None = None

    def __post_init__(self):
        object.__setattr__(self, "timestamp_ms", recorded_timestamp(self.timestamp_ms))


def _object_pose_path(task_dir: Path, object_id: str) -> Path:
    parts = object_id.split("/")
    if len(parts) != 2 or any(not part or part in {".", ".."} for part in parts):
        raise ValueError("object_id 必须为 Category/Instance，不能包含相对路径")
    if any("\\" in part for part in parts):
        raise ValueError("object_id 不能包含路径分隔符")
    return task_dir / "objs" / parts[0] / parts[1] / "pose.json"


def load_observed_scene(
    task_dir: str | Path, *, side: str, object_ids: Sequence[str],
    camera_id: str = "0", max_age_s: float | None = None,
    now_ms: float | None = None, require_matched_frame: bool = False,
) -> ObservedScene:
    """只读现有感知产物，不按帧龄拒绝，返回 ``T_sdk_object``。

    这里的 ``sdk`` 是 ``side`` 对应的机械臂 SDK base，不自动等于
    MuJoCo 世界坐标。双臂协作时须另外使用已标定的左右 base 转换。
    """
    if side not in {"left", "right"}:
        raise ValueError("side 必须是 left 或 right")
    if not str(camera_id).isdigit():
        raise ValueError("camera_id 必须是非负整数编号")
    ids = tuple(str(value) for value in object_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("object_ids 必须非空且不能重复")
    task_path = Path(task_dir).expanduser().resolve()
    camera_path = task_path / "camera" / f"camera_parameters_{camera_id}.json"
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    transform_name = f"{side}_extrinsic_matrix"
    if transform_name not in camera:
        raise ValueError(f"{camera_path} 缺少 {transform_name}")
    T_sdk_camera = validate_pose(camera[transform_name], field_name=transform_name)
    frame_number = int(camera["frame_number"])
    timestamp_ms = recorded_timestamp(camera.get("timestamp_ms"))
    if frame_number < 0:
        raise ValueError("相机帧号无效")

    poses: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {"camera": str(camera_path)}
    all_frames_verified = True
    pose_key = f"camera_parameters_{camera_id}"
    for object_id in ids:
        pose_path = _object_pose_path(task_path, object_id)
        payload = json.loads(pose_path.read_text(encoding="utf-8"))
        provenance = payload.get("_capture")
        if provenance is None:
            all_frames_verified = False
            if require_matched_frame:
                raise ValueError(f"{pose_path} 缺少与相机同帧来源 _capture")
        elif (not isinstance(provenance, dict)
              or str(provenance.get("camera_id")) != str(camera_id)
              or provenance.get("frame_number") != frame_number
              or timestamps_conflict(provenance.get("timestamp_ms"), timestamp_ms)):
            raise ValueError(f"{pose_path} 的同帧来源与相机参数不一致")
        candidates = payload.get(pose_key)
        if not isinstance(candidates, list) or len(candidates) != 1:
            raise ValueError(f"{pose_path} 的 {pose_key} 必须恰好一个 pose")
        T_camera_object = validate_pose(candidates[0], field_name=str(pose_path))
        poses[object_id] = validate_pose(
            T_sdk_camera @ T_camera_object, field_name=f"T_sdk_{object_id}"
        )
        sources[object_id] = str(pose_path)
    return ObservedScene(
        side, str(camera_id), frame_number, timestamp_ms,
        T_sdk_camera, poses, sources, all_frames_verified,
    )
