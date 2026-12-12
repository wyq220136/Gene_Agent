"""Read a saved RGB-D perception record without opening any live device."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gene_agent.knowledge.geometry import validate_pose


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_rgbd_cloud(perception_dir: str | Path, setup: dict, *,
                           T_world_sdk=None, max_points: int = 80_000) -> dict:
    """Back-project the confirmed capture; never contacts camera/Pose/robot services."""
    perception = Path(perception_dir).expanduser().resolve()
    folder = perception / "capture"
    paths = {name: folder / name for name in ("rgb.png", "depth.png", "camera.json")}
    camera = json.loads(paths["camera.json"].read_text(encoding="utf-8"))
    rgb = np.asarray(Image.open(paths["rgb.png"]).convert("RGB"))
    raw_depth = np.asarray(Image.open(paths["depth.png"]), dtype=float)
    scale = {
        "millimeter": .001, "millimeters": .001, "mm": .001,
        "meter": 1., "meters": 1., "m": 1.,
    }.get(camera.get("depth_unit"))
    if scale is None:
        raise ValueError("capture/camera.json 必须明确 depth_unit")
    depth = raw_depth * scale
    if depth.shape != rgb.shape[:2]:
        raise ValueError("RGB 和深度尺寸不同")

    declared = setup["camera"]
    intrinsic = np.asarray(camera["intrinsic_matrix"], dtype=float)
    if (camera.get("serial") != declared["serial"]
            or not np.allclose(intrinsic, declared["intrinsic_matrix"], atol=1e-6, rtol=0)
            or declared.get("height") not in (None, depth.shape[0])
            or declared.get("width") not in (None, depth.shape[1])):
        raise ValueError("冻结帧与感知记录的相机/内参/分辨率不一致")
    if camera.get("frame_number") != setup["reference_frame"]["frame_number"]:
        raise ValueError("冻结 RGB-D 与关闭参考不是同一帧")
    for path in paths.values():
        expected = setup.get("input_sha256", {}).get(str(path))
        if expected is None:
            matches = [digest for name, digest in setup.get("input_sha256", {}).items()
                       if name.replace("\\", "/").endswith("/capture/" + path.name)]
            expected = matches[0] if len(matches) == 1 else None
        if expected is not None and _sha256(path) != expected:
            raise ValueError(f"已确认的冻结帧被修改: {path}")

    world_sdk = np.eye(4) if T_world_sdk is None else validate_pose(T_world_sdk)
    world_camera = world_sdk @ validate_pose(declared["T_sdk_camera"])
    rows, columns = np.indices(depth.shape)
    camera_points = np.stack((
        (columns - intrinsic[0, 2]) * depth / intrinsic[0, 0],
        (rows - intrinsic[1, 2]) * depth / intrinsic[1, 1],
        depth,
    ), axis=-1)
    points = camera_points @ world_camera[:3, :3].T + world_camera[:3, 3]
    valid = np.isfinite(depth) & (depth > .1) & (depth <= 3.)
    points = points[valid]
    colors = rgb[valid]
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
        points, colors = points[indices], colors[indices]
    return {
        "points": points.astype(np.float32),
        "colors": colors.astype(np.uint8),
        "metadata": {
            "source": "saved_perception_rgbd",
            "frame_number": camera["frame_number"],
            "point_count": int(len(points)),
            "world_frame": "right_sdk_base",
            "T_world_camera": world_camera.tolist(),
            "depth_scale_m": scale,
            "image_size_wh": [depth.shape[1], depth.shape[0]],
            "input_sha256": {path.name: _sha256(path) for path in paths.values()},
        },
    }
