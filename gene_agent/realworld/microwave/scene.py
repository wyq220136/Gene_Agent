"""微波炉现场观测与碰撞场景适配。"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import Callable, Mapping, Sequence
from xml.etree import ElementTree

import numpy as np

from gene_agent.knowledge.geometry import validate_pose
from gene_agent.motion.curobo.scene import export_collision_scene
from gene_agent.realworld.perception import (ObservedScene, elapsed_seconds,
                                            recorded_timestamp, usable_timestamp)
from gene_agent.realworld.gripper_state import endpoint_overrides, retained_width_source
from gene_agent.realworld.pose_tracking import (
    capture_frozen_scene_frame,
    track_observed_scene_from_capture,
)
from gene_agent.realworld.scene import align_scene_asset_poses
from gene_agent.realworld.scene import observed_joint_state as _observed_start
from gene_agent.simulation import build_scene, set_joint_positions

_ROOT = Path(__file__).resolve().parents[3]
_SCENE_CONFIG = _ROOT / "config/scenes/task_1.json"
_INSTANCE_TO_SCENE = {
    "Bowl/Bowl_0": "bowl",
    "Microwave/Microwave_0": "microwave",
}


def microwave_articulated_joint_limits() -> dict[str, tuple[float, float]]:
    """从当前场景所用 URDF 读取门和 knob_0 的物理关节限位。

    现场状态与规划碰撞必须使用同一资产范围；特别是 knob_0 的上限
    大于半圈，不能把门角或通用 180° 规则套到旋钮上。每次读取资产，
    避免进程中更换 URDF 后沿用旧限位。
    """
    scene = json.loads(_SCENE_CONFIG.read_text(encoding="utf-8"))
    urdf = _ROOT / scene["microwave_asset"]["urdf"]
    root = ElementTree.parse(urdf).getroot()
    limits = {}
    for part, joint_name in (("door", "door_hinge"),
                             ("knob", "power_knob_rotation")):
        limit = root.find(f".//joint[@name='{joint_name}']/limit")
        if limit is None:
            raise ValueError(f"微波炉 URDF 缺少 {joint_name} 关节限位")
        lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(f"微波炉 URDF 的 {joint_name} 关节限位无效")
        limits[part] = (lower, upper)
    return limits


def _positive_vector(values: Sequence[float], *, count: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (count,) or not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError(f"{name} 必须是 {count} 个正的有限米数值")
    return array


def _finite_scalar(value: float, *, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限值")
    return number


def _object_pose_source_modes(object_ids, anchor_record, refresh):
    """来源身份与本轮是否刷新分开；复用固定锚点不改变其来源类型。"""
    retained = set((refresh or {}).get("retained_object_ids", ()))
    return {
        name: ("verified_stationary_anchor"
               if name == "Microwave/Microwave_0" and anchor_record is not None
               else "kinematic_state_estimate" if name in (refresh or {}).get("estimated_object_ids", ())
               else "retained_operation_state" if name in retained else "same_frame")
        for name in object_ids
    }


def build_observed_collision_scene(
    observed: ObservedScene, *, T_world_sdk: np.ndarray,
    T_perception_object_scene_asset: Mapping[str, np.ndarray],
    table_pose_world: np.ndarray, table_size_xy_m: Sequence[float],
    accepted_support_size_xyz_m: Sequence[float],
    accepted_support_center_xy_local_m: Sequence[float],
    accepted_table_thickness_m: float,
    joint_positions_by_group: Mapping[str, Sequence[float]],
    gripper_widths_m: Mapping[str, float], door_angle_rad: float,
    knob_angle_rad: float, turntable_height_offset_m: float,
    microwave_floor_height_offset_m: float, active_group: str,
    output_dir: str | Path, microwave_root_anchor: Mapping | None = None,
) -> dict:
    """将现场状态投到现有资产上，导出当前时刻的 cuRobo 静态场景。

    仅支持本任务当前的双臂 Realman 与可动标准夹爪。桌面、支撑尺寸
    是调用方已核对的规划代理；本函数要求它们与当前场景资产一致，
    避免界面显示一套几何、规划导出另一套几何。微波炉/转盘的仿真
    专用高度补偿不能进入真机规划。返回的快照需要在场景变化后重建。
    """
    anchor_record = None
    source_paths = dict(observed.sources)
    if microwave_root_anchor is None:
        aligned = align_scene_asset_poses(
            observed, T_world_sdk=T_world_sdk,
            T_perception_object_scene_asset=T_perception_object_scene_asset,
        )
    else:
        # 旧版开门后跟踪的 Microwave pose 实际来自把手 mesh。它可用于
        # 单独测门角，却不能覆盖仍静止的机身根 pose。这里只从当前帧
        # 取碗等动态物体；机身使用另行确认未移动的 world 锚点。
        microwave_id = "Microwave/Microwave_0"
        current_poses = {name: pose for name, pose in observed.object_poses_sdk.items()
                         if name != microwave_id}
        source_paths.pop(microwave_id, None)
        current = replace(observed, object_poses_sdk=current_poses,
                          sources=source_paths)
        current_alignment = {
            name: transform for name, transform in T_perception_object_scene_asset.items()
            if name != microwave_id
        }
        aligned = align_scene_asset_poses(
            current, T_world_sdk=T_world_sdk,
            T_perception_object_scene_asset=current_alignment,
        )
        source = microwave_root_anchor.get("source")
        verified_at = recorded_timestamp(microwave_root_anchor.get("verified_at_unix_ms"))
        if not isinstance(source, str) or not source.strip():
            raise ValueError("微波炉本体锚点须有现场来源")
        anchor_pose = validate_pose(
            microwave_root_anchor["T_world_scene_asset"],
            field_name="T_world_microwave_stationary_anchor",
        )
        aligned[microwave_id] = anchor_pose
        anchor_record = {"T_world_scene_asset": anchor_pose.tolist(),
                         "verified_at_unix_ms": verified_at, "source": source}
    if set(aligned) != set(_INSTANCE_TO_SCENE):
        raise ValueError(
            f"task_1 现场碰撞需要且只需要 {sorted(_INSTANCE_TO_SCENE)}；"
            f"收到 {sorted(aligned)}"
        )
    if active_group not in {"left", "right"}:
        raise ValueError("当前 Realman 规划组必须为 left 或 right")
    if set(joint_positions_by_group) != {"left", "right"}:
        raise ValueError("双臂关节必须全部实测，另一臂不能沿用仿真 home")
    if set(gripper_widths_m) != {"left", "right"}:
        raise ValueError("双臂夹爪开口必须全部实测")
    groups = {}
    for group, raw in joint_positions_by_group.items():
        values = np.asarray(raw, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError(f"{group} 必须提供 SDK 顺序的七轴有限弧度值")
        groups[group] = values
    widths = {group: _finite_scalar(value, name=f"{group} 夹爪开口")
              for group, value in gripper_widths_m.items()}
    table_pose = validate_pose(table_pose_world, field_name="T_world_table")
    table_size = _positive_vector(table_size_xy_m, count=2, name="桌面长宽")
    support_size = _positive_vector(
        accepted_support_size_xyz_m, count=3, name="微波炉支撑代理尺寸"
    )
    support_center = np.asarray(accepted_support_center_xy_local_m, dtype=float)
    if support_center.shape != (2,) or not np.isfinite(support_center).all():
        raise ValueError("微波炉支撑中心必须是两个有限局部坐标")
    thickness = _finite_scalar(accepted_table_thickness_m, name="桌面厚度")
    if thickness <= 0:
        raise ValueError("桌面厚度必须为正")
    door = _finite_scalar(door_angle_rad, name="门角")
    knob = _finite_scalar(knob_angle_rad, name="旋钮角")
    turntable_offset = _finite_scalar(turntable_height_offset_m, name="转盘高度补偿")
    floor_offset = _finite_scalar(microwave_floor_height_offset_m, name="炉腔地板高度补偿")
    if turntable_offset != 0 or floor_offset != 0:
        raise ValueError("仿真专用转盘/炉底高度补偿不能用于真机规划影子")

    raw_config = _SCENE_CONFIG.read_bytes()
    config = json.loads(raw_config)
    # 场景配置文件的 hash 不包含现场标定。即使重新计算后的物体 world
    # pose 恰好相同，外参或 mesh frame 对齐值被更换也必须留下新版本，
    # 供执行前复核拒绝跨标定版本使用旧轨迹。
    alignment_inputs = {
        "T_world_sdk": validate_pose(T_world_sdk, field_name="T_world_sdk").tolist(),
        "T_sdk_camera": validate_pose(
            observed.T_sdk_camera, field_name="T_sdk_camera",
        ).tolist(),
        "T_perception_object_scene_asset": {
            name: validate_pose(transform, field_name=f"{name} mesh 对齐").tolist()
            for name, transform in sorted(T_perception_object_scene_asset.items())
        },
    }
    alignment_sha256 = hashlib.sha256(json.dumps(
        alignment_inputs, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    expected_support = np.asarray([
        *config["microwave_support"]["size_xy_m"],
        config["microwave_support"]["height_m"],
    ], dtype=float)
    if not np.allclose(support_size, expected_support, rtol=0, atol=1e-9):
        raise ValueError("已核对支撑尺寸与场景资产不一致；请先校验代理资产")
    if not np.allclose(support_center, config["microwave_support"]["center_xy_local_m"],
                       rtol=0, atol=1e-9):
        raise ValueError("已核对支撑中心与场景资产不一致；请先校验代理资产")
    table_config = None
    if not math.isclose(thickness, config["table"]["thickness_m"], rel_tol=0, abs_tol=1e-9):
        from .perception_setup import task1_table_geometry
        if not math.isclose(thickness, task1_table_geometry()["thickness_m"], rel_tol=0, abs_tol=1e-9):
            raise ValueError("已核对桌面厚度与场景资产不一致；请先校验代理资产")
        # 真机使用 AffordToolAct 的薄桌面盒，必须同时更新导出几何和元数据，
        # 不能只改记录里的厚度而仍生成仿真资产的 3.5 cm 厚盒。
        table_config = {"center_xy_m": table_pose[:2, 3].tolist(), "size_xy_m": table_size.tolist(),
                        "thickness_m": thickness, "top_z_m": float(table_pose[2, 3] + table_pose[2, 2] * thickness / 2)}

    # 场景只用来计算已有资产的 FK 和碰撞几何；不进行 mj_step、落稳或
    # 接触模拟。物体 pose 来自同一观测帧，桌面由现场单独标定。
    poses = {_INSTANCE_TO_SCENE[object_id]: transform
             for object_id, transform in aligned.items()}
    poses["table"] = table_pose
    destination = Path(output_dir).resolve()
    model, data, metadata = build_scene(
        destination / "scene", seed=0, perturb=False,
        pose_overrides=poses, table_size_xy_m=tuple(table_size),
        turntable_height_offset_m=0.0, microwave_floor_height_offset_m=0.0,
        robot_profile="realman_dual_standard", table_config=table_config,
    )
    stationary_support = (microwave_root_anchor or {}).get("stationary_support_pose_sdk")
    if stationary_support is not None:
        # 微波炉微移后保持桌子及支撑箱静止，模型、XML和来源元数据同步。
        import xml.etree.ElementTree as ET
        support_pose = np.asarray(T_world_sdk) @ validate_pose(stationary_support)
        model.body("microwave_support").pos[:] = support_pose[:3, 3]
        objects = metadata["objects"]
        objects["microwave_support"]["T_world_support"] = support_pose.tolist()
        objects_xml = Path(objects["xml_path"])
        xml = ET.parse(objects_xml)
        xml.getroot().find(".//body[@name='microwave_support']").set(
            "pos", " ".join(format(float(x), ".17g") for x in support_pose[:3, 3]))
        xml.write(objects_xml, encoding="unicode")
        objects_xml.with_name("scene_metadata.json").write_text(
            json.dumps(objects, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    robot = metadata["robot"]
    # 真机沿用 AffordToolAct 的场景 link 策略；完整自身球对另行复核。
    # 只在 observed 元数据声明，不改变仿真默认的严格安装接触规则。
    robot["scene_collision_ignore_links"] = ["base_link", "link_1"]
    robot["scene_collision_ignore_source"] = (
        "AffordToolAct/tamp/curobo/planner_backend.py:"
        "DEFAULT_SCENE_COLLISION_IGNORE_LINKS/_temporarily_disable_scene_collision_links")
    Path(robot["xml_path"]).with_name("robot_metadata.json").write_text(
        json.dumps(robot, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    positions = {}
    for group, values in groups.items():
        names = robot["joint_groups"][group]
        if len(names) != len(values):
            raise ValueError(f"{group} 实测关节数与模型不符")
        positions.update(zip(names, values))
        descriptor = robot["grippers"][group]
        if descriptor["mode"] != "parallel_slide_proxy":
            raise ValueError(f"{group} 夹爪模式不支持现场开口影子：{descriptor['mode']}")
        low, high = descriptor["width_range_m"]
        if not low <= widths[group] <= high:
            raise ValueError(f"{group} 夹爪开口超出模型范围 [{low}, {high}] m")
        positions.update({name: widths[group] / 2
                          for name in descriptor["joint_names"]})
    positions[metadata["objects"]["door_joint"]] = door
    positions[metadata["objects"]["knob_joint"]] = knob
    # MuJoCo 的 reset helper 只保证数值有限，不检查关节限位；现场快照
    # 不能把越界读数静默塞进 FK，否则导出的碰撞位置会看似合理但不可信。
    for name, value in positions.items():
        joint = model.joint(name)
        if model.jnt_limited[joint.id]:
            low, high = model.jnt_range[joint.id]
            if not low - 1e-6 <= value <= high + 1e-6:
                raise ValueError(
                    f"现场关节 {name}={value:.6f} 超出模型限位 "
                    f"[{low:.6f}, {high:.6f}]"
                )
    set_joint_positions(model, data, positions)
    snapshot = export_collision_scene(
        model, data, robot, active_group, destination / "collision"
    )
    provenance = {
        "claim": ("同帧物体和实测状态投影到现有 MuJoCo 资产的规划碰撞代理；非物理执行"
                  if anchor_record is None else
                  "当前帧动态物体加现场确认静止的微波炉本体锚点；非同时曝光、非物理执行"),
        "physics_stepped": False,
        "source_frame_number": observed.frame_number,
        "source_timestamp_ms": observed.timestamp_ms,
        "pose_frame_verified": observed.pose_frame_verified,
        "source_camera_id": observed.camera_id,
        "source_side": observed.side,
        "source_paths": source_paths,
        "pose_source_modes": _object_pose_source_modes(
            aligned, anchor_record, observed.perception_refresh),
        "microwave_root_anchor": anchor_record,
        "perception_refresh": observed.perception_refresh,
        "all_objects_same_frame": not bool(observed.perception_refresh),
        "aligned_object_poses_world": {name: pose.tolist() for name, pose in aligned.items()},
        "T_world_sdk": alignment_inputs["T_world_sdk"],
        "table_pose_world": table_pose.tolist(),
        "table_size_xy_m": table_size.tolist(),
        "accepted_table_thickness_m": thickness,
        "accepted_support_size_xyz_m": support_size.tolist(),
        "accepted_support_center_xy_local_m": support_center.tolist(),
        "joint_positions_by_group_rad": {name: values.tolist() for name, values in groups.items()},
        "gripper_widths_m": widths,
        "door_angle_rad": door,
        "knob_angle_rad": knob,
        "active_group": active_group,
        "scene_config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "alignment_input_sha256": alignment_sha256,
        "collision_snapshot_sha256": snapshot["snapshot_sha256"],
        "limitations": [
            "桌面与微波炉支撑是调用方核对的规划代理；支撑按微波炉局部中心放置，未证明是真实接触几何。",
            "碰撞快照只表示当前静态状态；门、旋钮、另一臂或物体移动后必须重建。",
            "未验证 FoundationPose 精度、资产 frame 标定或真实机器人 FK/TCP。",
        ],
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "observed_scene_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "snapshot": snapshot,
        "scene_xml_path": metadata["xml_path"],
        "scene_metadata": metadata,
        "robot_metadata": robot,
        "provenance": provenance,
    }


def build_live_microwave_collision_scene(
    *, observed: ObservedScene, robots: Mapping[str, object],
    grippers: Mapping[str, object], angles: Mapping[str, Mapping],
    scene_parameters: Mapping, max_age_s: float,
    microwave_pose_mesh_path: str | Path,
    microwave_root_anchor: Mapping | None = None,
    include_knob: bool = True,
    gripper_width_overrides: Mapping[str, float] | None = None,
    robot_samples: Mapping | None = None,
) -> dict:
    """读两臂与夹爪后调用现有碰撞导出，不运行 MuJoCo 动力学。

    ``angles`` 的 door/knob 各含 ``angle_rad``、
    ``observed_at_unix_ms`` 和 ``source``。可以由传感器或现场人工
    检查提供。仅显式操作感知策略允许复用未操作状态，保留原时间及来源。``scene_parameters`` 仅包含
    标定、桌面/支撑代理、活动臂和输出目录等静态参数。
    ``microwave_pose_mesh_path`` 应与本次 FoundationPose session 的注册
    mesh 一致。旧项目的把手 mesh 在门打开后只表示门的运动，不能继续
    作为整个微波炉本体的 pose；注册来源真实性还需现场核对。
    若另给本体锚点，须在本次现场确认机身仍静止并提供确认时间；当前
    帧的把手 pose 仍不得写进机身根 pose。
    ``include_knob=False`` 时只消费门角；旋钮保留资产零角静态代理，
    来源明确标为未观测，不提供虚假的实测角或新时间戳。
    """
    refresh = observed.perception_refresh or {}
    if refresh and refresh.get("policy") != "affordtoolact_operation_scoped":
        raise ValueError("未知的感知状态复用策略")
    retained_angles = set(refresh.get("retained_angle_keys", ()))
    if not observed.pose_frame_verified:
        raise ValueError("物体 pose 未验证同帧来源")
    if set(robots) != {"left", "right"} or set(grippers) != {"left", "right"}:
        raise ValueError("必须读取两臂关节和两臂夹爪，不能沿用仿真默认状态")
    required_angles = (("door", "门角"), ("knob", "旋钮角")) if include_knob else (("door", "门角"),)
    if set(angles) != {key for key, _ in required_angles}:
        raise ValueError("必须按启用范围提供门角与旋钮角的现场读数及来源")
    reserved = {
        "observed", "joint_positions_by_group", "gripper_widths_m",
        "door_angle_rad", "knob_angle_rad", "turntable_height_offset_m",
        "microwave_floor_height_offset_m", "microwave_root_anchor",
    }
    if reserved.intersection(scene_parameters):
        raise ValueError("静态场景参数不能覆盖现场动态状态或仿真高度补偿")

    now_ms = time.time() * 1000.

    joint_limits = microwave_articulated_joint_limits()
    checked_angles = {}
    for key, title in required_angles:
        reading = angles[key]
        angle = float(reading["angle_rad"])
        source = reading["source"]
        if not math.isfinite(angle) or not isinstance(source, str) or not source.strip():
            raise ValueError(f"{title}必须是有限弧度并有非空来源")
        lower, upper = joint_limits[key]
        if not lower - 1e-6 <= angle <= upper + 1e-6:
            raise ValueError(f"{title}规划角超出当前微波炉资产关节限位 [{lower}, {upper}] rad")
        checked_angles[key] = {
            "angle_rad": angle,
            "observed_at_unix_ms": recorded_timestamp(reading.get("observed_at_unix_ms")),
            "source": source,
        }
        if key in retained_angles:
            checked_angles[key].update(observed=False, retained=True)
        if "measured_angle_rad" in reading:
            measured = float(reading["measured_angle_rad"])
            if (not math.isfinite(measured)
                    or not lower - 1e-6 <= measured <= upper + 1e-6
                    or abs(measured - angle) > math.radians(5.) + 1e-9):
                raise ValueError(f"{title}实测值与规划角度不一致")
            checked_angles[key]["measured_angle_rad"] = measured
    if not include_knob:
        checked_angles["knob"] = {"angle_rad": 0., "observed": False,
                                   "source": "disabled_knob_static_asset",
                                   "claim": "仅碰撞资产默认关节值；未感知、未操作，不是实测角"}
    mesh_name = Path(microwave_pose_mesh_path).name.lower()
    if not mesh_name:
        raise ValueError("必须记录微波炉 FoundationPose 注册 mesh")
    anchor = None
    if microwave_root_anchor is not None:
        # Retain the observed cabinet anchor without a wall-clock expiry gate.
        anchor = dict(microwave_root_anchor)
    if abs(checked_angles["door"]["angle_rad"]) > math.radians(1.) and (
        "handle" in mesh_name or "door" in mesh_name
    ) and anchor is None:
        raise ValueError(
            "门已打开：把手 mesh 的 pose 不能作为微波炉本体 pose；"
            "请沿用经检查的固定本体锚点并单独测门角，或跟踪静止柜体"
        )

    overrides = endpoint_overrides(grippers, gripper_width_overrides)
    unknown_override_groups = set(overrides) - {"left", "right"}
    if unknown_override_groups:
        raise ValueError(f"夹爪开口复用包含未知机器人组: {sorted(unknown_override_groups)}")
    joints = {}
    widths = {}
    width_sources = {}
    sample_times = {}
    if robot_samples is not None and set(robot_samples) != {"left", "right"}:
        raise ValueError("并行状态采集缺少机器人组")
    for group in ("left", "right"):
        started_ms, started_mono = time.time() * 1000., time.monotonic()
        sample = None if robot_samples is None else robot_samples[group]
        state = robots[group].read_joint_state() if sample is None else sample["joint_state"]
        expected = tuple(f"{group}_joint_{index}" for index in range(1, 8))
        if tuple(state.joint_names) != expected:
            raise ValueError(f"{group} 实测关节顺序与 RealMan 模型不一致")
        values = np.asarray(state.positions_rad, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError(f"{group} 必须有七个有效实测关节角")
        joints[group] = values.tolist()
        if group in overrides:
            width = float(overrides[group])
            source = retained_width_source(grippers[group], width)
        else:
            try:
                width = float(grippers[group].read_width_m() if sample is None else sample["width_m"])
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"{group} 夹爪状态读取失败: {exc}") from exc
            source = "sdk_live_read"
        if not math.isfinite(width) or width < 0:
            raise ValueError(f"{group} 夹爪开口必须是非负有限米数")
        widths[group] = width
        width_sources[group] = source
        stamps = ({"started_at_unix_ms": started_ms, "sampled_at_unix_ms": time.time() * 1000.,
                   "started_monotonic_s": started_mono, "ended_monotonic_s": time.monotonic()}
                  if sample is None else {key: sample[key] for key in (
                      "started_at_unix_ms", "sampled_at_unix_ms", "started_monotonic_s", "ended_monotonic_s")})
        if sample is not None and sample["width_source"] != source:
            raise ValueError("夹爪并行采样来源与本次复用声明不一致")
        sample_times[group] = {key: recorded_timestamp(value) for key, value in stamps.items()}
    ends = [usable_timestamp(row["sampled_at_unix_ms"]) for row in sample_times.values()]
    sampled_at_ms = max(ends) if None not in ends else None

    result = build_observed_collision_scene(
        observed, **dict(scene_parameters),
        joint_positions_by_group=joints, gripper_widths_m=widths,
        door_angle_rad=checked_angles["door"]["angle_rad"],
        knob_angle_rad=checked_angles["knob"]["angle_rad"],
        turntable_height_offset_m=0., microwave_floor_height_offset_m=0.,
        microwave_root_anchor=anchor,
    )
    group = result["snapshot"]["active_group"]
    sample = None if robot_samples is None else robot_samples[group]
    sdk_tcp = (robots[group].tcp_pose_from_sdk_fk(joints[group]) if sample is None
               else np.asarray(sample["tcp_pose_sdk"], dtype=float))
    world_tcp = validate_pose(np.asarray(result["provenance"]["T_world_sdk"]) @ sdk_tcp,
        field_name="T_world_tcp_from_sdk")
    result["provenance"]["tcp_poses_world"] = {group: world_tcp.tolist()}
    result["provenance"]["tcp_pose_source"] = {
        "method": "live_sdk_joints_then_vendor_fk_then_calibrated_flange_tcp",
        "reference": "AffordToolAct/robots/realman/realman_arm.py:get_tcp_pose",
        "physical_contact_evidence": False}
    completed_at_ms = time.time() * 1000.
    # 导出耗时只记录，不据此二次拒绝已构建的现场快照或触发重测。
    result["provenance"]["live_state"] = {
        "freshness_check": "fresh_input_age_record_only",
        "robot_sample_age_policy": "record_only",
        "export_age_policy": "record_only",
        "object_age_at_input_s": elapsed_seconds(observed.timestamp_ms, now_ms),
        "object_age_at_export_s": elapsed_seconds(observed.timestamp_ms, completed_at_ms),
        "robot_sampled_at_unix_ms": sampled_at_ms,
        "robot_sample_times": sample_times,
        "state_sampling_mode": "parallel_with_vision" if robot_samples is not None else "serial",
        "gripper_width_sources": width_sources,
        "declared_microwave_pose_mesh_path": str(microwave_pose_mesh_path),
        "door": checked_angles["door"], "knob": checked_angles["knob"],
        "include_knob": bool(include_knob),
        "claim": "相机和SDK按当前帧读取；物体各自的测量/缓存/估计来源见perception_refresh，估计不代表物理验证",
    }
    if refresh:
        source = result["provenance"]
        source["claim"] = "当前机器人实测状态、当前操作对象与明确来源的静态复用状态；非全部对象同帧"
        source["perception_refresh"] = refresh
        source["live_state"]["claim"] = "未刷新的对象、关节和固定柜体沿用原来源及时间；不代表当前帧测量"
    output = Path(scene_parameters["output_dir"]).resolve()
    (output / "observed_scene_provenance.json").write_text(
        json.dumps(result["provenance"], ensure_ascii=False, indent=2,
                   allow_nan=False) + "\n", encoding="utf-8",
    )
    # 从未发令的另一侧夹爪也保留首次实测值，后续仅刷新关节和场景。
    # 与执行后稳定终态区分来源；任何夹爪命令都会撤销这两个缓存。
    for group, source in width_sources.items():
        if source == "sdk_live_read":
            grippers[group].initial_observed_width_m = widths[group]
    return result


def make_live_microwave_observer(
    *, output_dir: str | Path, camera_endpoint: str, expected_serial: str,
    pose_client, sessions: Mapping[str, str], side: str, camera_id: str,
    T_sdk_camera: np.ndarray, robots: Mapping[str, object],
    grippers: Mapping[str, object],
    angle_reader: Callable[[ObservedScene], Mapping[str, Mapping]],
    scene_parameters: Mapping, max_age_s: float,
    microwave_pose_mesh_path: str | Path,
    microwave_root_anchor_reader: Callable[[ObservedScene], Mapping | None] | None = None,
    observation_filter: Callable[[ObservedScene], ObservedScene] | None = None,
    camera_calibration: Mapping | None = None,
    include_knob: bool = True,
    operation_perception=None,
    recover_session=None, capture_session=None, state_sampler=None,
) -> Callable[[], dict]:
    """生成子任务与完整 Task 共用的同步现场观测回调。

    构造回调时不拍照、不连接机器人、不规划。每次调用都另建目录，
    冻结新 RGB-D，消费交互事件刷新物体、读取两臂状态并导出碰撞；上段
    结束后重新调用即可消费实际终态，而不是预测的终点。
    """
    static = dict(scene_parameters)
    if "output_dir" in static:
        raise ValueError("静态场景参数不能预设 output_dir；每次观测需要独立目录")
    base = Path(output_dir).expanduser().resolve()
    sequence = count()

    last_camera_observation = None

    def capture_for_scene(folder):
        capture = capture_frozen_scene_frame(
            output_dir=folder / "capture", endpoint=camera_endpoint,
            expected_serial=expected_serial,
            **({"capture_session": capture_session} if capture_session is not None else {}),
        )
        # 只保存显示所需坐标链，不额外读取设备。即使后续感知/导出失败，
        # 当前原始点云仍可在固定 world 下检查；不沿用其他帧的物体位姿。
        (capture / "viewer_context.json").write_text(json.dumps({
            "schema_version": 1, "T_sdk_camera": np.asarray(T_sdk_camera).tolist(),
            **({"T_world_sdk": np.asarray(static["T_world_sdk"]).tolist()}
               if "T_world_sdk" in static else {}),
            "expected_serial": expected_serial,
        }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if camera_calibration is not None:
            from PIL import Image
            from .perception_setup import check_capture_camera
            camera_record = json.loads((capture / "camera.json").read_text(encoding="utf-8"))
            with Image.open(capture / "depth.png") as depth:
                check_capture_camera(camera_record, camera_calibration, (depth.height, depth.width))
        return capture

    def observe(*, gripper_width_overrides: Mapping[str, float] | None = None, _bootstrap_retry=False) -> dict:
        nonlocal last_camera_observation
        gripper_width_overrides = endpoint_overrides(grippers, gripper_width_overrides)
        folder = base / f"{next(sequence):04d}"
        if operation_perception is not None:
            operation_perception.prepare_capture()
        selected_sessions = (sessions if operation_perception is None else
                             operation_perception.selected_sessions(sessions))
        reuse_camera = (operation_perception is not None and not selected_sessions
                        and last_camera_observation is not None)
        folder.mkdir(parents=True, exist_ok=True)
        capture = None if reuse_camera else capture_for_scene(folder)
        from contextlib import nullcontext
        # 相机帧冻结后启动设备采样；与 Pose HTTP 等待重叠，且不共享 cuRobo。
        with (state_sampler.sample(gripper_width_overrides) if state_sampler is not None
              else nullcontext(None)) as pending:
            if selected_sessions:
                reasons = getattr(operation_perception, "pending_reasons", {})
                # 首次使用仍沿用准备阶段的跟踪会话；只在交互后的关键判定点
                # 独立注册。会话遗失的恢复继续交给现有冷启动处理。
                fresh_estimation = (operation_perception is not None and not _bootstrap_retry
                                    and any(reasons.get(key, "").startswith("post_action:")
                                            for key in selected_sessions))
                (folder / "perception_request.json").write_text(json.dumps({
                    "object_ids": sorted(selected_sessions),
                    "reasons": {key: reasons.get(key) for key in sorted(selected_sessions)},
                    "method": ("current_frame_segmentation_then_registration"
                               if fresh_estimation else "session_tracking"),
                    "fresh_frame_after_registration": bool(_bootstrap_retry),
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                from gene_agent.realworld.pose_tracking import PoseInitializationNeedsFreshFrame
                try:
                    observed = track_observed_scene_from_capture(
                        capture_dir=capture, pose_client=pose_client, sessions=selected_sessions,
                        side=side, camera_id=camera_id, T_sdk_camera=T_sdk_camera,
                        expected_serial=expected_serial, max_age_s=max_age_s,
                        output_dir=folder / "tracked",
                        # 交互后的关键帧独立注册；冷启动补采不重复注册。
                        fresh_estimation=fresh_estimation,
                        **({"recover_session": recover_session} if recover_session is not None else {}),
                    )
                except PoseInitializationNeedsFreshFrame:
                    if _bootstrap_retry:
                        raise
                    if pending is not None:
                        pending.result()
                    return observe(gripper_width_overrides=gripper_width_overrides, _bootstrap_retry=True)
            elif reuse_camera:
                observed = last_camera_observation
            else:
                record = json.loads((capture / "camera.json").read_text(encoding="utf-8"))
                observed = ObservedScene(
                    side, camera_id, int(record["frame_number"]),
                    recorded_timestamp(record.get("captured_at_unix_ms")), np.asarray(T_sdk_camera),
                    {}, {"camera": str(capture / "camera.json")}, True,
                )
            camera_observation = observed
            scoped_anchor = None
            from .live_perception import HandleOrbitError
            from .operation_perception import KeyframeStateError
            diagnostics_path = folder / "door_handle_diagnostics.json"
            try:
                if operation_perception is None:
                    canonical = getattr(angle_reader, "canonical_observation", None)
                    if canonical is not None:
                        observed, _ = canonical(observed)
                    angles = angle_reader(observed)
                else:
                    samples = None if pending is None else pending.result()
                    sdk_tcp = (robots[static["active_group"]].tcp_pose_from_sdk_fk(
                        robots[static["active_group"]].read_joint_state().positions_rad)
                        if samples is None else samples[static["active_group"]]["tcp_pose_sdk"])
                    observed, angles, scoped_anchor = operation_perception.consume(observed, tcp_pose_sdk=sdk_tcp, capture_dir=capture)
                    if observed.perception_refresh is not None:
                        observed = replace(observed, perception_refresh={
                            **observed.perception_refresh,
                            "camera_sample_mode": "retained" if reuse_camera else "acquired",
                        })
            except (HandleOrbitError, KeyframeStateError) as error:
                if isinstance(error, KeyframeStateError):
                    diagnostics_path = folder / "object_state_diagnostics.json"
                elif operation_perception is not None:
                    error.diagnostics["door_plane"] = operation_perception.plane_diagnostics
                try:
                    diagnostics_path.write_text(
                        json.dumps(error.diagnostics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                except OSError as write_error:
                    # 诊断写盘失败不能覆盖首个感知拒绝；数值仍保留在原异常中。
                    raise error from write_error
                raise
            # 校验失败也留下原始帧与数值；不能只在碰撞场景成功导出后才记录。
            diagnostics = angles["door"].get("diagnostics")
            if diagnostics is not None:
                diagnostics_path.write_text(
                    json.dumps(diagnostics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            anchor = (scoped_anchor if operation_perception is not None else
                      None if microwave_root_anchor_reader is None else
                      microwave_root_anchor_reader(observed))
            if observation_filter is not None:
                observed = observation_filter(observed)
            result = build_live_microwave_collision_scene(
                observed=observed, robots=robots, grippers=grippers,
                angles=angles, scene_parameters={**static, "output_dir": folder / "scene"},
                max_age_s=max_age_s, microwave_pose_mesh_path=microwave_pose_mesh_path,
                microwave_root_anchor=anchor,
                include_knob=include_knob,
                gripper_width_overrides=gripper_width_overrides,
                robot_samples=None if pending is None else pending.result(),
            )

            if operation_perception is not None and not reuse_camera:
                # 只复用相机来源。对象由操作策略决定是否重测，SDK 每轮照常采样。
                last_camera_observation = replace(camera_observation, object_poses_sdk={},
                    sources={k: v for k, v in camera_observation.sources.items() if k == "camera"})
            return result

    def make_push_angle_reader(feedback_output_dir):
        from copy import copy, deepcopy
        from .live_perception import LiveArticulationReader
        from .perception_setup import BOWL, MICROWAVE
        current_reader = angle_reader if operation_perception is None else operation_perception.reader
        if not isinstance(current_reader, LiveArticulationReader):
            raise TypeError("连续推门视觉反馈需要已标定的 LiveArticulationReader")
        reader = deepcopy(current_reader)
        reader.include_knob = False
        reader.objects = {BOWL, MICROWAVE}
        reader.closed_contact_pending = False
        # 中途没有重建门平面，不能把上一关键帧门平面当成本帧测量。
        reader.door_plane_angle = None
        feedback_client = copy(pose_client)
        feedback_client.timeout = 2.0
        feedback_base = Path(feedback_output_dir)
        feedback_sequence = count()

        def read_angle():
            folder = feedback_base / f"{next(feedback_sequence):06d}"
            # 不跨线程复用主观察器的 ZMQ socket；本次连接在采集结束后关闭。
            capture = capture_frozen_scene_frame(output_dir=folder / "capture",
                endpoint=camera_endpoint, expected_serial=expected_serial)
            (capture / "viewer_context.json").write_text(json.dumps({
                "schema_version": 1, "T_sdk_camera": np.asarray(T_sdk_camera).tolist(),
                **({"T_world_sdk": np.asarray(static["T_world_sdk"]).tolist()}
                   if "T_world_sdk" in static else {}), "expected_serial": expected_serial,
            }, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            if camera_calibration is not None:
                from PIL import Image
                from .perception_setup import check_capture_camera
                camera_record = json.loads((capture / "camera.json").read_text(encoding="utf-8"))
                with Image.open(capture / "depth.png") as depth:
                    check_capture_camera(camera_record, camera_calibration, (depth.height, depth.width))
            observed = track_observed_scene_from_capture(capture_dir=capture,
                pose_client=feedback_client, sessions={MICROWAVE: sessions[MICROWAVE]},
                side=side, camera_id=camera_id, T_sdk_camera=T_sdk_camera,
                expected_serial=expected_serial, max_age_s=max_age_s,
                output_dir=folder / "tracked", fresh_estimation=False)
            if observed.frame_number <= reader._last_frame:
                raise RuntimeError("反馈相机未提供比上一观测更新的帧；停止继续推门")
            # 测角仅使用本帧把手；碗只是读数器接口的静态参考，不宣称本帧观测。
            observed = replace(observed, object_poses_sdk={
                BOWL: reader.reference[BOWL].copy(), **observed.object_poses_sdk},
                perception_refresh={"observed_object_ids": [MICROWAVE],
                                    "retained_reference_object_ids": [BOWL]})
            reading = reader(observed)["door"]
            return {**reading, "frame_number": observed.frame_number, "predicted": False,
                "source": "in_motion_handle_tracking", "capture_ref": str(capture),
                "observed_object_ids": [MICROWAVE], "retained_reference_object_ids": [BOWL]}
        return read_angle

    observe.make_push_angle_reader = make_push_angle_reader
    if operation_perception is not None:
        observe.begin_operation = operation_perception.begin_operation
        observe.after_door_phase = operation_perception.after_door_phase
        observe.before_interaction = operation_perception.before_interaction
        observe.after_interaction = operation_perception.after_interaction
        observe.set_door_final_phase = operation_perception.set_door_final_phase
        observe.after_knob_phase = operation_perception.after_knob_phase
        observe.accept_current_hold = operation_perception.accept_current_hold
    return observe


__all__ = ['build_live_microwave_collision_scene', 'make_live_microwave_observer']


def bowl_state_summary(scene: dict) -> dict:
    group = scene["snapshot"]["active_group"]
    source = scene["provenance"]
    return {
        "collision_snapshot_sha256": scene["snapshot"]["snapshot_sha256"],
        "source_frame_number": source["source_frame_number"],
        "source_timestamp_ms": source["source_timestamp_ms"],
        "joint_state": _observed_start(scene).to_dict(),
        "gripper_width_m": float(source["gripper_widths_m"][group]),
        "bowl_pose_world": source["aligned_object_poses_world"]["Bowl/Bowl_0"],
    }
