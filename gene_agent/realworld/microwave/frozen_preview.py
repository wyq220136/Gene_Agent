"""从已保存感知规划原右臂任务；不读取 SDK，也不采集新帧或推进物理。"""
from pathlib import Path

import numpy as np

from gene_agent.motion.curobo import create_planner
from gene_agent.motion.curobo.session import CuroboPlannerPool
from gene_agent.realworld.perception import ObservedScene
from gene_agent.realworld.scene_archive import SceneArchive
from .configuration import planning_options, preview_robot_initial_state
from .perception_setup import BOWL, MICROWAVE, load_perception_setup
from .operation_perception import OperationPerception
from .scene import build_observed_collision_scene
from .plan_only import plan_microwave_task1


def plan_frozen_perception(perception, output_dir, *, include_knob=False,
                           on_preview_ready=None, placement_world=None, loaded_setup=None):
    if loaded_setup is None:
        source, setup = load_perception_setup(perception)
    else:
        source, setup = Path(perception), loaded_setup
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("本次输出目录已有内容，不能覆盖已有纯视觉规划记录")
    output.mkdir(parents=True, exist_ok=True)
    # 与真机启动共用参考修正、柜体锚点和闭门状态，不能直接拿注册 pose
    # 绕过 OperationPerception，也不能在显示端另拟合一套柜体姿态。
    initial = OperationPerception(setup, include_knob=include_knob)
    measured_poses = {name: pose.copy() for name, pose in initial.poses.items()}
    measured_microwave_root = np.asarray(initial.anchor["T_world_scene_asset"], dtype=float).copy()
    if placement_world is not None:
        # Synthetic comparison placement is interpreted directly in the shared
        # right_sdk_base/world frame. Keep current table/camera/robot inputs.
        initial.poses[BOWL] = np.asarray(placement_world["bowl_pose_world"], dtype=float)
        initial.anchor["T_world_scene_asset"] = np.asarray(
            placement_world["microwave_pose_world"], dtype=float).tolist()
    # 柜体诊断只保存到本轮输出，不改历史感知。
    from .perception_setup import save_json
    save_json(output / "perception_alignment.json", {
        "source": str(source), "reference_frame": setup["reference_frame"],
        "microwave_frame_reconstruction": setup["microwave_frame_reconstruction"],
        "closed_reference_poses_sdk": {name: pose.tolist()
                                       for name, pose in initial.poses.items()},
        "microwave_root_anchor": initial.anchor})
    starts, widths = preview_robot_initial_state()
    camera = setup["camera"]
    frame = setup["reference_frame"]
    observed = ObservedScene(
        side="right", camera_id="0", frame_number=frame["frame_number"],
        timestamp_ms=frame.get("captured_at_unix_ms", frame.get("timestamp_ms")),
        T_sdk_camera=np.asarray(camera["T_sdk_camera"]),
        object_poses_sdk={name: initial.poses[name].copy()
                          for name in (BOWL, MICROWAVE)},
        sources={"camera": str(source.parent / "capture/camera.json"),
                 "perception_setup": str(source)}, pose_frame_verified=True)
    assets, table = setup["assets"], setup["table"]
    scene = build_observed_collision_scene(
        observed, T_world_sdk=np.eye(4),
        T_perception_object_scene_asset={BOWL: np.eye(4), MICROWAVE: np.asarray(assets["alignment"])},
        table_pose_world=np.asarray(table["table_pose_world"]),
        table_size_xy_m=table["table_size_xy_m"],
        accepted_support_size_xyz_m=[*assets["support"]["size_xy_m"], assets["support"]["height_m"]],
        accepted_support_center_xy_local_m=assets["support"]["center_xy_local_m"],
        accepted_table_thickness_m=assets["table_thickness_m"],
        joint_positions_by_group=starts, gripper_widths_m=widths,
        door_angle_rad=0., knob_angle_rad=0., turntable_height_offset_m=0.,
        microwave_floor_height_offset_m=0., active_group="right",
        microwave_root_anchor=initial.anchor,
        output_dir=output / "frozen_scene")
    scene["provenance"].update(state_source="saved_perception_visual_initial",
        robot_state_source="configured_initial_pose",
        microwave_frame_reconstruction=setup["microwave_frame_reconstruction"],
        claim="冻结物体感知与配置中的双臂初始姿态；仅 FK 和规划，无 SDK、无物理执行")
    if placement_world is not None:
        scene["provenance"]["source_paths"]["bowl_mask"] = str(source.parent / "masks/bowl.png")
        scene["provenance"].update(
            synthetic_placement_source=placement_world.get("source"),
            synthetic_placement_original_world={
                "microwave": measured_microwave_root.tolist(),
                "bowl": measured_poses[BOWL].tolist()},
            synthetic_placement_world={
                "microwave": np.asarray(placement_world["microwave_pose_world"]).tolist(),
                "bowl": np.asarray(placement_world["bowl_pose_world"]).tolist()},
            synthetic_placement_note=(
                "物体位姿来自旧 MuJoCo run；当前感知点云、桌面和配置机械臂初态保留。"
                "这只是当前真机规划逻辑的纯视觉可规划性检查，不是物理或真机成功证据。"))
    archive = SceneArchive(output / "initial_scene")
    archive.add_scene(scene)
    archive.add_perception(scene, [source.parent / "capture", source,
                                  output / "perception_alignment.json"])
    # 与真机入口共用工厂，持碗阶段的路径姿态约束由对应 planner 消费。
    with CuroboPlannerPool(planner_factory=create_planner, max_entries=4) as pool:
        return plan_microwave_task1(scene, planner_pool=pool, output_dir=output,
            subtask_options=planning_options(setup, source, include_knob=include_knob),
            include_knob=include_knob, on_preview_ready=on_preview_ready)
