"""抓取搜索中的完整放碗前瞻，以及选中轨迹的无求解器交接。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from gene_agent.motion.model import motion_request_from_dict, motion_result_from_dict
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.tasks.policies.microwave_task.operations.transfer_scene import FrozenGeometry
from .macro_planning import candidate_planning_scope
from .prediction import report_basis, assumption_check
from .strategy_planning import predicted_scene, write_report

_PROFILE = Path(__file__).resolve().parents[3] / "data/task_1/skills/skill_profiles.json"


def _environment(scene):
    """去掉活动物体；桌面、柜体、门和另一臂障碍保持原几何。"""
    from .planning_reuse import collision_geometry_identity
    snapshot = deepcopy(scene["snapshot"])
    snapshot["scene_model"] = {kind: {n: v for n, v in objects.items()
        if "bowl" not in n.lower()} for kind, objects in snapshot["scene_model"].items()}
    for key in ("gripper_snapshot", "transferred_objects", "moving_body_names",
                "disabled_body_names", "scope"):
        snapshot.pop(key, None)
    return collision_geometry_identity(snapshot)


def stage_anchor(scene, *, tcp_bowl=None):
    p = scene["provenance"]
    robot = dict(scene["robot_metadata"])
    # 每帧重新导出的目录不同，模型内容和配置身份必须一致。
    xml = Path(robot.pop("xml_path"))
    robot["model_sha256"] = hashlib.sha256(xml.read_bytes()).hexdigest()
    return {"environment": _environment(scene),
        "skill_profile_sha256": hashlib.sha256(_PROFILE.read_bytes()).hexdigest(),
        "scene_config_sha256": p["scene_config_sha256"],
        "robot_metadata_sha256": hashlib.sha256(json.dumps(robot,
            sort_keys=True).encode()).hexdigest(),
        "width_m": p["gripper_widths_m"]["right"],
        "T_tcp_bowl": None if tcp_bowl is None else np.asarray(tcp_bowl).tolist(),
        "bowl_pose_world": p["aligned_object_poses_world"]["Bowl/Bowl_0"]}


def retained_stage(row):
    request = motion_request_from_dict(row["request"])
    result = motion_result_from_dict(row["result"])
    if (row["status"] != "planned" or not result.success or result.trajectory is None
            or result.goal_state is None or request.request_id != result.request_id
            or request.operation != result.operation):
        raise ValueError("筛选轨迹不完整，停止执行；不能重新规划替代")
    return SkillStage(row["name"], row["status"], request.target, request, result,
                      {**row.get("details", {}), "exact_screened_plan": True})


def validate_retained_stage(scene, stage, *, max_start_error_rad=.02,
                            max_width_error_m=.005, max_bowl_translation_m=.02,
                            max_bowl_rotation_rad=np.deg2rad(20.)):
    """只比较实测前提，不调用 IK/规划；偏离即退出本次已选方案。"""
    from gene_agent.knowledge.geometry.transforms import pose_delta
    from gene_agent.realworld.scene import observed_tcp_pose
    if not getattr(stage, "details", {}).get("exact_screened_plan"):
        return
    anchor = stage.details["screened_anchor"]
    p = scene["provenance"]
    if (p.get("physics_stepped") is not False or not p.get("pose_frame_verified")
            or p.get("collision_snapshot_sha256") != scene["snapshot"]["snapshot_sha256"]
            or scene["snapshot"]["active_group"] != stage.request.group):
        raise ValueError("筛选轨迹的当前观测或活动臂不一致，停止执行")
    current = stage_anchor(scene)
    if any(current[k] != anchor[k] for k in
           ("environment", "scene_config_sha256", "robot_metadata_sha256", "skill_profile_sha256")):
        raise ValueError("筛选后场景/机器人配置已变化，停止执行，不二次规划")
    names = scene["robot_metadata"]["joint_groups"]["right"]
    if tuple(names) != stage.request.start.joint_names:
        raise ValueError("筛选轨迹关节顺序不一致")
    q = np.asarray(p["joint_positions_by_group_rad"]["right"])
    if (not np.isfinite(q).all() or
            np.max(np.abs(q-stage.request.start.positions_rad)) > max_start_error_rad):
        raise ValueError("实测起点偏离筛选轨迹，停止执行，不二次规划")
    if (not np.isfinite(current["width_m"]) or
            abs(current["width_m"]-anchor["width_m"]) > max_width_error_m):
        raise ValueError("实测夹爪开口偏离筛选状态，停止执行")
    bowl = np.asarray(current["bowl_pose_world"])
    expected = anchor["bowl_pose_world"]
    if anchor["T_tcp_bowl"] is not None:
        bowl = np.linalg.inv(observed_tcp_pose(scene)) @ bowl
        expected = anchor["T_tcp_bowl"]
    error = pose_delta(expected, bowl, field="筛选持物/放置关系")
    if error[0] > max_bowl_translation_m or error[1] > max_bowl_rotation_rad:
        raise ValueError("物体偏离筛选持物/放置关系，停止执行")


def make_insert_check(scene, case, options, pool):
    """挂到 lift 候选循环：完整 insert/松爪/撤离失败就继续下一 lift。"""
    def check(proposal, request, result, closed, tcp, bowl, output):
        from .insert_planning import plan_observed_bowl_insert_prefix
        data = mujoco.MjData(case.model)
        mujoco.mj_copyData(data, case.model, closed)
        frozen = FrozenGeometry(case.model, data, case.metadata["robot"])
        relation = np.linalg.inv(tcp) @ bowl
        start_scene = predicted_scene(scene, frozen, output / "closed_scene")
        lift = SkillStage("lift", "planned", request.target, request, result,
            {"exact_screened_plan": True, "screened_anchor": stage_anchor(start_scene,
                                                                        tcp_bowl=relation)})
        for name, value in zip(result.goal_state.joint_names, result.goal_state.positions_rad):
            data.qpos[case.model.joint(name).qposadr[0]] = value
        mujoco.mj_forward(case.model, data)
        site = data.site(case.metadata["robot"]["tcp_sites"]["right"])
        lifted_tcp = np.eye(4)
        lifted_tcp[:3, :3] = site.xmat.reshape(3, 3)
        lifted_tcp[:3, 3] = site.xpos
        placed = lifted_tcp @ relation
        adr = case.model.joint("bowl_free").qposadr[0]
        data.qpos[adr:adr+3] = placed[:3, 3]
        mujoco.mju_mat2Quat(data.qpos[adr+3:adr+7], placed[:3, :3].ravel())
        mujoco.mj_forward(case.model, data)
        lifted_scene = predicted_scene(scene, frozen, output / "lifted_scene")
        held = {**report_basis(lifted_scene, "hold"), "grasp_success": False,
            "selected_candidate_id": proposal.candidate_id,
            "physical_grasp_check": assumption_check(lifted_scene).to_dict(),
            "postcondition": assumption_check(lifted_scene).to_dict()}
        # 未选分支隔离审批缓存，否则同名 insert/retreat 会覆盖已选分支。
        with candidate_planning_scope():
            prefix = plan_observed_bowl_insert_prefix(lifted_scene, {**held, "grasp": held},
                planner_pool=pool, output_dir=output / "insert", **{"seed": request.seed, **options})
        if not prefix["success"]:
            return {"success": False, "evidence_ref": str(output / "insert/insert_plan.json")}
        prefix = {**prefix, **{k: s.to_dict() for k, s in prefix.items()
                             if isinstance(s, SkillStage)}}
        # 每段的场景状态由同一预测合同构造；原轨迹逐点保留。
        for key in ("held_turn_stage", "preplace_stage", "insert_stage"):
            if prefix.get(key):
                prefix[key]["details"].update(exact_screened_plan=True,
                    screened_anchor=stage_anchor(lifted_scene, tcp_bowl=relation))
        targets = prefix["targets"]
        insert = retained_stage(prefix["insert_stage"])
        from .strategy_planning import released_planning_geometry
        maximum = case.metadata["robot"]["grippers"]["right"]["width_range_m"][1]
        from gene_agent.realworld.devices.grippers.realman.adapter import bounded_opening_width
        released = released_planning_geometry(frozen, insert.result.goal_state, relation,
                                              bounded_opening_width(maximum, maximum))
        release_scene = predicted_scene(scene, released, output / "released_scene")
        for row in targets["screened_retreat_stages"].values():
            row["details"].update(exact_screened_plan=True,
                                  screened_anchor=stage_anchor(release_scene))
        bundle = {"schema_version": 1, "selected_candidate_id": proposal.candidate_id,
                  "lift_stage": lift.to_dict(), "prefix": prefix,
                  "microwave_frame_alignment": options["microwave_frame_alignment"]}
        bind_snapshot_refs(output.parent, [bundle["lift_stage"], *[
            prefix[k] for k in ("held_turn_stage", "preplace_stage", "insert_stage")
            if prefix.get(k)], *targets["screened_retreat_stages"].values()])
        path = output / "accepted_plan.json"
        write_report(path, bundle)
        return {"success": True, "insert_lookahead_ref": str(path)}
    return check


def bind_snapshot_refs(root, rows):
    """跨 pick/insert 宏保留实际规划碰撞世界，预览不能换成当前快照。"""
    refs = {}
    for path in Path(root).rglob("collision_snapshot.json"):
        snapshot = json.loads(path.read_text())
        refs[snapshot["snapshot_sha256"]] = str(path.resolve())
    for row in rows:
        digest = row["request"]["scene"]["snapshot_sha256"]
        if digest not in refs:
            raise ValueError(f"筛选轨迹缺少原碰撞快照：{row['name']}")
        row["details"]["screened_collision_snapshot_ref"] = refs[digest]


def reuse_insert_prefix(scene, pick_report, *, microwave_frame_alignment,
                        current_hold_check, output, insert_depth_offset_m,
                        retreat_rotation_local_deg):
    from .insert_planning import build_observed_bowl_insert_targets
    bundle = json.loads(Path(pick_report["insert_lookahead_ref"]).read_text())
    prefix = deepcopy(bundle["prefix"])
    targets = prefix["targets"]
    if (microwave_frame_alignment != bundle["microwave_frame_alignment"]
            or insert_depth_offset_m != targets["insert_depth_offset_microwave_y_m"]
            or list(retreat_rotation_local_deg) != targets["retreat_rotation_tcp_local_xyz_deg"]):
        raise ValueError("insert 配置与候选前瞻不同，停止；不能二次规划")
    # 继续保留现场持物证据检查；生成几何不调用规划器。
    build_observed_bowl_insert_targets(scene, pick_report,
        microwave_frame_alignment=microwave_frame_alignment,
        current_hold_check=current_hold_check, insert_depth_offset_m=insert_depth_offset_m,
        retreat_rotation_local_deg=retreat_rotation_local_deg)
    stages = {key: retained_stage(prefix[key]) if prefix.get(key) else None
              for key in ("held_turn_stage", "preplace_stage", "insert_stage")}
    validate_retained_stage(scene, stages["held_turn_stage"] or stages["preplace_stage"])
    write_report(Path(output) / "insert_plan.json", {**prefix, "trajectory_reused": True})
    return {**prefix, **stages, "trajectory_reused": True, "planning_wall_s": 0.}
