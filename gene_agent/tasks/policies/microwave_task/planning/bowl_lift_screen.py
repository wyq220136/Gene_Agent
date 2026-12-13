"""逐条筛 lift 和后续 insert，首条完整通过即停止；失败回传原搜索循环。"""
from pathlib import Path
import json

import mujoco
import numpy as np

from gene_agent.motion import CuroboPlannerAdapter, load_realman_motion_config
from gene_agent.motion.model import (
    CollisionPolicy, MotionOperation, MotionRequest, PlannerMode,
    PlanningSceneRef, PoseTarget,
)
from gene_agent.motion.curobo.scene import export_collision_scene
from .bowl_lift import make_bowl_lift_candidates
from .bowl_proxy import bowl_attachment_spheres


def screen_bowl_lift(case, proposal, approach_result, *, fk, distance_m,
                     base_position_world, attachment_profile, pool, seed, output,
                     linear_path_limits: dict | None | str = "default",
                     independent_collision_checks: bool = True, downstream_check=None):
    """用预测 approach 终点检查下一阶段合同，不声明物理夹持成功。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    end = approach_result.goal_state
    tcp = np.asarray(fk(end), dtype=float)
    frozen = mujoco.MjData(case.model)
    mujoco.mj_copyData(frozen, case.model, case.data)
    for name, value in zip(end.joint_names, end.positions_rad):
        frozen.qpos[case.model.joint(name).qposadr[0]] = value
    robot = case.metadata["robot"]
    for name in robot["grippers"]["right"]["joint_names"]:
        frozen.qpos[case.model.joint(name).qposadr[0]] = proposal.closing_width_m / 2.
    mujoco.mj_forward(case.model, frozen)
    bowl = frozen.body("bowl")
    object_pose = np.eye(4)
    object_pose[:3, :3] = bowl.xmat.reshape(3, 3)
    object_pose[:3, 3] = bowl.xpos
    spheres = bowl_attachment_spheres(case.model, attachment_profile, stage="lift")
    centers = spheres[:, :3] @ object_pose[:3, :3].T + object_pose[:3, 3]
    spheres[:, :3] = centers
    snapshot = export_collision_scene(
        case.model, frozen, robot, "right", output / "collision",
        transferred_objects={"bowl": spheres.tolist()},
    )
    settings = load_realman_motion_config(
        "right", robot, gripper_snapshot=snapshot["gripper_snapshot"],
    )
    settings["linear_path_limits"] = linear_path_limits
    settings["independent_collision_checks"] = independent_collision_checks
    world_link = tcp @ np.linalg.inv(np.asarray(settings["link_from_tcp"]))
    link_world = np.linalg.inv(world_link)
    centers_link = (link_world[:3, :3] @ centers.T).T + link_world[:3, 3]
    settings["attachment_spheres_tool"] = np.column_stack(
        (centers_link, spheres[:, 3]),
    ).tolist()
    lease = pool.acquire(
        settings, snapshot, planner_mode=PlannerMode.CUDA_GRAPH_BENCHMARK,
        random_seed=seed,
    )
    adapter = CuroboPlannerAdapter(
        lease.planner, group="right", scene_revision=case.revision,
    )
    scene = PlanningSceneRef(
        case.revision, snapshot["snapshot_sha256"], snapshot["scope"],
    )
    rows = []
    lift_passed_indices = []
    insert_passed_indices = []
    selected = None

    def save_lift_screen():
        # insert 消费原请求和轨迹；提前保留已检查前缀，便于中断后诊断。
        (output / "lift_screen.json").write_text(json.dumps({
            "success": bool(lift_passed_indices), "passed_indices": lift_passed_indices,
            "attempts": rows,
        }, ensure_ascii=False, indent=2), encoding="utf8")

    for index, target in enumerate(make_bowl_lift_candidates(
            tcp, distance_m, base_position_world)):
        request = MotionRequest(
            f"{proposal.candidate_id}:predicted_lift_{index:02d}",
            MotionOperation.LINEAR_TCP, "right", end,
            PoseTarget("world_tcp", target), scene, CollisionPolicy(), seed=seed,
        )
        result = adapter.plan(request)
        rows.append({"index": index, "request": request.to_dict(),
                     "result": result.to_dict()})
        if result.success and result.trajectory is not None:
            lift_passed_indices.append(index)
            if downstream_check is None:
                selected = index
                break
            save_lift_screen()
            downstream = downstream_check(proposal, request, result, frozen, tcp,
                                          object_pose, output / f"insert_{index:02d}")
            rows[index]["downstream"] = downstream
            if downstream["success"]:
                insert_passed_indices.append(index)
                # 已有完整可执行分支，不再规划其他 lift 或其 insert 前瞻。
                selected = index
                break
    save_lift_screen()
    evidence = {
        "success": selected is not None,
        "source": "predicted_approach_endpoint_and_current_object_pose",
        "claim": "候选前瞻；未验证闭爪接触、实际抬升或后续完整任务",
        "execution_must_reobserve_and_replan": downstream_check is None,
        "selected_index": selected,
        "lift_passed_indices": lift_passed_indices,
        **({"insert_passed_indices": insert_passed_indices}
           if downstream_check is not None else {}),
        "attempts": rows,
        "planner_pool": lease.to_dict(),
        "T_tcp_bowl": (np.linalg.inv(tcp) @ object_pose).tolist(),
        "attachment_coverage": attachment_profile.get("coverage"),
    }
    path = output / "result.json"
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf8")
    return {
        "success": evidence["success"], "evidence_ref": str(path),
        "selected_index": selected, "candidates_checked": len(rows),
        "source": evidence["source"], "claim": evidence["claim"],
        "execution_must_reobserve_and_replan": downstream_check is None,
        "selected_lift": rows[selected] if selected is not None else None,
    }
