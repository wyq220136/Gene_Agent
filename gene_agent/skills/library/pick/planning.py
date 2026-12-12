"""最终抓取 IK 优先的最小同步规划；不依赖具体 motion 后端。"""

from __future__ import annotations

from typing import Hashable, Mapping, Sequence
from itertools import islice

import numpy as np
from scipy.spatial.transform import Rotation

from gene_agent.knowledge.grasp.model import GraspProposal
from gene_agent.motion.model import (
    CollisionAllowance, CollisionPolicy, JointState, MotionFailureKind, MotionOperation,
    MotionRequest, PlanningSceneRef, PoseTarget,
)
from gene_agent.motion.planner import MotionPlanner

from gene_agent.skills.library.pick.model import PICK_STAGE_ORDER, GRASP_STAGE_ORDER, GraspSettings
from gene_agent.skills.library.pick.pregrasp_search import PregraspRequestCache
from gene_agent.skills.runtime.planning import SkillContext, SkillPlan, SkillStage
from gene_agent.skills.runtime.poses import offset_along_tcp_z


_LEGACY_ROTATIONS_DEG = (5.0, -5.0, 10.0, -10.0, 15.0, -15.0, 20.0, -20.0)
_PREGRASP_WRIST_ROLLS_DEG = (30.0, -30.0, 60.0, -60.0, 90.0, -90.0)


def _legacy_pregrasp_targets(final: PoseTarget, distance_m: float) -> tuple[PoseTarget, ...]:
    """保留旧 X/Y 分支，并补充不改变接近轴的 wrist-roll 分支。"""
    targets: list[PoseTarget] = []
    for axis, angle in ((None, 0.0), *(("x", v) for v in _LEGACY_ROTATIONS_DEG),
                        *(("y", v) for v in _LEGACY_ROTATIONS_DEG),
                        *(("z", v) for v in _PREGRASP_WRIST_ROLLS_DEG)):
        pose = np.array(final.matrix, copy=True)
        if axis is not None:
            pose[:3, :3] = final.matrix[:3, :3] @ Rotation.from_euler(
                axis, angle, degrees=True,
            ).as_matrix()
        pose[:3, 3] = final.matrix[:3, 3] - pose[:3, 2] * distance_m
        targets.append(PoseTarget(final.frame, pose))
    return tuple(targets)


def _joint_travel_check(
    start, joint_names, positions_rad, limit_rad: float | None, *,
    reason_code: str = "joint_travel_exceeded",
) -> dict:
    """检查实际候选关节路径是否需要从当前姿态大幅反扭。"""
    if limit_rad is None:
        return {"success": True, "enabled": False}
    names = tuple(joint_names)
    if names != start.joint_names:
        raise ValueError("pregrasp 姿态检查的关节顺序与当前状态不一致")
    positions = np.asarray(positions_rad, dtype=float)
    if positions.ndim == 1:
        positions = positions[None, :]
    if (positions.ndim != 2 or positions.shape[1] != len(names)
            or not np.isfinite(positions).all()):
        raise ValueError("pregrasp 姿态检查需要有限的 waypoint × joint 数组")
    delta = np.abs(positions - np.asarray(start.positions_rad, dtype=float)[None, :])
    per_joint = np.max(delta, axis=0)
    index = int(np.argmax(per_joint))
    maximum = float(per_joint[index])
    l2 = float(np.linalg.norm(per_joint))
    total = float(np.sum(per_joint))
    return {
        "success": bool(maximum <= limit_rad + 1e-12),
        "enabled": True,
        "reason_code": None if maximum <= limit_rad + 1e-12 else reason_code,
        "maximum_joint_travel_rad": maximum,
        "maximum_joint_travel_deg": float(np.rad2deg(maximum)),
        "maximum_joint_name": names[index],
        "joint_travel_l2_rad": l2,
        "joint_travel_sum_rad": total,
        "per_joint_travel_rad": {
            name: float(value) for name, value in zip(names, per_joint)
        },
        "limit_rad": float(limit_rad),
        "limit_deg": float(np.rad2deg(limit_rad)),
        "source": "planned_joint_path_relative_to_current_executed_state",
    }


def _first_valid_pregrasps(eligible, context, settings, cache, attempts):
    """逐抓取候选展开；调用方一旦得到有效完整前缀就不再推进生成器。"""
    for item, final in eligible:
        targets = _legacy_pregrasp_targets(final, settings.approach_distance_m)
        requests = tuple(MotionRequest(
            f"{item.candidate_id}:pregrasp_ik_{index:02d}", MotionOperation.IK,
            context.group, context.start, target, context.scene,
            CollisionPolicy(), seed=context.seed,
        ) for index, target in enumerate(targets))
        results = cache.evaluate_candidates(requests)
        viable = []
        for target, request, result in zip(targets, requests, results):
            attempts.append({"candidate_id": item.candidate_id, "stage": "pregrasp_ik",
                             "request": request.to_dict(), "result": result.to_dict()})
            if not result.success or result.goal_state is None:
                continue
            posture = _joint_travel_check(
                context.start, result.goal_state.joint_names, result.goal_state.positions_rad,
                settings.max_pregrasp_joint_travel_rad,
                reason_code="pregrasp_joint_travel_exceeded",
            )
            if not posture["success"]:
                attempts.append({"candidate_id": item.candidate_id,
                                 "stage": "pregrasp_posture_check",
                                 "request_id": request.request_id, "result": posture})
                continue
            viable.append((target, float(posture.get("maximum_joint_travel_rad", 0.))))
        # 保留原有候选优先级及候选内关节行程排序，不要求其他 grasp 先算完。
        viable.sort(key=lambda row: row[1])
        for target, _ in viable:
            yield item, final, target


_IK_SCREEN_BATCH_SIZE = 128


def _candidate_batches(records):
    """按需展开；成功批次截止后不再生成后续请求。"""
    records = iter(records)
    while batch := tuple(islice(records, _IK_SCREEN_BATCH_SIZE)):
        yield batch


class GraspSkill:
    def plan(
        self,
        planner: MotionPlanner,
        proposals: Sequence[GraspProposal],
        context: SkillContext,
        settings: GraspSettings,
        *,
        contact_planner: MotionPlanner | None = None,
        contact_scene: PlanningSceneRef | None = None,
        pregrasp_target_generator=None,
        candidate_postcheck=None,
        final_ik_evidence=None,
        pregrasp_request_cache=None,
        candidate_priority_groups: Mapping[str, Hashable] | None = None,
    ) -> SkillPlan:
        """按配置筛抓取候选；真机按需寻找首条有效完整抓取前缀。"""
        if (contact_planner is None) != (contact_scene is None):
            raise ValueError("目标接触 planner 与场景快照必须同时提供")
        # 旧抓取语义：最终抓取和直线接近允许碰目标物体；pregrasp 的
        # IK 与路径依然使用完整世界障碍。不同阶段的实际快照写入各自请求，
        # 不能把一个放宽后的场景冒充为全流程的严格避碰结果。
        grasp_planner = contact_planner or planner
        grasp_scene = contact_scene or context.scene
        selected = tuple(proposals[:settings.max_grasp_candidates])
        if len({item.candidate_id for item in selected}) != len(selected):
            raise ValueError("抓取候选 ID 必须唯一")
        group_index_by_candidate = {}
        if candidate_priority_groups is not None:
            group_indices = {}
            for item in selected:
                group = candidate_priority_groups[item.candidate_id]
                group_index_by_candidate[item.candidate_id] = group_indices.setdefault(
                    group, len(group_indices),
                )
        requests = tuple(
            MotionRequest(
                f"{item.candidate_id}:final_ik", MotionOperation.IK, context.group,
                context.start, PoseTarget("world_tcp", item.tcp_pose_world), grasp_scene,
                CollisionPolicy(), seed=context.seed,
            ) for item in selected
        )
        stop_on_batch = settings.pregrasp_search == "first_successful_batch"
        requested_count = len(requests)
        final_batches = 0
        if final_ik_evidence is None:
            if stop_on_batch:
                collected = []
                for batch in _candidate_batches(requests):
                    batch_results = tuple(grasp_planner.evaluate_candidates(batch))
                    if len(batch_results) != len(batch):
                        raise RuntimeError("planner 返回的 IK 结果数量与候选不一致")
                    if any(result.request_id != request.request_id or result.operation is not MotionOperation.IK
                           for request, result in zip(batch, batch_results)):
                        raise RuntimeError("planner 的批 IK 结果顺序或 operation 不匹配")
                    collected.extend(batch_results)
                    final_batches += 1
                    if any(result.success for result in batch_results):
                        break
                results = tuple(collected)
            else:
                results = grasp_planner.evaluate_candidates(requests)
        else:
            evidence = tuple(final_ik_evidence)
            prefix_allowed = (stop_on_batch and bool(evidence)
                              and len(evidence) % _IK_SCREEN_BATCH_SIZE == 0
                              and any(result.success for _, result in evidence))
            if (len(evidence) > len(requests)
                    or (len(evidence) != len(requests) and not prefix_allowed)
                    or any(old_request.to_dict() != request.to_dict()
                           for (old_request, _), request in zip(evidence, requests))):
                raise ValueError("复用最终IK证据的请求与当前场景/起点/目标不一致")
            results = tuple(result for _, result in evidence)
        if stop_on_batch:
            selected, requests = selected[:len(results)], requests[:len(results)]
        if len(results) != len(requests):
            raise RuntimeError("planner 返回的 IK 结果数量与候选不一致")
        attempts: list[dict] = []
        for item, request, result in zip(selected, requests, results):
            if result.request_id != request.request_id or result.operation is not MotionOperation.IK:
                raise RuntimeError("planner 的批 IK 结果顺序或 operation 不匹配")
            attempts.append({"candidate_id": item.candidate_id, "stage": "final_grasp_ik",
                             "request": request.to_dict(), "result": result.to_dict()})

        if stop_on_batch:
            attempts.append({"stage": "ik_batch_screening", "phase": "final_grasp_ik",
                "policy": "first_successful_batch", "batch_size": _IK_SCREEN_BATCH_SIZE,
                "requested_count": requested_count, "checked_count": len(results),
                "remaining_count": requested_count - len(results),
                "backend_batch_count": final_batches,
                "reused_evidence": final_ik_evidence is not None,
                "stopped_on_success": any(result.success for result in results)})

        eligible = tuple(
            (item, ik_request.target)
            for item, ik_request, ik_result in zip(selected, requests, results)
            if ik_result.success
        )
        if pregrasp_request_cache is not None and pregrasp_request_cache.planner is not planner:
            raise ValueError("pregrasp 缓存必须绑定当前严格 planner")
        pregrasp_cache = pregrasp_request_cache
        if pregrasp_cache is None and (settings.deduplicate_pregrasp
                                      or settings.pregrasp_search == "first_valid_prefix"):
            pregrasp_cache = PregraspRequestCache(planner)
        if settings.pregrasp_search == "first_valid_prefix":
            candidates_to_plan = (
                (*row, None) for row in _first_valid_pregrasps(
                    eligible, context, settings, pregrasp_cache, attempts,
                )
            )
        elif settings.candidate_selection == "legacy_ik":
            # 旧 Viser 先按顺序为所有最终 IK 可达的 grasp 生成 17 个
            # pregrasp，再以 128 为一批做 IK；第一个成功批次中的首个可达
            # 候选就是最终选项。随后执行阶段若路径失败，不偷偷换 grasp。
            records = (
                (item, final, pregrasp, index, MotionRequest(
                    f"{item.candidate_id}:pregrasp_ik_{index:02d}",
                    MotionOperation.IK, context.group, context.start,
                    pregrasp, context.scene, CollisionPolicy(), seed=context.seed,
                ))
                for item, final in eligible
                for index, pregrasp in enumerate(
                    (pregrasp_target_generator or _legacy_pregrasp_targets)(
                        final, settings.approach_distance_m,
                    )
                )
            )
            viable: list[tuple[
                GraspProposal, PoseTarget, PoseTarget, float, float, float, int, JointState,
            ]] = []
            pregrasp_batches = backend_pregrasp_batches = checked_pregrasps = 0
            stopped_pregrasps = False
            # 全量排序原本就要解全部候选：先跨原批次去重，再紧凑分批，
            # 最后按原记录顺序展开结果。first-valid 路径仍保留原早停语义。
            all_prechecks = None
            if (not stop_on_batch and pregrasp_cache is not None
                    and settings.max_pregrasp_joint_travel_rad is not None):
                records = tuple(records)
                all_prechecks = pregrasp_cache.evaluate_candidates(
                    tuple(row[4] for row in records), batch_size=128)
            for batch in _candidate_batches(records):
                pregrasp_batches += 1
                checked_pregrasps += len(batch)
                batch_requests = tuple(row[4] for row in batch)
                prechecks = (all_prechecks[checked_pregrasps - len(batch):checked_pregrasps] if all_prechecks is not None else
                             pregrasp_cache.evaluate_candidates(batch_requests) if pregrasp_cache is not None
                             else planner.evaluate_candidates(batch_requests))
                backend_pregrasp_batches += int(any(not result.metrics.get("request_reuse") for result in prechecks))
                if len(prechecks) != len(batch):
                    raise RuntimeError("planner 返回的 pregrasp IK 数量与候选不一致")
                for (item, final, pregrasp, branch_index, request), result in zip(batch, prechecks):
                    if result.request_id != request.request_id or result.operation is not MotionOperation.IK:
                        raise RuntimeError("planner 的 pregrasp IK 结果顺序或 operation 不匹配")
                    attempts.append({
                        "candidate_id": item.candidate_id, "stage": "pregrasp_ik",
                        "request": request.to_dict(), "result": result.to_dict(),
                    })
                    if not result.success or result.goal_state is None:
                        continue
                    posture = _joint_travel_check(
                        context.start, result.goal_state.joint_names,
                        result.goal_state.positions_rad,
                        settings.max_pregrasp_joint_travel_rad,
                        reason_code="pregrasp_joint_travel_exceeded",
                    )
                    if not posture["success"]:
                        attempts.append({
                            "candidate_id": item.candidate_id,
                            "stage": "pregrasp_posture_check",
                            "request_id": request.request_id,
                            "result": posture,
                        })
                        continue
                    viable.append((
                        item, final, pregrasp,
                        float(posture.get("maximum_joint_travel_rad", 0.)),
                        float(posture.get("joint_travel_l2_rad", 0.)),
                        float(posture.get("joint_travel_sum_rad", 0.)),
                        branch_index, result.goal_state,
                    ))
                # 真机对齐首个成功批次；行程门槛保留，只在已求解批次中挑选。
                if viable and (stop_on_batch or settings.max_pregrasp_joint_travel_rad is None):
                    stopped_pregrasps = True
                    break
            if stop_on_batch:
                attempts.append({"stage": "ik_batch_screening", "phase": "pregrasp_ik",
                    "policy": "first_successful_batch", "batch_size": _IK_SCREEN_BATCH_SIZE,
                    "checked_count": checked_pregrasps, "checked_batch_count": pregrasp_batches,
                    "backend_batch_count": backend_pregrasp_batches,
                    "stopped_on_success": stopped_pregrasps,
                    "viable_count": len(viable), "ranking_scope": "checked_batches_only"})
            if settings.max_pregrasp_joint_travel_rad is not None:
                candidate_rank = {
                    item.candidate_id: index for index, item in enumerate(selected)
                }
                travel_keys = ["maximum_joint_travel_rad", "joint_travel_l2_rad", "joint_travel_sum_rad"]
                if candidate_priority_groups is None:
                    ranking_keys = [*travel_keys, "knowledge_candidate_rank", "pregrasp_branch_index"]
                    viable.sort(key=lambda row: (
                        *row[3:6], candidate_rank[row[0].candidate_id], row[6],
                    ))
                else:
                    group_cost = {}
                    for row in viable:
                        group = group_index_by_candidate[row[0].candidate_id]
                        cost = row[3:6]
                        group_cost[group] = min(group_cost.get(group, cost), cost)
                    ranking_keys = ["group_minimum_joint_travel", "knowledge_candidate_rank",
                                    *travel_keys, "pregrasp_branch_index"]
                    viable.sort(key=lambda row: (
                        group_cost[group_index_by_candidate[row[0].candidate_id]],
                        candidate_rank[row[0].candidate_id], *row[3:6], row[6],
                    ))
                attempts.append({
                    "stage": "candidate_joint_state_ranking",
                    "source": "current_executed_joint_state",
                    "scope": "first_successful_batch" if stop_on_batch else "all_checked_candidates",
                    "ranking_keys": ranking_keys,
                    "candidates": [{
                        "candidate_id": row[0].candidate_id,
                        "maximum_joint_travel_rad": row[3],
                        "joint_travel_l2_rad": row[4],
                        "joint_travel_sum_rad": row[5],
                        "knowledge_candidate_rank": candidate_rank[row[0].candidate_id],
                        "pregrasp_branch_index": row[6],
                        **({"priority_group_index": group_index_by_candidate[row[0].candidate_id],
                            "group_minimum_joint_travel": list(
                                group_cost[group_index_by_candidate[row[0].candidate_id]])}
                           if candidate_priority_groups is not None else {}),
                    } for row in viable],
                })
                candidates_to_plan = tuple((*row[:3], row[7]) for row in viable)
            else:
                candidates_to_plan = tuple((*row[:3], None) for row in viable[:1])
        else:
            candidates_to_plan = tuple(
                (item, final, offset_along_tcp_z(final, -settings.approach_distance_m), None)
                for item, final in eligible
            )

        for item, final, pregrasp, screened_joint_state in candidates_to_plan:
            pre_request = MotionRequest(
                f"{item.candidate_id}:pregrasp", MotionOperation.PLAN, context.group,
                context.start, pregrasp, context.scene, CollisionPolicy(), seed=context.seed,
                approximate_ik_budget=(settings.pregrasp_approximate_ik_budget
                                       if screened_joint_state is None else None),
                joint_target=screened_joint_state,
            )
            pre_result = (pregrasp_cache.plan(pre_request) if pregrasp_cache is not None
                          else planner.plan(pre_request))
            if (pre_result.request_id != pre_request.request_id
                    or pre_result.operation is not MotionOperation.PLAN):
                raise RuntimeError("planner 返回的 pregrasp 结果与请求不匹配")
            attempts.append({"candidate_id": item.candidate_id, "stage": "pregrasp",
                             "request": pre_request.to_dict(), "result": pre_result.to_dict()})
            if not pre_result.success or pre_result.goal_state is None or pre_result.trajectory is None:
                if (settings.pregrasp_search != "first_valid_prefix" and settings.candidate_selection == "legacy_ik"
                        and settings.max_pregrasp_joint_travel_rad is None):
                    return SkillPlan("grasp", item.candidate_id, (
                        SkillStage("open", "planned", details={
                            "width_m": float(item.parameters.get(
                                "pregrasp_opening_width_m", settings.open_width_m,
                            )),
                        }),
                        SkillStage("pregrasp", "failed", pregrasp, pre_request, pre_result),
                        SkillStage("approach", "not_executed"),
                        SkillStage("close", "not_executed"),
                    ), tuple(attempts))
                continue
            posture = _joint_travel_check(
                context.start, pre_result.trajectory.joint_names,
                pre_result.trajectory.positions_rad,
                settings.max_pregrasp_joint_travel_rad,
                reason_code="pregrasp_joint_travel_exceeded",
            )
            if posture["enabled"]:
                attempts.append({
                    "candidate_id": item.candidate_id,
                    "stage": "pregrasp_posture_check",
                    "request_id": pre_request.request_id,
                    "result": posture,
                })
            if not posture["success"]:
                continue

            # 指尖接触碗边仅属于直线接近阶段；pregrasp 仍使用严格碰撞检查。
            approach_policy = CollisionPolicy(
                "finger_object_contact",
                (CollisionAllowance("gripper_fingers", context.object_id, "抓取时的预期指尖接触"),),
            )
            approach_request = MotionRequest(
                f"{item.candidate_id}:approach", MotionOperation.LINEAR_TCP,
                context.group, pre_result.goal_state, final, grasp_scene,
                approach_policy, seed=context.seed,
            )
            approach_details = {}
            approach_stage_request = approach_request
            if settings.align_before_approach:
                from .approach import plan_aligned_approach
                approach_result, approach_details, segments = plan_aligned_approach(
                    planner, grasp_planner, approach_request, context.scene,
                )
                attempts.extend({"candidate_id": item.candidate_id, **row} for row in segments)
                attempts.append({"candidate_id": item.candidate_id, "stage": "approach",
                                 "composition": approach_details,
                                 "result": approach_result.to_dict()})
                approach_stage_request = None
            else:
                approach_result = grasp_planner.plan(approach_request)
                if (approach_result.request_id != approach_request.request_id
                        or approach_result.operation is not MotionOperation.LINEAR_TCP):
                    raise RuntimeError("planner 返回的 approach 结果与请求不匹配")
                attempts.append({"candidate_id": item.candidate_id, "stage": "approach",
                                 "request": approach_request.to_dict(),
                                 "result": approach_result.to_dict()})
            if approach_result.success and approach_result.trajectory is None:
                raise RuntimeError("直线接近成功结果必须包含轨迹")
            if approach_result.success:
                approach_posture = _joint_travel_check(
                    pre_result.goal_state,
                    approach_result.trajectory.joint_names,
                    approach_result.trajectory.positions_rad,
                    settings.max_approach_joint_travel_rad,
                    reason_code="approach_joint_travel_exceeded",
                )
                if approach_posture["enabled"]:
                    attempts.append({
                        "candidate_id": item.candidate_id,
                        "stage": "approach_posture_check",
                        "request_id": approach_request.request_id,
                        "result": approach_posture,
                    })
                if not approach_posture["success"]:
                    continue
            approach_status = "planned" if approach_result.success else "failed"
            if (approach_result.failure is not None
                    and approach_result.failure.kind is MotionFailureKind.INVALID_REQUEST
                    and ("operation" in approach_result.failure.summary
                         or "不支持" in approach_result.failure.summary)):
                approach_status = "unsupported"
            # 启用姿态连续性约束时，候选筛选的语义是找到一条完整且不反扭的
            # pregrasp + approach 前缀。第一条安全 pregrasp 的直线接近失败
            # 不能阻止后续候选继续竞争；旧兼容模式仍保留首次候选行为。
            if (approach_status != "planned"
                    and (settings.pregrasp_search == "first_valid_prefix"
                         or settings.max_pregrasp_joint_travel_rad is not None
                         or settings.max_approach_joint_travel_rad is not None)):
                continue
            if approach_status == "planned" and candidate_postcheck is not None:
                downstream = candidate_postcheck(item, pre_result, approach_result)
                if not isinstance(downstream, dict) or type(downstream.get("success")) is not bool:
                    raise ValueError("候选后续检查必须返回含bool success的证据")
                attempts.append({"candidate_id": item.candidate_id,
                                 "stage": "postgrasp_feasibility", "result": downstream})
                if not downstream["success"]:
                    continue
            later = "planned" if approach_result.success else "not_executed"
            # 旧版 GraspSkill 优先执行候选自带的预抓取开口，接触后再按
            # 该候选的 closing width 闭合。这里不能用任务默认开口覆盖
            # Bowl Ring 的 41 mm / 7 mm，否则视觉和碰撞快照都会不同。
            pregrasp_width = float(item.parameters.get(
                "pregrasp_opening_width_m", settings.open_width_m,
            ))
            if not np.isfinite(pregrasp_width) or pregrasp_width < item.closing_width_m:
                raise ValueError("候选预抓取开口必须有限且不小于闭合宽度")
            stages = (
                SkillStage("open", "planned", details={"width_m": pregrasp_width}),
                SkillStage("pregrasp", "planned", pregrasp, pre_request, pre_result),
                SkillStage("approach", approach_status, final, approach_stage_request,
                           approach_result, details=approach_details),
                SkillStage("close", later, details={
                    "width_m": item.closing_width_m,
                    "candidate_nominal_closing_width_m": item.closing_width_m,
                }),
            )
            assert tuple(stage.name for stage in stages) == GRASP_STAGE_ORDER
            return SkillPlan("grasp", item.candidate_id, stages, tuple(attempts))

        # 这里可以区分最终 grasp 完全无 IK 解与 pregrasp 全部规划失败。
        any_ik = any(result.success for result in results)
        return SkillPlan("grasp", None, (
            SkillStage("open", "not_executed", details={
                "width_m": settings.open_width_m,
                "final_ik_checked": len(requests),
                "final_ik_success_count": sum(r.success for r in results),
            }),
            SkillStage("pregrasp", "failed" if any_ik else "not_executed"),
            SkillStage("approach", "not_executed"),
            SkillStage("close", "not_executed"),
        ), tuple(attempts))


def make_postpick_candidates(
    grasp_pose: np.ndarray, pregrasp_pose: np.ndarray, distance_m: float,
    *, translation_direction_world: np.ndarray | Sequence[float] | None = None,
) -> tuple[np.ndarray, ...]:
    """按旧 PickSkill 顺序生成撤离 pose，供视觉与在线物理执行共用。

    平移方向始终由已选 pregrasp 减 grasp 决定；局部旋转只改变
    TCP 姿态，不改变撤离终点。物理执行在闭爪后另行检查当前状态、
    附着物和每个候选的完整路径。
    """
    grasp = np.asarray(grasp_pose, dtype=float)
    pregrasp = np.asarray(pregrasp_pose, dtype=float)
    if grasp.shape != (4, 4) or pregrasp.shape != (4, 4):
        raise ValueError("grasp 和 pregrasp 必须是 4x4 pose")
    direction = (pregrasp[:3, 3] - grasp[:3, 3]
                 if translation_direction_world is None
                 else np.asarray(translation_direction_world, dtype=float))
    norm = float(np.linalg.norm(direction))
    distance = float(distance_m)
    if not np.isfinite(grasp).all() or not np.isfinite(pregrasp).all() \
            or not np.isfinite(distance) or distance <= 0 or norm <= 1e-9:
        raise ValueError("post-pick 撤离方向和距离必须有限且非零")
    translation = direction / norm * distance
    rotations = (5.0, -5.0, 10.0, -10.0, 15.0, -15.0, 20.0, -20.0)
    candidates: list[np.ndarray] = []
    for axis, angle in ((None, 0.0), *(("x", v) for v in rotations),
                        *(("y", v) for v in rotations)):
        pose = np.array(grasp, copy=True)
        if axis is not None:
            pose[:3, :3] = grasp[:3, :3] @ Rotation.from_euler(
                axis, angle, degrees=True,
            ).as_matrix()
        pose[:3, 3] = grasp[:3, 3] + translation
        candidates.append(pose)
    return tuple(candidates)


class PickSkill:
    def plan(
        self,
        planner: MotionPlanner,
        proposals: Sequence[GraspProposal],
        context: SkillContext,
        settings: GraspSettings,
        *,
        contact_planner: MotionPlanner | None = None,
        contact_scene: PlanningSceneRef | None = None,
        pregrasp_target_generator=None,
        candidate_postcheck=None,
        final_ik_evidence=None,
        pregrasp_request_cache=None,
        candidate_priority_groups: Mapping[str, Hashable] | None = None,
    ) -> SkillPlan:
        grasp = GraspSkill().plan(
            planner, proposals, context, settings,
            contact_planner=contact_planner, contact_scene=contact_scene,
            pregrasp_target_generator=pregrasp_target_generator,
            candidate_postcheck=candidate_postcheck,
            final_ik_evidence=final_ik_evidence,
            pregrasp_request_cache=pregrasp_request_cache,
            candidate_priority_groups=candidate_priority_groups,
        )
        # 抬升目标必须从闭爪后的实际 TCP 状态生成；静态规划在此只记录
        # 阶段契约，物体附着代理由执行时已验证的双指接触建立。
        lift = SkillStage("lift", "not_executed", details={
            "distance_m": settings.lift_distance_m,
            "path_kind": "linear_tcp",
            "reason": "需要闭爪后的实际关节状态和附着物碰撞快照",
        })
        hold = SkillStage("hold", "not_executed", details={
            "duration_s": settings.hold_duration_s,
            "reason": "需要抬升后的实际物体和夹爪状态",
        })
        stages = grasp.stages + (lift, hold)
        assert tuple(stage.name for stage in stages) == PICK_STAGE_ORDER
        return SkillPlan("pick", grasp.selected_candidate_id, stages, grasp.attempts)

    def plan_visual_retreat(
        self,
        planner: MotionPlanner,
        initial: SkillPlan,
        attached: SkillContext,
        settings: GraspSettings,
        *,
        candidate_poses: Sequence[np.ndarray] | None = None,
    ) -> SkillPlan:
        """按候选顺序直接筛选 post-pick TCP 直线轨迹。

        调用方必须在 approach 成功且闭爪后建立新的 attach 碰撞快照。
        撤离方向取已选 pregrasp 减去 grasp；局部姿态依次为 0°、
        X ±5/10/15/20°、Y ±5/10/15/20°。每个候选都使用最终实际执行的
        LINEAR_TCP 合同筛选；首条成功轨迹直接复用。
        """
        approach = initial.stage("approach")
        pregrasp = initial.stage("pregrasp")
        close = initial.stage("close")
        if (approach.status != "planned" or approach.target is None
                or approach.result is None or approach.result.goal_state is None
                or pregrasp.target is None or close.status != "planned"):
            raise ValueError("只有完成 approach 和 close 后才能规划视觉撤离")
        if attached.start != approach.result.goal_state:
            raise ValueError("attach 后的规划起点必须是 approach 的实际终点")

        poses = (make_postpick_candidates(
            approach.target.matrix, pregrasp.target.matrix,
            settings.lift_distance_m,
        ) if candidate_poses is None else tuple(candidate_poses))
        candidates = tuple(PoseTarget(approach.target.frame, pose) for pose in poses)

        attempts = list(initial.attempts)
        selected: tuple[int, PoseTarget, MotionRequest, object] | None = None
        for index, target in enumerate(candidates):
            request = MotionRequest(
                f"{initial.selected_candidate_id}:postpick_screen_{index:02d}",
                MotionOperation.LINEAR_TCP, attached.group, attached.start, target,
                attached.scene, CollisionPolicy(), seed=attached.seed,
            )
            result = planner.plan(request)
            if (result.request_id != request.request_id
                    or result.operation is not MotionOperation.LINEAR_TCP):
                raise RuntimeError("planner 返回的 post-pick 筛选结果与请求不匹配")
            attempts.append({
                "candidate_id": initial.selected_candidate_id,
                "stage": "postpick_screen", "index": index,
                "request": request.to_dict(), "result": result.to_dict(),
            })
            if result.success and result.trajectory is not None:
                selected = (index, target, request, result)
                break

        hold = SkillStage("hold", "not_executed", details={
            "duration_s": settings.hold_duration_s,
        })
        if selected is None:
            lift = SkillStage("lift", "failed", details={
                "reason": "全部 post-pick 候选都没有完整轨迹",
                "candidates_checked": len(candidates),
            })
        else:
            index, target, request, result = selected
            lift = SkillStage(
                "lift", "planned", target, request, result,
                {"screened_candidate_index": index, "path_kind": "linear_tcp",
                 "candidate_screen_trajectory_reused": True},
            )
            hold = SkillStage("hold", "planned", details={
                "duration_s": settings.hold_duration_s,
            })
        stages = initial.stages[:4] + (lift, hold)
        assert tuple(stage.name for stage in stages) == PICK_STAGE_ORDER
        return SkillPlan("pick", initial.selected_candidate_id, stages, tuple(attempts))


def _pose(value) -> np.ndarray:
    transform = np.asarray(value, dtype=float)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("抓取 pose 必须是有限 4x4 矩阵")
    if not np.allclose(transform[3], [0, 0, 0, 1]) or not np.allclose(
        transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6
    ) or np.linalg.det(transform[:3, :3]) < 0:
        raise ValueError("抓取 pose 必须是合法刚体变换")
    return transform.copy()


def make_pregrasp_pose(final_pose, *, retreat_m: float = .08) -> np.ndarray:
    """沿 TCP -Z 从接触目标退回；候选 +Z 是朝物体的接近方向。"""
    retreat = float(retreat_m)
    if not np.isfinite(retreat) or retreat <= 0:
        raise ValueError("retreat_m 必须为正有限值")
    final = PoseTarget("world_tcp", _pose(final_pose))
    return np.array(offset_along_tcp_z(final, -retreat).matrix, copy=True)
