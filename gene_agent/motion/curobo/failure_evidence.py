"""只在真机规划失败后采集cuRobo证据；不改变放行、目标或场景。"""
from __future__ import annotations

import copy
import traceback
import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def collect_returned_path_evidence(planner, result, raw, collision, error):
    """先检查本次返回路径的全部离散点；这一步不消耗补充IK预算。"""
    from gene_agent.feedback.failure_location import failure_paths
    paths = failure_paths(result)
    if not paths and raw is not None:
        solution = getattr(raw, 'js_solution', None)
        values = getattr(solution, 'position', None)
        if values is not None:
            try:
                values = (planner._solution_positions(solution) if hasattr(planner, '_solution_positions')
                          else _array(values))
                paths = [dict(trajectory_index=i, positions_rad=path.tolist()) for i, path in enumerate(
                    values.reshape(-1, values.shape[-2], len(planner.joint_names)))]
            except Exception as exc:
                error('read_returned_paths', exc)
    for number, path in enumerate(paths):
        q = np.asarray(path['positions_rad'], dtype=float)
        path.update(waypoint_count=len(q), check_scope='returned_discrete_waypoints')
        try:
            valid = [bool(v) for v in planner._configuration_validity(q)]
            if len(valid) != len(q):
                raise ValueError('路径检查返回的有效性数量与采样点数不一致')
            invalid = [i for i, ok in enumerate(valid) if not ok]
            path.update(checked=True, waypoint_validity=valid,
                first_invalid_waypoint=invalid[0] if invalid else None)
            if invalid:
                first = invalid[0]
                path['first_invalid_configuration'] = q[first].tolist()
                path['collision'] = collision(q[first], f'failed_path_{number}_waypoint_{first}')
        except Exception as exc:
            error(f'failure_path_constraints:{number}', exc)
        try:
            poses = np.asarray(planner.fk_batch(planner.joint_names, q))
            path['tcp_path_world_m'] = poses[:, :3, 3].tolist()
            first = path.get('first_invalid_waypoint')
            if first is not None:
                path['first_invalid_tcp_pose_world'] = poses[first].tolist()
        except Exception as exc:
            error(f'failure_path_fk:{number}', exc)
    return paths


def collect_solver_failure_evidence(planner, result, *, start, goal, target,
                                    target_frame, operation, positions, raw=None):
    from .core import summarize_ik_failure, annotate_tcp_pose_errors
    from .diagnostics import DiagnosticBudget
    budget = getattr(planner, "_failure_diagnostic_budget", None)
    if budget is None:
        budget = DiagnosticBudget(planner.diagnostic_options)
        planner._failure_diagnostic_budget = budget
    report = dict(schema_version=1, diagnostic_only=True, affects_execution_acceptance=False,
        scene_snapshot_sha256=planner.scene_snapshot_sha256,
        target_frame=target_frame, target=np.asarray(target).tolist(),
        start_joint_names=list(planner.joint_names), start_joint_positions_rad=list(positions),
        backend_status=result.get("status"), backend_failure_category=result.get("failure_category"),
        native_result_fields={}, goal={}, start=None, returned_paths=[], errors=[], facts=[],
        absolute_unreachability_proven=False)
    def error(label, exc):
        report["errors"].append(dict(operation=label, error=f"{type(exc).__name__}: {exc}",
                                     traceback=traceback.format_exc()))
    collision_cache = {}
    def collision(q, label):
        key = tuple(float(v) for v in q)
        if key not in collision_cache:
            collision_cache[key] = planner._collision_diagnostic(q, context_label=label, diagnostic_only=True)
        return copy.deepcopy(collision_cache[key])
    if operation != 'ik':
        report['returned_paths'] = collect_returned_path_evidence(planner, result, raw, collision, error)
    try:
        report['start'] = collision(positions, 'failed_request_start')
    except Exception as exc:
        error('failure_start_collision_attribution', exc)
    if raw is not None:
        for name in ("success", "status", "feasible", "valid_query", "ik_success",
                     "position_error", "rotation_error", "constraint", "cost", "dt"):
            value = getattr(raw, name, None)
            if value is None:
                continue
            try:
                if isinstance(value, (str, bool, int, float)):
                    report["native_result_fields"][name] = value
                else:
                    values = _array(value)
                    if values.dtype.kind in "biuf":
                        report["native_result_fields"][name] = values.tolist() if np.isfinite(values).all() else "non_finite"
            except Exception as exc:
                error("read_native_field:"+name, exc)
    ik = copy.deepcopy(result.get("ik_diagnostic") or {})
    if not ik and operation == "ik" and raw is not None and getattr(raw, "solution", None) is not None:
        try:
            ik = summarize_ik_failure(raw, planner._ik)
            annotate_tcp_pose_errors(ik, target, planner.joint_names, fk_batch=planner.fk_batch)
        except Exception as exc:
            error("read_native_ik_candidates", exc)
    if not ik and operation not in {"joint", "ik"} and budget.allow("failure_goal_ik", solver=True):
        try:
            diagnostic_goal = planner._followup_ik_goal(operation, target, target_frame, goal)
            solver = planner._planner.ik_solver
            native = solver.solve_pose(diagnostic_goal, current_state=start,
                                       return_seeds=solver.config.num_seeds)
            ik = summarize_ik_failure(native, solver)
            ik["source"] = "failure_followup_ik_in_unchanged_full_scene"
            annotate_tcp_pose_errors(ik, target, planner.joint_names, fk_batch=planner.fk_batch)
        except Exception as exc:
            error("failure_goal_ik", exc)
    report["goal"]["ik"] = ik
    witness = next((s for s in ik.get("seeds", ())
                    if s.get("success") is True and s.get("constraint_feasible") is True
                    and s.get("tcp_pose_converged") is True), None)
    report["goal"]["validated_solution"] = witness
    if ik:
        report["facts"].append(f"完整场景补充IK：{ik.get('successful_seed_count')}/{ik.get('seed_count')}；"
                               f"已保存所有返回种子的关节值、原始标志及world TCP FK误差。")
    if report["start"]:
        check = report["start"]
        report["facts"].append("失败起点：场景碰撞="+str(check.get("scene_collision"))
            +"，自碰撞="+str(check.get("self_collision"))+"，关节越界="+str(check.get("joint_limit_violation")))
    def pair_facts(check, label):
        for sphere in check.get("robot_collision_spheres_world", ()):
            for obstacle in sphere.get("colliding_obstacles", ()):
                report["facts"].append(f"{label}：{sphere.get('link')}/sphere#{sphere.get('sphere_index')} ↔ {obstacle}")
        for first, second in check.get("self_collision_sphere_pairs", ()):
            report["facts"].append(f"{label}：自碰撞 sphere#{first} ↔ sphere#{second}")
    pair_facts(report["start"] or {}, "起点")
    checked = []
    for seed in ik.get("seeds", ()):
        # A collision on an unconverged seed cannot explain whether the target collides.
        if seed.get("tcp_pose_converged") is not True:
            continue
        if not budget.allow("converged_goal_collision_attribution"):
            break
        try:
            checked.append(dict(seed_index=seed["index"], joint_positions_rad=seed["joint_positions_rad"],
                collision=collision(seed["joint_positions_rad"], "converged_goal_seed")))
        except Exception as exc:
            error("converged_goal_collision_attribution", exc)
    report["goal"]["converged_candidate_checks"] = checked
    for row in checked:
        pair_facts(row["collision"], "目标候选#"+str(row["seed_index"]))
    if not witness and operation != "joint" and not ik.get("world_obstruction_probe"):
        if budget.allow("failure_world_relaxed_ik", solver=True):
            try:
                diagnostic_goal = planner._followup_ik_goal(operation, target, target_frame, goal)
                report["goal"]["world_obstruction_probe"] = planner._diagnose_world_obstruction(
                    start, diagnostic_goal, diagnostic_only=True)
            except Exception as exc:
                error("failure_world_relaxed_ik", exc)
    else:
        report["goal"]["world_obstruction_probe"] = ik.get("world_obstruction_probe")
    world_probe = report["goal"].get("world_obstruction_probe") or {}
    if world_probe:
        report["facts"].append("去除世界障碍的IK对照：success="+str(world_probe.get("relaxed_ik_success"))
            +"；此对照仍保留自碰撞和关节限位。")
        pair_facts(world_probe.get("strict_collision_check") or {}, "无世界障碍IK解放回原场景")
    for path in report['returned_paths']:
        if path.get('collision'):
            pair_facts(path['collision'], f"候选轨迹#{path.get('trajectory_index', 0)}/点#{path['first_invalid_waypoint']}")
    start_check = report["start"] or {}
    start_flags = [name for name in ("scene_collision", "self_collision", "joint_limit_violation")
                   if start_check.get(name) is True]
    bad_paths = [r for r in report["returned_paths"] if r.get("first_invalid_waypoint") is not None]
    if start_flags:
        report["conclusion"] = "本次失败请求的规划起点已查实违反："+"、".join(start_flags)
        report["classification"] = "confirmed_invalid_start"
    elif bad_paths:
        report["conclusion"] = "返回候选轨迹含已查实无效的离散点；已记录各轨迹首个失败点及碰撞双方。"
        report["classification"] = "confirmed_invalid_returned_path"
    elif result.get('status') in {'pivot_path_rejected', 'linear_path_rejected'}:
        report['conclusion'] = result['message']
        report['classification'] = 'path_shape_rejected'
    elif witness:
        report["conclusion"] = "完整场景IK已返回可行关节解且TCP FK核对通过；本次停止在轨迹优化，未得到可执行路径。"
        report["classification"] = "validated_goal_but_path_optimizer_failed"
    elif checked and any(any(r["collision"].get(k) is True for k in
                            ("scene_collision", "self_collision", "joint_limit_violation")) for r in checked):
        report["conclusion"] = "已查实到达目标的返回候选违反约束；逐候选碰撞双方和限位见证据，未证明其他分支不存在。"
        report["classification"] = "confirmed_invalid_goal_candidates"
    else:
        report["conclusion"] = "目标IK求解失败。"
        report["classification"] = "no_validated_goal_in_recorded_search"
    report["budget"] = budget.to_dict()
    report["collection_status"] = "partial" if report["errors"] or budget.skipped else "collected"
    report["proof_boundary"] = "仅描述保存模型、返回候选与离散点；有限搜索失败和离散点无碰撞不能证明全局无路径或连续扫掠安全。"
    return report
