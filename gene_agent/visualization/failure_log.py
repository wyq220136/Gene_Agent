"""Viser 共用的详细失败日志；仅使用保存证据，不推测碰撞或全局不可达。"""
import json

from gene_agent.feedback.failure_location import failure_paths, failed_motion_stage, path_failure_location


def _value(value):
    return json.dumps(value, ensure_ascii=False, default=lambda v: v.tolist())


def failure_log_lines(row):
    raw = row.get("raw_motion_result") or {}
    evidence = raw.get("failure_evidence") or {}
    detail = raw.get("failure_detail") or {}
    origin = raw.get("failure_origin") or {}
    nested_stage = failed_motion_stage(raw.get("details") or {})
    lines = []
    if origin:
        label = "异常抛出模块" if origin.get("kind") == "python_exception" else "失败返回模块"
        lines.append(f"{label}：{origin.get('module', '未记录')}.{origin.get('function', '未记录')}"
                     + (f" ({origin['file']}:{origin.get('line', '?')})" if origin.get('file') else ''))
        if origin.get("exception_type"):
            lines.append("异常类型：" + origin["exception_type"])
    if raw.get("status"):
        lines.append(f"cuRobo 后端状态：{raw['status']}；分类：{raw.get('failure_category', '未记录')}")
        if raw.get("message"):
            lines.append("后端失败原因：" + str(raw['message']))
    propagation = raw.get("propagation_origin") or {}
    if propagation:
        lines.append(f"任务停止位置：{propagation.get('module', '未知')}.{propagation.get('function', '未知')}"
                     + (f" ({propagation['file']}:{propagation.get('line', '?')})" if propagation.get('file') else ''))
    pivot = raw.get("pivot_path_metrics") or {}
    if pivot:
        lines.append("原位旋转路径约束：" + _value(pivot))
    target = row.get("target_tcp_pose_world")
    if target is None:
        target = evidence.get("target") or (raw.get("target_kinematics") or {}).get("target_tcp_pose_world")
    ik = raw.get("ik_diagnostic") or (evidence.get("goal") or {}).get("ik") or {}
    ik_failed = (detail.get("stage") == "goal_ik" or
                 raw.get("failure_category") in {"goal_ik_no_solution", "ik_pose_not_converged", "ik_constraint_rejected"})
    if target is not None:
        lines.append(("IK 失败请求终点" if ik_failed else "请求终点") + "：T_world_tcp=" + _value(target))
    if ik_failed:
        lines.append("IK 在上述目标位姿求解失败。")
        if target is not None:
            lines.append('IK 失败位置 world xyz(m)：' + _value([target[i][3] for i in range(3)]))
    start = evidence.get("start") or (raw.get("start_state_check") or {}).get("collision_diagnostic") or {}
    if any(start.get(k) is True for k in ("scene_collision", "self_collision", "joint_limit_violation")):
        lines.append("请求起点约束：" + _value({k: start[k] for k in
            ("scene_collision", "self_collision", "joint_limit_violation", "colliding_obstacles") if k in start}))
        q = row.get("start_joint_positions_rad") or evidence.get("start_joint_positions_rad")
        if q is not None:
            lines.append("请求起点 q(rad)：" + _value(q))
    paths = failure_paths(raw)
    for number, path in enumerate(paths):
        q = path.get("positions_rad") or []
        index, reason = path_failure_location(raw, path)
        label = f"轨迹 #{path.get('trajectory_index', number)}（共 {len(q)} 点）"
        if not isinstance(index, int) or not 0 <= index < len(q):
            valid = path.get('waypoint_validity') or []
            if len(valid) == len(q) and valid and all(valid):
                lines.append(label + '：全部离散点通过碰撞和关节限位检查。')
            continue
        sampled = "sampled" in str(path.get("check_scope", ""))
        lines.append(label + f"：首个{'已抽查' if sampled else '已检查'}无效点 index={index}（第{index+1}点，编号从0开始）。")
        lines.append(f'失败判定：点 index={index} {reason}。')
        times = path.get("times_s") or []
        if len(times) == len(q):
            lines.append(f"点位时间：t={times[index]:.6f} s")
        names = row.get("start_joint_names") or row.get("joint_names") or evidence.get("start_joint_names") or raw.get("joint_names")
        if names:
            lines.append("关节顺序：" + _value(names))
        lines.append("失败点关节 q(rad)：" + _value(q[index]))
        tcp = path.get("tcp_path_world_m") or []
        if len(tcp) == len(q):
            lines.append("失败点 TCP world xyz(m)：" + _value(tcp[index]))
        check = path.get("collision") or {}
        flags = [(key, text) for key, text in (("scene_collision", "场景碰撞"),
                 ("self_collision", "自碰撞"), ("joint_limit_violation", "关节越限")) if check.get(key) is True]
        if flags:
            lines.append("点位归属：" + "、".join(text for _, text in flags))
        if check.get("scene_collision") is True and check.get("colliding_obstacles"):
            lines.append("碰撞障碍：" + _value(check["colliding_obstacles"]))
        for sphere in check.get("robot_collision_spheres_world") or []:
            if sphere.get("collision_types"):
                lines.append("碰撞连杆/球：" + _value({k: sphere[k] for k in
                    ("link", "sphere_index", "collision_types", "colliding_obstacles", "center_world_m", "radius_m") if k in sphere}))
        invalid = [i for i, valid in enumerate(path.get("waypoint_validity") or []) if valid is False]
        if not invalid:
            invalid = [i for i, valid in zip(path.get("checked_waypoint_indices") or [], path.get("checked_validity") or []) if valid is False]
        if invalid:
            lines.append("无效点 index：" + _value(invalid))
    count, accepted = ik.get("seed_count"), ik.get("successful_seed_count")
    if count is not None:
        lines.append(f"IK 候选：后端接受 {accepted if accepted is not None else '未知'}/{count}。")
    for seed in ik.get("seeds") or []:
        if seed.get("success") is True:
            continue
        lines.append("IK 候选诊断：" + _value({k: seed[k] for k in
            ("index", "position_error_m", "rotation_error_rad", "tcp_pose_converged", "constraint_feasible") if k in seed}))
        check = seed.get("collision_check") or {}
        if any(check.get(k) is True for k in ("scene_collision", "self_collision", "joint_limit_violation")):
            lines.append("该 IK 候选约束：" + _value({k: check[k] for k in
                ("scene_collision", "self_collision", "joint_limit_violation", "colliding_obstacles") if k in check}))
    for error in evidence.get("errors") or []:
        lines.append("诊断采集异常：" + _value(error))
    reference = row.get("plan_ref") or row.get("result_ref") or row.get("source")
    if reference:
        lines.append("原始证据：" + str(reference))
    nested = None if nested_stage is None else nested_stage["result"]
    if isinstance(nested, dict) and nested.get("backend") and nested.get("failure"):
        from gene_agent.feedback.failure_contract import raw_motion_result
        request = nested_stage.get("request") or {}
        lines.append("下层运动规划失败：" + str(nested_stage.get('name') or '未记录子段名'))
        lines.extend(failure_log_lines({"raw_motion_result": raw_motion_result(nested),
            "target_tcp_pose_world": (nested_stage.get("target") or request.get("target") or {}).get("matrix"),
            "start_joint_names": (request.get("start") or {}).get("joint_names"),
            "start_joint_positions_rad": (request.get("start") or {}).get("positions_rad")}))
    stack = raw.get("traceback") or raw.get("raw_error")
    if stack:
        lines.append("异常堆栈：\n" + str(stack))
    return lines
