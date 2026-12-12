"""失败来源与已保存路径的位置证据；不调用规划器或修改放行条件。"""
from copy import deepcopy
from pathlib import Path
from collections.abc import Mapping


def failed_motion_stage(value):
    """定位失败阶段的真实子请求；组合父结果不冒充某个子段。"""
    stage = value.get("stage") if isinstance(value.get("stage"), Mapping) else value
    if not isinstance(stage.get("result"), Mapping):
        return None
    details = stage.get("details") or {}
    composition = details.get("approach_composition") or details
    for segment in composition.get("segments") or []:
        result = segment.get("result") or {}
        if result.get("success") is False:
            request = segment.get("request") or {}
            return dict(name=segment.get("phase"), status="failed", request=request,
                        target=request.get("target"), result=result)
    return stage


def exception_origin(error):
    """记录真正抛出异常的栈帧，而非外层捕获模块。"""
    trace = error.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    if trace is None:
        return {"kind": "python_exception", "exception_type": type(error).__name__}
    frame = trace.tb_frame
    path = Path(frame.f_code.co_filename)
    try:
        path = path.resolve().relative_to(Path(__file__).resolve().parents[2])
    except ValueError:
        # 外部依赖保留模块名与文件名，不把机器安装目录写入元数据。
        path = Path(path.name)
    return dict(kind="python_exception", exception_type=type(error).__name__,
                module=frame.f_globals.get("__name__", "unknown"),
                function=frame.f_code.co_name, file=str(path), line=trace.tb_lineno)


def failure_paths(raw):
    """统一既有两种失败路径格式；原始采样点索引不重编号。"""
    evidence = raw.get("failure_evidence") or {}
    paths = (evidence.get("returned_paths") or raw.get("diagnostic_trajectories")
             or (raw.get("diagnostic") or {}).get("failed_trajectories")
             or (raw.get("solver_diagnostic") or {}).get("failed_trajectories") or [])
    paths = deepcopy(paths)
    paths = [path for path in paths if path.get('synthetic') is not True]
    diagnostic = raw.get("solver_diagnostic") or {}
    for path in paths:
        if path.get('first_invalid_waypoint') is None:
            invalid = next((i for i, ok in enumerate(path.get('waypoint_validity') or []) if ok is False), None)
            if invalid is None:
                invalid = next((i for i, ok in zip(path.get('checked_waypoint_indices') or [],
                    path.get('checked_validity') or []) if ok is False), None)
            if invalid is not None:
                path['first_invalid_waypoint'] = invalid
        if (path.get('first_invalid_waypoint') is not None
                and path['first_invalid_waypoint'] == diagnostic.get('first_invalid_waypoint')
                and path.get('trajectory_index', 0) == diagnostic.get('trajectory_index', 0)):
            path.setdefault('collision', diagnostic.get('collision_check') or {})
        if path.get('positions_rad') == raw.get('positions_rad') and raw.get('tcp_path_world_m'):
            path.setdefault('tcp_path_world_m', raw['tcp_path_world_m'])
    if not paths and raw.get("positions_rad"):
        check = raw.get("collision_verification") or {}
        paths = [dict(trajectory_index=0, positions_rad=raw["positions_rad"],
                      first_invalid_waypoint=check.get("first_invalid_index"),
                      collision=check.get("collision_diagnostic") or {},
                      tcp_path_world_m=raw.get("tcp_path_world_m") or [],
                      check_scope=check.get("source", "returned_path"))]
    for path in paths:
        # 插值轨迹的 dt 不适用于优化器的稀疏结点；只给同一条返回路径补时间。
        if ("times_s" not in path and path.get("positions_rad") == raw.get("positions_rad")
                and isinstance(raw.get("interpolation_dt_s"), (int, float))):
            dt = raw["interpolation_dt_s"]
            if dt > 0:
                path["times_s"] = [i * dt for i in range(len(path.get("positions_rad", [])))]
    return paths


def path_failure_location(raw, path):
    """定位首个无效点或路径形状拒绝点，保留原始采样索引。"""
    import numpy as np
    q = path.get('positions_rad') or []
    index = path.get('first_invalid_waypoint')
    if isinstance(index, int) and 0 <= index < len(q):
        check = path.get('collision') or {}
        reasons = [text for key, text in (('scene_collision', '发生场景碰撞'),
            ('self_collision', '发生自碰撞'), ('joint_limit_violation', '关节越限')) if check.get(key) is True]
        return index, '，'.join(reasons) or '未通过关节配置约束检查'
    if raw.get('status') == 'pivot_path_rejected':
        tcp = np.asarray(path.get('tcp_path_world_m') or [], dtype=float)
        metrics = raw.get('pivot_path_metrics') or {}
        if tcp.shape == (len(q), 3) and len(q):
            start = (raw.get('target_kinematics') or {}).get('start_tcp_pose_world')
            origin = np.asarray(start)[:3, 3] if start is not None else tcp[0]
            excursions = np.linalg.norm(tcp-origin, axis=1)
            lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))]
            for i in range(len(q)):
                limit = metrics.get('max_excursion_allowed_m')
                if limit is not None and excursions[i] > limit:
                    return i, f'原位旋转TCP偏移 {excursions[i]*1000:.3f} mm，超过上限 {limit*1000:.3f} mm'
                limit = metrics.get('max_path_length_allowed_m')
                if limit is not None and lengths[i] > limit:
                    return i, f'原位旋转累计路程 {lengths[i]*1000:.3f} mm，超过上限 {limit*1000:.3f} mm'
            if not metrics:
                return int(np.argmax(excursions)), '原位旋转TCP路径偏移超限'
        if q:
            return len(q)-1, '原位旋转终点位置或姿态误差超限'
    return None, None
