"""仿真/真机共用的错误读取契约；只整理证据，不调用规划器或硬件。

粗分类沿用 MotionFailureKind，细分类沿用 failure_detail.reason_code。
同时接受仿真 raw cuRobo JSON 和真机公共 MotionResult，不用异常文字猜碰撞。
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import re

from gene_agent.motion.model import MotionFailureKind

SCHEMA_VERSION = 1
CONTRACT = "gene_agent.sim_real_failure.v1"
MOTION_CODES = {kind.value for kind in MotionFailureKind}
ALIASES = {"ik_pose_not_converged": "goal_ik_no_solution",
           "ik_constraint_rejected": "goal_ik_no_solution", "solver_rejected": "path_not_found",
           "motion_execution_failed": "execution_failed", "robot_execution_failed": "execution_failed",
           "unexpected_precontact_door_contact": "forbidden_contact", "forbidden_door_contact": "forbidden_contact",
           "forbidden_target_contact": "forbidden_contact"}
COMMON_SUMMARY_FIELDS = (
    "kind", "conclusion", "raw_category", "raw_status", "raw_message", "detailed_reason_code",
    "start_state_valid", "ik_seed_count", "ik_success_count", "local_candidate_count",
    "local_candidate_success_count", "best_position_error_m", "best_rotation_error_rad",
    "scene_collision", "self_collision", "joint_limit_violation", "world_disabled_still_failed",
    "collision_evidence_source", "colliding_obstacles", "collision_groups",
)
_INFRA_TYPES = {"OutOfMemoryError", "CudaOutOfMemoryError", "FileNotFoundError",
                "ModuleNotFoundError", "ImportError"}
_EXECUTION_CODES = {"endpoint_tracking_error", "execution_timeout", "stale_plan", "stale_state",
                    "unexpected_precontact_door_contact", "forbidden_contact", "execution_failed",
                    "robot_execution_failed", "sdk_error", "joint_tracking_error"}


def mapping(value):
    return value if isinstance(value, Mapping) else {}


def raw_motion_result(value):
    """保留原始 category/status/detail；公共 MotionResult 转成仿真原生读取形式。"""
    value = value.to_dict() if hasattr(value, "to_dict") else value
    value = mapping(value)
    from gene_agent.feedback.failure_location import failed_motion_stage
    stage = failed_motion_stage(value)
    if stage is not None:
        return raw_motion_result(stage["result"])
    failure = mapping(value.get("failure"))
    if failure.get("kind") and (value.get("backend") or "metrics" in value):
        details = mapping(failure.get("details"))
        return {**mapping(value.get("metrics")), **details,
                "success": value.get("success"),
                "failure_category": details.get("failure_category") or failure["kind"],
                "status": failure.get("backend_status"), "message": failure.get("summary")}
    return dict(value)


def canonical_phase(phase, source_ref=""):
    """移除序号和候选身份；保留 Skill 范围，避免把不同动作的 grasp 混在一起。"""
    text = str(phase or "").replace("\\", "/")
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    for skill in ("handle_pull", "push_open", "push_close"):
        if text.startswith(skill + "_"):
            text = skill + "/" + text[len(skill) + 1:]
    text = re.sub(r"(^|/)\d+_", r"\1", text)
    text = re.sub(r"pregrasp_ik_\d+$", "pregrasp_ik", text)
    text = {"final_ik": "final_grasp_ik", "grasp_selection": "candidate_selection"}.get(text, text)
    source = str(source_ref).replace("\\", "/")
    if "/" not in text:
        for skill in ("handle_pull", "push_open", "push_close"):
            if skill in source:
                return f"{skill}/{text}"
    return text or None


def task_context(phase, source_ref="", step_id=None):
    """固定七阶段图；重复开关门只有在 step 已知时分配阶段号。"""
    source = str(source_ref).replace("\\", "/")
    steps = {
        "open_first": ("open_door_first", 1, "open_door"),
        "open_door_first": ("open_door_first", 1, "open_door"),
        "close_first": ("close_door_first", 3, "close_door"),
        "close_door_first": ("close_door_first", 3, "close_door"),
        "open_second": ("open_door_second", 5, "open_door"),
        "open_door_second": ("open_door_second", 5, "open_door"),
        "close_second": ("close_door_second", 7, "close_door"),
        "close_door_second": ("close_door_second", 7, "close_door"),
        "pick_bowl": ("pick_bowl", 2, "load_bowl"), "pick_insert": (None, 2, "load_bowl"),
        "insert_bowl": ("insert_bowl", 2, "load_bowl"),
        "rotate_knob": ("rotate_knob", 4, "rotate_knob"),
        "extract_bowl": ("extract_bowl", 6, "unload_bowl"),
        "extract_grasp": ("extract_bowl", 6, "unload_bowl"),
        "extract_retreat": ("extract_bowl", 6, "unload_bowl"),
        "place_bowl_on_table": ("place_bowl_on_table", 6, "unload_bowl"),
        "table_place": ("place_bowl_on_table", 6, "unload_bowl"),
    }
    # Task 过渡不冒充下一阶段。
    if any(t in source or t in str(phase) for t in ("before_knob", "before_reopen", "handle_to_push", "task/")):
        return {"step_id": step_id, "task_stage_id": None, "task_stage": "task_transition"}
    keys = [step_id] + source.split("/")
    for key in keys:
        if key in steps:
            step, number, stage = steps[key]
            return {"step_id": step_id or step, "task_stage_id": number, "task_stage": stage}
    return {"step_id": step_id, "task_stage_id": None, "task_stage": None}


def normalize_error(result, *, request=None, phase=None, source_ref=None, result_ref=None,
                    request_ref=None, environment="unknown", terminal=False, step_id=None,
                    execution_status=None, snapshot=None):
    """产生固定 JSON；相同底层失败不随 raw / MotionResult 包装改变分类。"""
    original = result.to_dict() if hasattr(result, "to_dict") else deepcopy(dict(result))
    if original.get("success") is True:
        return None
    raw = raw_motion_result(original)
    legacy = mapping(original.get("first_failure")) or mapping(original.get("failure"))
    category = raw.get("failure_category") or raw.get("failure_type") or legacy.get("code") or legacy.get("kind")
    if category is None and raw.get("code"):
        category = raw["code"]
    if category is None:
        return None
    code = ALIASES.get(str(category), str(category))
    detail = mapping(raw.get("failure_detail"))
    if str(category) == "collision_postcheck_rejected":
        code = ("goal_collision" if detail.get("stage") == "goal_ik" else
                "path_collision" if detail.get("first_invalid_waypoint") is not None else "constraint_violation")
    reason = detail.get("reason_code")
    evidence = mapping(raw.get("failure_evidence"))
    exception = mapping(original.get("exception"))
    error_type = exception.get("type") or raw.get("error_type")
    # 仅识别明确的基础设施异常，不由普通的 'failed'/'collision' 字样推断。
    message = raw.get("message") or legacy.get("message") or legacy.get("summary")
    typed_resource = error_type in _INFRA_TYPES or any(token in str(message or "") for token in (
        "CUDA out of memory", "torch.OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED"))
    if typed_resource:
        code, owner = "backend_error", "infrastructure"
    elif code == "start_collision":
        owner = "collision_postcheck"
    elif code in {"goal_ik_no_solution", "goal_collision"}:
        owner = "collision_postcheck" if str(category) == "collision_postcheck_rejected" else "curobo_ik"
    elif code in {"path_not_found", "path_collision", "constraint_violation", "timeout"}:
        owner = "collision_postcheck" if str(category) == "collision_postcheck_rejected" else "curobo_trajectory"
    elif code in {"backend_error", "invalid_request"}:
        owner = "target_generation" if code == "invalid_request" else "infrastructure"
    elif code in _EXECUTION_CODES:
        owner = "execution"
    elif code in {"invalid_pad_contact", "grasp_not_confirmed", "angle_not_stable", "physical_goal_failed",
                  "placement_failed", "hold_failed", "release_failed", "object_tilt_exceeded"}:
        owner = "task_postcondition"
    else:
        owner = None
    request = request.to_dict() if hasattr(request, "to_dict") else dict(request or {})
    native_phase = phase or original.get("phase_id") or original.get("name") or request.get("request_id") or original.get("request_id")
    normalized_phase = canonical_phase(native_phase, source_ref or "")
    context = task_context(normalized_phase, source_ref or "", step_id)
    summary, auxiliary = {}, []
    if code in MOTION_CODES:
        try:
            from gene_agent.feedback.motion_diagnostics import summarize_motion_failure
            summary = summarize_motion_failure({**raw, "failure_category": code}, snapshot).to_dict()
        except Exception as error:
            auxiliary.append({"scope": "summary", "error": f"{type(error).__name__}: {error}"})
    common = {k: summary.get(k) for k in COMMON_SUMMARY_FIELDS}
    # 额外真机运动学证据不改变公共字段的定义。
    extras = {k: v for k, v in summary.items() if k not in COMMON_SUMMARY_FIELDS}
    strength = detail.get("evidence_strength") or evidence.get("evidence_strength") or summary.get("evidence_strength")
    ik = mapping(raw.get("ik_diagnostic")) or mapping(mapping(evidence.get("goal")).get("ik"))
    if not strength:
        strength = "finite_search" if code == "goal_ik_no_solution" and ik.get("seed_count") is not None else "solver_result" if code in MOTION_CODES else "insufficient_evidence"
    if execution_status is None:
        execution_status = "not_executed" if code in MOTION_CODES else "unknown"
    target = mapping(request.get("target")).get("matrix") or original.get("effective_tcp_pose_world") or evidence.get("target")
    start = mapping(request.get("start"))
    reference = source_ref or result_ref
    request_sha = hashlib.sha256(json.dumps(request, sort_keys=True, default=str).encode()).hexdigest() if request else None
    identity = {"request_id": request.get("request_id") or original.get("request_id"),
                "phase": normalized_phase, "code": code, "source_ref": reference,
                "snapshot": mapping(request.get("scene")).get("snapshot_sha256")}
    if request_sha:
        identity.update(source_ref=None, request_sha256=request_sha)
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return {
        "schema_version": SCHEMA_VERSION, "contract": CONTRACT, "error_id": identifier,
        "code": code, "failure_category": code, "reason_code": reason, "failure_owner": owner,
        "evidence_strength": strength, "summary": common, "environment_details": extras,
        "task": "microwave_task1", "canonical_stage_map": "docs/01-task-skills.svg", **context,
        "phase": normalized_phase, "native_phase": native_phase, "environment": environment,
        "terminal": bool(terminal), "execution_status": execution_status,
        "request_id": identity["request_id"], "operation": request.get("operation") or original.get("operation"),
        "request_sha256": request_sha,
        "group": request.get("group"), "request": request or None,
        "request_format": ("motion_request" if {"request_id", "operation", "group", "start", "target", "scene", "planner_mode"} <= request.keys()
                           else "saved_phase_context" if request else "not_recorded"),
        "target_world_tcp": target, "start_joint_names": start.get("joint_names") or original.get("start_joint_names"),
        "start_joint_positions_rad": start.get("positions_rad") or original.get("start_joint_positions_rad"),
        "snapshot_sha256": identity["snapshot"],
        "source_ref": reference, "result_ref": result_ref or source_ref, "request_ref": request_ref,
        "traceback_ref": legacy.get("traceback_ref") or original.get("traceback_ref"),
        "raw_failure": {"failure_category": category, "status": raw.get("status"), "message": message},
        "failure_detail": dict(detail), "auxiliary_errors": auxiliary,
        "comparison_key": f"{owner or 'unknown'}:{code}",
        "visualization": {"source": "saved_state_reconstruction",
                          "actual_camera_required": owner in {"execution", "task_postcondition"},
                          "claim": "目标/候选/碰撞代理重绘不证明实际运动或接触", "viser_ref": None},
    }


def compatible_failure(error):
    """与仿真 summary.failure 相同的字段和粗码；外层异常单独保留。"""
    if error is None:
        return None
    return {"code": error["code"], "message": error["summary"].get("conclusion") or error["raw_failure"].get("message"),
            "stage": error["phase"], "report_ref": error["source_ref"], "traceback_ref": error.get("traceback_ref"),
            "request_id": error["request_id"], "reason_code": error["reason_code"],
            "failure_owner": error["failure_owner"], "error_id": error["error_id"]}
