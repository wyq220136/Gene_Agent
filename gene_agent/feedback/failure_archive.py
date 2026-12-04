"""失败索引、仿真兼容摘要与历史 JSON 只读适配；不重新求解或连接设备。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from gene_agent.feedback.failure_contract import (
    CONTRACT, canonical_phase, compatible_failure, mapping, normalize_error, raw_motion_result,
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                                   default=lambda v: v.tolist()) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_reference(root, reference):
    """只跟随本 run 内的引用；不读取归档里任意绝对路径。"""
    if not reference:
        return None
    root = Path(root).resolve()
    text, _, fragment = str(reference).partition("#")
    path = (root / text).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    value = read_json(path)
    try:
        for token in fragment.strip("/").split("/") if fragment.strip("/") else ():
            token = token.replace("~1", "/").replace("~0", "~")
            value = value[int(token)] if isinstance(value, list) else value[token]
    except (KeyError, ValueError, IndexError, TypeError):
        return None
    return value


def _failure_nodes(value, pointer="", phase=None, request=None, terminal=False):
    if isinstance(value, dict):
        phase = value.get("phase_id") or value.get("stage_id") or value.get("failure_stage") or value.get("name") or value.get("phase") or value.get("stage") or phase
        request = value.get("request") or request
        if value.get("planning_role") == "branch_probe":
            terminal = False
        if value.get("success") is False and (value.get("failure_category") or
                (mapping(value.get("failure")).get("kind") and value.get("backend"))):
            yield value, pointer, phase, request, terminal
            return
        if value.get("success") is False and value.get("failure_type"):
            yield value, pointer, phase, request, terminal
            return
        if value.get("failure_category") and (value.get("planning_success") is False or value.get("execution_success") is False):
            yield {**value, "success": False}, pointer, phase, request, terminal
        for key, item in value.items():
            if key in {"seeds", "ik_diagnostic", "solver_diagnostic", "failure_evidence", "diagnostic",
                       "raw_failure", "summary", "simulation_attachments"}:
                continue
            child_terminal = terminal and key not in {"attempts", "candidate_screen", "preflight", "candidates"}
            yield from _failure_nodes(item, f"{pointer}/{key}", phase, request, child_terminal)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _failure_nodes(item, f"{pointer}/{index}", phase, request, terminal)


def terminal_report(root):
    for name in ("task_result.json", "entry_result.json", "summary.json", "pick_result.json", "result.json"):
        value = read_json(Path(root) / name)
        if value:
            return value, name
    return {}, None


def _stop(report):
    failure = mapping(report.get("first_failure")) or mapping(report.get("failure"))
    if report.get("status") in {"validated_prefix", "planned", "partial"} and failure.get("code") == "not_executed":
        return {}, None
    return failure, canonical_phase(failure.get("phase_id") or failure.get("stage"))


def collect_failures(root, *, environment="unknown", report=None, use_index=True):
    """两边原生结果读成同一结构；不会改写历史 run。"""
    root = Path(root).resolve()
    indexed = read_json(root / "failure_index.json") if use_index else {}
    if indexed.get("contract") == CONTRACT:
        return indexed["errors"]
    errors = {}
    has_request_index = (root / "request_failures.jsonl").is_file() or any((root / "failure_reports").glob("*.json"))
    if (root / "request_failures.jsonl").is_file():
        with (root / "request_failures.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    errors[row["error_id"]] = row
                except (ValueError, KeyError):
                    continue
    for path in sorted((root / "failure_reports").glob("*.json")):
        row = read_json(path)
        if row.get("contract") == CONTRACT:
            errors[row["error_id"]] = row
    if report is None:
        report, _ = terminal_report(root)
    failure, stop_phase = _stop(report)
    stopped = report.get("status") in {"failed", "unknown", "interrupted"} or bool(failure)
    # 新记录已有轻量请求索引；其余扫描只补门宏及直接阶段文件。
    names = {"plan.json", "result.json", "report.json", "selection.json", "candidate_selection.json"}
    for path in sorted(root.rglob("*.json")):
        relative = path.relative_to(root)
        if any(part in {"initial_scene", "scene", "source_scene", "video", "failure_reports", "motion_requests"}
               for part in relative.parts):
            continue
        if path.name not in names and "stages" not in relative.parts and "motion_results" not in relative.parts:
            continue
        if has_request_index and "motion_results" in relative.parts:
            # 请求索引已经覆盖公共 MotionResult，避免扫描大批重复诊断。
            continue
        saved = read_json(path)
        # 门宏 result.json 是同次 raw plan 的阶段包装，不重复登记成另一个失败。
        if path.name == "result.json" and saved.get("phase_id"):
            plan = read_json(path.with_name("plan.json"))
            if plan.get("success") is False and plan.get("failure_category"):
                continue
        for raw, pointer, phase, request, _ in _failure_nodes(saved):
            if phase is None:
                phase = path.stem if "stages" in relative.parts else saved.get("phase_id")
            # 门宏 plan.json 的 phase/请求保存在相邻 result.json。
            sibling = read_json(path.with_name("result.json")) if path.name == "plan.json" else {}
            phase = phase or sibling.get("phase_id")
            if sibling.get("planning_role") == "branch_probe":
                is_terminal = False
            else:
                is_terminal = bool(stopped and stop_phase and canonical_phase(phase, str(relative)) == stop_phase)
            if not request and sibling:
                request = {"request_id": sibling.get("phase_id"), "operation": "plan",
                           "start": {"joint_names": sibling.get("start_joint_names"),
                                     "positions_rad": sibling.get("start_joint_positions_rad")},
                           "target": {"matrix": sibling.get("effective_tcp_pose_world")},
                           "scene": {"snapshot_sha256": sibling.get("stage_collision_snapshot_sha256")}}
            ref = relative.as_posix() + ("#" + pointer if pointer else "")
            row = normalize_error(raw, request=request, phase=phase, source_ref=ref,
                                  environment=environment, terminal=is_terminal,
                                  step_id=failure.get("step_id"))
            if row:
                errors.setdefault(row["error_id"], row)
    for row in errors.values():
        if stopped and stop_phase and row["phase"] == stop_phase:
            row["terminal"] = True
    return list(errors.values())


def primary_error(errors, report):
    failure, phase = _stop(report)
    if not failure:
        return None
    request_id = failure.get("request_id")
    candidates = [e for e in errors if e.get("request_id") == request_id] if request_id else []
    if not candidates and phase:
        candidates = [e for e in errors if e.get("phase") == phase and e.get("terminal")]
    if not candidates:
        # 只跟随明确报告引用，不把早先候选淘汰当成本次执行异常。
        refs = [failure.get(k) for k in ("report_ref", "result_ref", "plan_ref") if failure.get(k)]
        candidates = [e for e in errors if any(str(e.get("source_ref", "")).startswith(str(ref)) for ref in refs)]
    if candidates:
        # 同阶段可能同时存在包装结果和原始结果，优先保留诊断证据最完整的一项。
        return max(candidates, key=lambda e: (
            bool(e.get("reason_code")), e.get("summary", {}).get("ik_seed_count") is not None,
            bool(e.get("failure_detail")), bool(e.get("request_sha256"))))
    return normalize_error({"first_failure": failure, "exception": report.get("exception")},
                           phase=failure.get("phase_id") or failure.get("stage"),
                           source_ref=failure.get("report_ref"), environment="realworld", terminal=True,
                           step_id=failure.get("step_id"), execution_status="unknown")


class FailureArchive:
    """所有失败请求保留轻量索引；完整诊断仍按原终态策略保存。"""
    def __init__(self, root):
        self.root = Path(root)
        self.seen = set()

    def record(self, request, result, *, source_ref=None, request_ref=None, full=False):
        row = normalize_error(result, request=request, source_ref=source_ref,
                              request_ref=request_ref, environment="realworld")
        if row is None:
            return None
        identifier = row["error_id"]
        self.root.mkdir(parents=True, exist_ok=True)
        if identifier not in self.seen:
            if row["source_ref"] is None:
                row["source_ref"] = "request_failures.jsonl#error_id=" + identifier
            with (self.root / "request_failures.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            self.seen.add(identifier)
        if full:
            reference = f"failure_reports/{identifier}.json"
            row["visualization"]["viser_ref"] = "visualizations/viser/index.jsonl"
            write_json(self.root / reference, row)
            return reference
        return "request_failures.jsonl#error_id=" + identifier

    def finish(self, report=None, *, exception=None):
        report = report or terminal_report(self.root)[0]
        if exception and not (report.get("first_failure") or report.get("failure")) and report.get("success") is not True:
            report = {**report, "status": "failed", "exception": exception,
                      "first_failure": {"code": "stage_exception", "message": exception.get("error")}}
        errors = collect_failures(self.root, environment="realworld", report=report, use_index=False)
        primary = primary_error(errors, report)
        if primary:
            primary["terminal"] = True
            if primary["error_id"] not in {e["error_id"] for e in errors}:
                errors.append(primary)
        visual_request = {
            "entrypoint": "tools/viewers/view_realworld_scene.py",
            "argv": ["--run", str(self.root.resolve())], "read_only": True,
            "source": "saved_state_reconstruction", "capture_directory": "visualizations/viser",
            "requested_views": ["overview", "target_and_tcp", "gripper_side", "collision_evidence"],
            "status": "viewer_required" if errors else "not_required",
            "claim": "补充保存状态的几何图，不是现场拍摄或实际运动证据",
        }
        for row in errors:
            row["visualization"].update(viser_ref="visualizations/viser/index.jsonl")
        payload = {"schema_version": 1, "contract": CONTRACT, "environment": "realworld",
                   "primary_error_id": primary["error_id"] if primary else None, "errors": errors,
                   "counts": {"request_failures": len(errors), "terminal_failures": sum(e["terminal"] for e in errors)},
                   "visualization": visual_request, "auxiliary_errors": [exception] if exception else []}
        payload["counts_scope"] = "有 request_sha256 时按请求身份去重；旧记录可能是多个源报告，不是独立失败轮次数。"
        write_json(self.root / "failure_index.json", payload)
        # 保留旧 task_result/first_failure；标准 summary 与仿真使用同一入口。
        scope = report.get("requested_scope", report.get("subtask", "all"))
        physical_success = report.get("task_success")
        if report.get("execute") is not True:
            physical_success = None
        summary = {
            "schema_version": 1, "task": "microwave_task1", "status": report.get("status", "unknown"),
            "source_format": "realworld_with_saved_motion_evidence", "evidence_mode": "realworld_execution" if report.get("execute") else "realworld_planning_or_preflight",
            "environment": "realworld", "execute": report.get("execute"),
            "requested_scope": scope, "task_success": physical_success, "goal_success": physical_success,
            "operation_success": report.get("success"), "planner_backend": "curobo",
            "steps": report.get("steps", []), "subtasks": report.get("subtasks", {}),
            "failure_subtask": mapping(report.get("first_failure")).get("step_id"),
            "failure": compatible_failure(primary), "legacy_first_failure": report.get("first_failure"),
            "failure_index_ref": "failure_index.json", "raw_report_ref": terminal_report(self.root)[1],
            "auxiliary_errors": payload["auxiliary_errors"],
        }
        write_json(self.root / "summary.json", summary)
        return payload


def compare_failures(real_root, simulation_root):
    """同类、同阶段优先；没有出现过就是 not_observed，不伪造一一复现。"""
    real_errors = collect_failures(real_root, environment="realworld")
    simulation_root = Path(simulation_root)
    runs = [simulation_root] if any((simulation_root / n).exists() for n in ("summary.json", "task_result.json")) else sorted(p for p in simulation_root.iterdir() if p.is_dir() and any((p / n).exists() for n in ("summary.json", "task_result.json")))
    simulated = [(str(run), error) for run in runs for error in collect_failures(run, environment="simulation")]
    gaps = []
    for run in runs:
        for path in run.rglob("handle_route_selection/selection.json"):
            selection = read_json(path)
            for index, attempt in enumerate(selection.get("attempts", [])):
                if attempt.get("keypoint_ik_success") is False:
                    gaps.append({"run": str(run), "source_ref": str(path.relative_to(run)) + f"#/attempts/{index}",
                                 "scope": "handle_pull", "candidate_id": attempt.get("candidate_id"),
                                 "recorded_fact": "keypoint_ik_success=false",
                                 "missing_fields": ["per-keypoint phase", "raw failure_category", "raw status", "request target"],
                                 "claim": "只记录多个关键点的聚合失败，不能猜测具体失败点或错误码"})
    matches = []
    for error in real_errors:
        same_phase = [(root, row) for root, row in simulated if row["comparison_key"] == error["comparison_key"] and row["phase"] == error["phase"]]
        rows = same_phase
        relevant_gaps = [g for g in gaps if error.get("failure_owner") == "curobo_ik"
                         and str(error.get("phase", "")).startswith(g["scope"] + "/")]
        matches.append({"real_error_id": error["error_id"], "code": error["code"], "phase": error["phase"],
                        "status": "matched_failure_class" if rows else "insufficient_simulation_evidence" if relevant_gaps else "not_observed",
                        "simulation_evidence_gap_count": len(relevant_gaps),
                        "matches": [{"run": root, "error_id": row["error_id"], "source_ref": row["source_ref"],
                                     "terminal": row["terminal"], "reason_code": row["reason_code"],
                                     "same_reason_code": row["reason_code"] == error["reason_code"]}
                                    for root, row in rows],
                        "claim": "错误类别与阶段对应；不单凭错误码断言两边物理原因相同或目标已复现"})
    return {"schema_version": 1, "contract": CONTRACT, "real_root": str(Path(real_root).resolve()),
            "simulation_root": str(simulation_root.resolve()), "comparisons": matches,
            "simulation_evidence_gaps": gaps}
