"""跨环境同类失败归一、终态边界和无硬件副作用。"""
import json
from pathlib import Path

import numpy as np
import pytest

from gene_agent.feedback.failure_archive import FailureArchive, collect_failures, compare_failures, read_reference
from gene_agent.feedback.failure_contract import normalize_error
from gene_agent.motion.model import (JointState, MotionFailure, MotionFailureKind, MotionOperation,
                                    MotionRequest, MotionResult, PlanningSceneRef, PoseTarget)


def request(phase="handle_pull/02_grasp"):
    return MotionRequest(phase, MotionOperation.PLAN, "right", JointState(("q",), (0.,)),
                         PoseTarget("world_tcp", np.eye(4)), PlanningSceneRef(0, "scene1", "offline"))


def ik_failure():
    return {"success": False, "failure_category": "goal_ik_no_solution", "status": "IK_FAIL",
            "message": "bounded search did not converge", "failure_detail": {
                "reason_code": "goal_pose_not_converged", "stage": "goal_ik", "evidence_strength": "finite_search"},
            "ik_diagnostic": {"seed_count": 16, "successful_seed_count": 0, "selected_seed_index": 0,
                "seeds": [{"index": 0, "joint_positions_rad": [.1], "position_error_m": .02,
                           "rotation_error_rad": .1, "success": False}]}}


@pytest.mark.parametrize("category", [kind.value for kind in MotionFailureKind])
def test_raw_simulation_and_real_motion_result_have_the_same_contract(category):
    raw = {**ik_failure(), "failure_category": category}
    req = request()
    real = MotionResult(req.request_id, req.operation, False, "curobo", req.planner_mode, .1,
                        failure=MotionFailure(category, raw["message"], backend_status=raw["status"], details=raw))
    sim_error = normalize_error(raw, request=req, phase="handle_pull/02_grasp", environment="simulation")
    real_error = normalize_error(real, request=req, phase="handle_pull/02_grasp", environment="realworld")
    assert sim_error.keys() == real_error.keys()
    for field in ("code", "failure_category", "reason_code", "failure_owner", "phase", "evidence_strength",
                  "comparison_key", "summary", "failure_detail", "target_world_tcp", "start_joint_positions_rad"):
        assert sim_error[field] == real_error[field], field
    assert sim_error["environment"] != real_error["environment"]


def test_finite_ik_failure_and_failed_seed_collision_do_not_prove_unreachable_goal():
    raw = ik_failure()
    raw["ik_diagnostic"]["collision_check"] = {"scene_collision": True}
    report = normalize_error(raw, request=request())
    assert report["code"] == "goal_ik_no_solution"
    assert report["failure_owner"] == "curobo_ik"
    assert report["evidence_strength"] == "finite_search"
    assert report["reason_code"] == "goal_pose_not_converged"


def test_later_execution_failure_does_not_become_earlier_candidate_ik_failure(tmp_path):
    archive = FailureArchive(tmp_path)
    req = request("a:final_ik")
    failed = MotionResult(req.request_id, req.operation, False, "curobo", req.planner_mode, .1,
                          failure=MotionFailure(MotionFailureKind.GOAL_IK_NO_SOLUTION, "candidate rejected"))
    archive.record(req, failed)
    report = {"execute": True, "status": "failed", "task_success": False, "first_failure": {
        "code": "endpoint_tracking_error", "stage": "lift", "message": "actual endpoint failed"}}
    index = archive.finish(report)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["failure"]["code"] == "endpoint_tracking_error"
    assert summary["failure"]["failure_owner"] == "execution"
    assert len(index["errors"]) == 2
    assert not next(e for e in index["errors"] if e["code"] == "goal_ik_no_solution")["terminal"]
    assert report["first_failure"]["code"] == "endpoint_tracking_error"


def test_wrapper_uses_referenced_macro_failure_and_summary_is_simulation_compatible(tmp_path):
    directory = tmp_path / "open_door_first/handle_pull/macro_plans/pull/02"
    directory.mkdir(parents=True)
    (directory / "plan.json").write_text(json.dumps(ik_failure()))
    (directory / "result.json").write_text(json.dumps({"success": False, "phase_id": "handle_pull/02_grasp",
        "failure_category": "goal_ik_no_solution",
        "planning_role": "execution", "effective_tcp_pose_world": np.eye(4).tolist(),
        "start_joint_names": ["q"], "start_joint_positions_rad": [0.]}))
    report = {"status": "failed", "execute": True, "first_failure": {
        "code": "door_planning_failed", "phase_id": "handle_pull/02_grasp", "step_id": "open_door_first"}}
    FailureArchive(tmp_path).finish(report)
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["failure"]["code"] == "goal_ik_no_solution"
    assert saved["failure"]["stage"] == "handle_pull/grasp"
    assert saved["failure"]["report_ref"].endswith("plan.json")
    index = json.loads((tmp_path / "failure_index.json").read_text())
    assert len(index["errors"]) == 1
    assert saved["legacy_first_failure"]["code"] == "door_planning_failed"
    assert saved["task_success"] is None  # 没有实测终态，不能凭 execute=True 填 False/True。


def test_auxiliary_render_error_does_not_replace_ik_failure(tmp_path):
    req = request()
    archive = FailureArchive(tmp_path)
    archive.record(req, MotionResult(req.request_id, req.operation, False, "curobo", req.planner_mode, .1,
        failure=MotionFailure("goal_ik_no_solution", "IK failed")))
    index = archive.finish({"status": "failed", "first_failure": {
        "code": "goal_ik_no_solution", "phase_id": req.request_id}},
        exception={"error": "EGL export failed", "type": "RuntimeError"})
    primary = next(e for e in index["errors"] if e["error_id"] == index["primary_error_id"])
    assert primary["code"] == "goal_ik_no_solution"
    assert index["auxiliary_errors"][0]["error"] == "EGL export failed"


def test_cuda_oom_is_infrastructure_and_missing_evidence_stays_unknown():
    error = normalize_error({"first_failure": {"code": "stage_exception", "message": "CUDA out of memory"}})
    assert error["code"] == "backend_error" and error["failure_owner"] == "infrastructure"
    unknown = normalize_error({"first_failure": {"code": "stage_exception", "message": "something failed"}})
    assert unknown["failure_owner"] is None
    assert unknown["evidence_strength"] == "insufficient_evidence"


def test_expected_preflight_stop_is_not_a_failed_task(tmp_path):
    index = FailureArchive(tmp_path).finish({"status": "validated_prefix", "execute": False,
        "first_failure": {"code": "not_executed", "message": "preflight only"}})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert index["primary_error_id"] is None and summary["failure"] is None
    assert summary["task_success"] is None


def test_real_summary_cannot_be_loaded_as_mujoco_actual_execution(tmp_path):
    from gene_agent.feedback.microwave_actual_run import is_microwave_actual_run
    FailureArchive(tmp_path).finish({"status": "failed", "first_failure": {
        "code": "stage_exception", "message": "no SDK samples"}})
    assert not is_microwave_actual_run(tmp_path)


def test_compare_reads_simulation_without_mutating_it_and_finds_nonterminal_ik(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    real.mkdir();sim.mkdir()
    req = request()
    archive = FailureArchive(real)
    raw = ik_failure()
    archive.record(req, MotionResult(req.request_id, req.operation, False, "curobo", req.planner_mode, .1,
        failure=MotionFailure("goal_ik_no_solution", raw["message"], backend_status=raw["status"], details=raw)))
    archive.finish({"status": "failed", "first_failure": {"code": "goal_ik_no_solution", "phase_id": req.request_id}})
    (sim / "summary.json").write_text(json.dumps({"status": "completed", "goal_success": True}))
    folder = sim / "open_first/stages";folder.mkdir(parents=True)
    saved = {"name": "handle_pull/02_grasp", "candidate_selection": {"attempts": [{
        "request": req.to_dict(), "result": raw}]}}
    source = folder / "handle_pull_02_grasp.json";source.write_text(json.dumps(saved))
    before = {str(p): p.read_bytes() for p in sim.rglob("*.json")}
    result = compare_failures(real, sim)
    assert result["comparisons"][0]["status"] == "matched_failure_class"
    assert result["comparisons"][0]["matches"][0]["terminal"] is False
    assert before == {str(p): p.read_bytes() for p in sim.rglob("*.json")}
    assert read_reference(sim, "../../outside.json") is None


def test_aggregate_simulation_boolean_is_an_evidence_gap_not_invented_ik_reason(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    real.mkdir();sim.mkdir()
    FailureArchive(real).finish({"status": "failed", "first_failure": {
        "code": "goal_ik_no_solution", "phase_id": "handle_pull/02_grasp"}})
    (sim / "summary.json").write_text(json.dumps({"status": "completed", "goal_success": True}))
    folder = sim / "open_first/planning/handle_route_selection";folder.mkdir(parents=True)
    (folder / "selection.json").write_text(json.dumps({"success": True, "attempts": [
        {"candidate_id": "a", "keypoint_ik_success": False}]}))
    result = compare_failures(real, sim)
    assert result["comparisons"][0]["status"] == "insufficient_simulation_evidence"
    assert result["comparisons"][0]["matches"] == []
    assert result["simulation_evidence_gaps"][0]["recorded_fact"] == "keypoint_ik_success=false"


def test_simulation_execution_contact_and_real_contact_share_category_without_becoming_planner_error(tmp_path):
    sim = {"success": False, "failure_type": "unexpected_precontact_door_contact"}
    real = {"first_failure": {"code": "forbidden_contact", "message": "unexpected physical contact"}}
    a = normalize_error(sim, phase="push_open/00_pre_contact", environment="simulation")
    b = normalize_error(real, phase="push_open/00_pre_contact", environment="realworld")
    assert a["code"] == b["code"] == "forbidden_contact"
    assert a["failure_owner"] == b["failure_owner"] == "execution"
    assert a["execution_status"] == "unknown"  # 没有记录执行完成程度就不补写。
    folder = tmp_path / "open_first/stages";folder.mkdir(parents=True)
    (folder / "push_open_00_pre_contact.json").write_text(json.dumps({
        "stage_id": "push_open/00_pre_contact", "execution": sim}))
    errors = collect_failures(tmp_path, environment="simulation")
    assert len(errors) == 1 and errors[0]["phase"] == "push_open/pre_contact"
    assert errors[0]["code"] == "forbidden_contact"
