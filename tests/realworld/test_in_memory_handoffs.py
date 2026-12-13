"""中间归档缺失/写入失败时，真实执行仍消费原内存契约；不连接设备。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gene_agent.motion.model import (
    JointState, JointTrajectory, MotionOperation, MotionRequest, MotionResult,
    PlanningSceneRef, PoseTarget,
)
from gene_agent.skills.library.door.sequence import DoorPhase
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.realworld.microwave import door, door_macro, door_push_chain, door_wrap
from gene_agent.realworld.microwave import macro_planning, pick
from gene_agent.visualization.realworld_macro import ViserMacroApproval
from test_door_macro_approval import scene as door_scene
from test_microwave_plan_only import observed_scene, stage_for


def planned_stage(name="handle_pull/pull_17", start=0., end=.1):
    names = ("j1", "j2")
    target = PoseTarget("world_tcp", np.eye(4))
    request = MotionRequest(name, MotionOperation.PLAN, "right",
        JointState(names, (start, start)), target, PlanningSceneRef(0, "same", "saved"))
    result = MotionResult(name, request.operation, True, "curobo", request.planner_mode, .1,
        goal_state=JointState(names, (end, end)),
        trajectory=JointTrajectory(names, (0., 1.), ((start, start), (end, end))))
    return SkillStage(name, "planned", target, request, result)


def fail_archive(monkeypatch, names):
    original = Path.write_text
    def write(path, *args, **kwargs):
        if path.name in names:
            raise OSError("injected archive failure")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "write_text", write)


def test_real_door_execution_uses_inline_contract_when_stage_file_does_not_exist(tmp_path, monkeypatch):
    scene = door_scene()
    phase = DoorPhase("handle_pull/pull_17", "handle_pull", "pull_17",
        np.eye(4), .5, .02, "plan", "door_contact")
    targets = {"skill_id": "handle_pull", "phases": (phase,),
        "collision_snapshot_sha256": "same", "target_anchor": {
            "microwave_pose_world": np.eye(4).tolist(), "scene_config_sha256": "asset",
            "active_group": "right", "world_frame": "world"}}
    stage = planned_stage()
    planned = {"success": True, "skill_stage": stage.to_dict(),
        "skill_stage_ref": str(tmp_path/"missing_stage.json"),
        "stage_collision_snapshot_sha256": "same"}
    monkeypatch.setattr(door, "build_observed_door_skill_targets", lambda *a, **k: targets)
    monkeypatch.setattr(door_macro, "plan_door_macro", lambda *a, **k: {
        "success": True, "macro": "pull", "targets": targets, "plans": {phase.phase_id: planned},
        "samples": [], "selection": {}})
    def observe(): return scene
    observe.approve_macro = lambda *a: True
    executed = []
    def execute(actual, **kwargs):
        executed.append(actual.result.trajectory.to_dict())
        return {"success": True, "status": "executed", "source_format": "realworld_motion_stage",
            "measured_end": stage.result.goal_state.to_dict()}
    result = door.run_observed_door_skill(skill_id="handle_pull",
        observe_collision_scene=observe, make_runtime=lambda _: SimpleNamespace(run_motion_stage=execute),
        planner_pool=object(), output_dir=tmp_path/"run", config_path="unused", execute=True,
        max_microwave_translation_m=.03, max_microwave_rotation_rad=.3,
        max_start_error_rad=.02, max_gripper_width_error_m=.005, max_door_angle_error_rad=.1)
    assert result["success"], result.get("first_failure")
    assert executed == [stage.result.trajectory.to_dict()]
    assert not Path(planned["skill_stage_ref"]).exists()


def test_continuous_push_keeps_original_segments_despite_missing_stage_archives(tmp_path, monkeypatch):
    phases = tuple(DoorPhase(f"push_open/push_{i}", "push_open", f"push_{i}",
        np.eye(4), .5+i*.1, .02, "plan", "door_contact") for i in (1, 2))
    stages = [planned_stage(p.phase_id, (i-1)*.1, i*.1) for i, p in enumerate(phases, 1)]
    macro = {"success": True, "targets": {"phases": phases}, "plans": {
        p.phase_id: {"success": True, "skill_stage": s.to_dict(),
            "skill_stage_ref": str(tmp_path/f"missing_{i}.json")}
        for i, (p, s) in enumerate(zip(phases, stages))}}
    fail_archive(monkeypatch, {"continuous_push_stage.json"})
    report, actual = door_push_chain.prepare_push_chain({}, macro["targets"], 0,
        planner_pool=object(), output_dir=tmp_path, preplanned=macro)
    assert report["success"]
    assert actual.result.trajectory.positions_rad == ((0., 0.), (.1, .1), (.2, .2))
    assert not Path(report["continuous_stage_ref"]).exists()


def test_wrap_execution_reuses_selected_stage_object_without_any_stage_file(tmp_path):
    stage = planned_stage("wrap")
    selected = {"success": True, "steps": [{"phase": SimpleNamespace(phase_id="wrap"),
        "stage": stage, "plan": {"success": True, "stage_collision_snapshot_sha256": "same"}}]}
    executed = []
    def execute(actual, **kwargs):
        assert actual is stage
        executed.append(actual)
        return {"success": True}
    _, report = door_wrap.execute_push_open_wrap({}, {}, observe=lambda: {},
        make_runtime=lambda _: SimpleNamespace(run_motion_stage=execute), planner_pool=object(),
        output_dir=tmp_path, preplanned=selected)
    assert report["success"] and executed == [stage]


def test_pick_passes_selection_directly_to_lift_with_no_selection_file(tmp_path, monkeypatch):
    selection = {"candidate": "selected"}
    grasp = {"grasp_success": True, "selection": selection,
        "selection_ref": str(tmp_path/"missing_selection.json"),
        "stages": [{"observed_after": {"source_frame_number": 1}}]}
    monkeypatch.setattr(pick, "run_observed_bowl_grasp", lambda **k: grasp)
    monkeypatch.setattr(pick, "prepare_observed_bowl_attachment", lambda *a, **k: {
        "snapshot": {"snapshot_sha256": "attached"}})
    stage = planned_stage("lift")
    calls = []
    def lift(scene, actual, *a, **k):
        assert actual is selection
        calls.append("lift")
        return {"success": True, "lift_stage": stage, "attached_collision_snapshot_sha256": "attached"}
    monkeypatch.setattr(pick, "plan_observed_bowl_lift", lift)
    def flow(report, *, perform, **kwargs):
        assert perform("establish_hold")["success"]
        assert perform("lift")["success"]
        return SimpleNamespace(success=True)
    monkeypatch.setattr(pick, "_run_observed_pick_flow", flow)
    runtime = SimpleNamespace(run_motion_stage=lambda *a, **k: {
        "success": True, "measured_end": stage.result.goal_state.to_dict()})
    result = pick.run_observed_bowl_pick(observe_collision_scene=lambda: door_scene(),
        make_runtime=lambda _: runtime, planner_pool=object(), output_dir=tmp_path/"pick",
        execute=True, max_bowl_translation_m=.02, max_bowl_rotation_rad=.3,
        max_start_error_rad=.02, max_gripper_width_error_m=.005)
    assert result["first_failure"] is None and calls == ["lift"]
    assert not Path(grasp["selection_ref"]).exists()


@pytest.mark.parametrize("approved", [False, True])
def test_viser_approval_decision_does_not_depend_on_audit_write(tmp_path, monkeypatch, approved):
    viewer = ViserMacroApproval.__new__(ViserMacroApproval)
    viewer.output, viewer.sequence, viewer.approved_stages = tmp_path, 0, set()
    viewer._send = lambda *a, **k: None
    viewer._receive = lambda *a, **k: {"sequence": 1, "approved": approved}
    fail_archive(monkeypatch, {"001_pick.json"})
    assert viewer({"snapshot": {"snapshot_sha256": "same"}}, "pick",
                  [{"phase_id": "approach"}]) is approved
    assert viewer.approved_stages == ({"approach"} if approved else set())


@pytest.mark.parametrize("planning_failure", [False, True])
def test_macro_archive_failure_preserves_original_outcome(tmp_path, monkeypatch, planning_failure):
    def observe(): return {}
    observe.approve_macro = lambda *a: True
    def plan(*args):
        if planning_failure: raise RuntimeError("original_planning_error")
        return []
    monkeypatch.setattr(macro_planning, "_plan_skill", plan)
    fail_archive(monkeypatch, {"macro_failure.json", "execution_cache.json"})
    @macro_planning.approved_skill("pick")
    def run(*, observe_collision_scene, output_dir, execute):
        return {"success": True}
    result = run(observe_collision_scene=observe, output_dir=tmp_path, execute=True)
    assert result["success"] is not planning_failure
    if planning_failure:
        assert "original_planning_error" in result["first_failure"]["traceback"]
    else:
        assert result["macro_approval"]["approved"]


def test_insert_bundle_is_handed_off_even_when_accepted_plan_cannot_be_saved(
        observed_scene, tmp_path, monkeypatch):
    from dataclasses import replace
    from gene_agent.realworld.microwave import insert_lookahead as look, insert_planning
    from gene_agent.realworld.microwave.pick_planning import _observed_case
    from gene_agent.realworld.microwave.plan_only_world import PlanOnlyWorld

    case, _ = _observed_case(observed_scene, tmp_path/"case", generate_candidates=False)
    world = PlanOnlyWorld(observed_scene, tmp_path/"world", max_start_error_rad=.02)
    stage = stage_for(world, offset=0.)
    stages = {n: replace(stage, name=n) for n in
        ("preplace", "insert", "retreat_lift", "retreat_1", "retreat_2")}
    prefix = {"success": True, "held_turn_stage": None,
        "preplace_stage": stages["preplace"], "insert_stage": stages["insert"], "targets": {
            "insert_depth_offset_microwave_y_m": .02,
            "retreat_rotation_tcp_local_xyz_deg": [0., 0., 0.],
            "screened_retreat_stages": {n: stages[n].to_dict() for n in
                ("retreat_lift", "retreat_1", "retreat_2")}}}
    monkeypatch.setattr(insert_planning, "plan_observed_bowl_insert_prefix", lambda *a, **k: prefix)
    monkeypatch.setattr(look, "bind_snapshot_refs", lambda *a: None)
    fail_archive(monkeypatch, {"accepted_plan.json", "insert_plan.json"})
    alignment = {"accepted_for_planning": True}
    check = look.make_insert_check(observed_scene, case, {"microwave_frame_alignment": alignment}, object())
    report = check(SimpleNamespace(candidate_id="b"), stage.request, stage.result,
        case.data, world.tcp(), world.pose("bowl"), tmp_path/"lookahead")
    assert report["success"] and not Path(report["insert_lookahead_ref"]).exists()
    assert look.selected_insert_plan(report) is report["insert_lookahead"]
    assert report["insert_lookahead"]["lift_stage"]["result"]["trajectory"] == stage.result.trajectory.to_dict()
    monkeypatch.setattr(insert_planning, "build_observed_bowl_insert_targets", lambda *a, **k: {})
    monkeypatch.setattr(look, "validate_retained_stage", lambda *a: None)
    reused = look.reuse_insert_prefix(observed_scene, report, microwave_frame_alignment=alignment,
        current_hold_check={}, output=tmp_path/"reuse", insert_depth_offset_m=.02,
        retreat_rotation_local_deg=(0., 0., 0.))
    assert reused["trajectory_reused"]
    assert reused["insert_stage"].result.trajectory.to_dict() == stages["insert"].result.trajectory.to_dict()


@pytest.mark.parametrize("sdk_failure", [False, True])
def test_gripper_archive_failure_does_not_hide_command_result(tmp_path, monkeypatch, sdk_failure):
    from gene_agent.realworld.microwave.gripper_preparation import prepare_right_gripper
    calls = []
    class Gripper:
        max_width_m = .08
        def command_width_m(self, width, *, blocking):
            calls.append((width, blocking))
            if sdk_failure: raise RuntimeError("original_sdk_error")
    fail_archive(monkeypatch, {"right_gripper_preparation.json"})
    if sdk_failure:
        with pytest.raises(RuntimeError, match="original_sdk_error"):
            prepare_right_gripper(Gripper(), output_dir=tmp_path)
    else:
        assert prepare_right_gripper(Gripper(), output_dir=tmp_path)["status"] == "command_completed"
    assert calls == [(.064, True)]


def test_entry_keeps_original_sdk_error_when_both_error_logs_cannot_be_written(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from test_live_cli import _full_site_config
    from tools.run import run_microwave_task1_realworld as cli

    source, _ = _full_site_config(tmp_path)
    config = cli.load_site_config(source, subtask="pick_bowl", execute=True, no_knob=False)
    events = []
    class Gripper:
        max_width_m = .08
        def command_width_m(self, *a, **k):
            raise RuntimeError("original_sdk_error")
    @contextmanager
    def connect(ip, **kwargs):
        assert kwargs["group"] == "right"
        try:yield SimpleNamespace(robot=object(), gripper=Gripper())
        finally:events.append("connection_closed")
    monkeypatch.setattr("gene_agent.realworld.devices.arms.realman.connection.connect_realman", connect)
    fail_archive(monkeypatch, {"right_gripper_preparation.json", "entry_result.json"})
    with pytest.raises(RuntimeError, match="original_sdk_error"):
        cli.run_site(config, subtask="pick_bowl", output_dir=tmp_path/"run",
                     execute=True, record_video=False)
    assert events == ["connection_closed"]


@pytest.mark.parametrize("clearance", [0., .03])
def test_task_return_transition_never_reloads_new_stage_files(tmp_path, monkeypatch, clearance):
    from gene_agent.realworld.microwave import task
    config = tmp_path/"door.json"
    config.write_text('{"schema_version": 1}', encoding="utf-8")
    scene = door_scene()
    monkeypatch.setattr(task, "_home_tcp_pose", lambda *a: np.eye(4))
    monkeypatch.setattr(task, "_open_door_return_targets", lambda *a: (
        np.eye(4), np.eye(4), {"clearance_outward_m": clearance}))
    expected = []
    def plan(*args, phase_id, **kwargs):
        stage = planned_stage(phase_id)
        expected.append(stage.name)
        return {"success": True, "skill_stage": stage.to_dict(),
            "stage_collision_snapshot_sha256": "same",
            "skill_stage_ref": str(tmp_path/"missing_transition.json")}
    monkeypatch.setattr(task, "plan_observed_door_stage", plan)
    executed = []
    def execute(stage, **kwargs):
        executed.append(stage.name)
        return {"success": True, "status": "executed"}
    result = task.run_observed_door_return_default_tcp(observe_collision_scene=lambda: scene,
        make_runtime=lambda _: SimpleNamespace(run_motion_stage=execute), planner_pool=object(),
        output_dir=tmp_path/"transition", config_path=config, execute=True,
        max_start_error_rad=.02, max_gripper_width_error_m=.005, max_door_angle_error_rad=.1)
    assert result["success"], result.get("first_failure")
    assert executed == expected and len(executed) == (2 if clearance else 1)
    assert not (tmp_path/"missing_transition.json").exists()


def test_door_planner_returns_complete_contract_when_contract_archive_write_fails(tmp_path, monkeypatch):
    import hashlib
    from gene_agent.realworld.microwave import door_planning
    config = tmp_path/"door.json"
    config.write_text('{"schema_version": 1}', encoding="utf-8")
    stage = planned_stage()
    phase = DoorPhase(stage.name, "handle_pull", "pull_17", np.eye(4), .5, .02, "plan", "door_contact")
    targets = {"skill_id": "handle_pull", "phases": (phase,),
        "collision_snapshot_sha256": "same", "config_path": str(config),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "fixed_orientation_phase_ids": (phase.phase_id,)}
    monkeypatch.setattr(door_planning, "export_observed_door_stage_scene", lambda scene, *a, **k: scene)
    monkeypatch.setattr(door_planning, "prepare_plan_only_context", lambda *a, **k: {
        "start": stage.request.start, "scene": stage.request.scene,
        "planner": SimpleNamespace(planner=object()), "planner_cache_hit": False,
        "planner_setup_duration_s": 0.})
    monkeypatch.setattr(door_planning, "plan_with_approximate_ik", lambda *a, **k: {
        "success": True, "status": "SUCCESS", "positions_rad": [[0., 0.], [.1, .1]],
        "interpolation_dt_s": 1.})
    fail_archive(monkeypatch, {"skill_stage.json", "plan.json", "result.json"})
    result = door_planning.plan_observed_door_stage(door_scene(), targets, phase_id=phase.phase_id,
        planner_pool=object(), output_dir=tmp_path/"planned")
    assert result["success"] and not Path(result["skill_stage_ref"]).exists()
    actual = door_planning.load_planned_door_skill_stage(result["skill_stage"])
    assert actual.result.trajectory.to_dict() == stage.result.trajectory.to_dict()


@pytest.mark.parametrize("distance", [0., .03])
def test_preview_returns_with_shared_clearance_and_no_archive(
        observed_scene, tmp_path, monkeypatch, distance):
    from gene_agent.realworld.microwave import plan_only, task
    world = plan_only.PlanOnlyWorld(observed_scene, tmp_path/"preview", max_start_error_rad=.03)
    conf = tmp_path/"door.json"
    conf.write_text('{"schema_version":1}')
    preview = plan_only.TaskPreview(world, object(), {"door": {"config_path": str(conf)}})
    calls = []
    home = np.eye(4)
    home[0, 3] = .41
    monkeypatch.setattr(task, "_open_door_return_targets", lambda *a: (
        np.eye(4), home, {"clearance_outward_m": distance}))

    def plan(scene, targets, **kw):
        phase, = targets["phases"]
        digest = scene["snapshot"]["snapshot_sha256"]
        assert digest == targets["collision_snapshot_sha256"]
        calls.append((phase.phase_id, phase.contact_policy, digest))
        if phase.phase_id == task._PHASE_ID:
            np.testing.assert_array_equal(phase.tcp_pose_world, home)
        return {"success": True, "skill_stage": stage_for(world).to_dict(),
                "stage_collision_snapshot_ref": world.collision_ref(digest)}

    monkeypatch.setattr(plan_only.door, "plan_observed_door_stage", plan)
    fail_archive(monkeypatch, {"collision_snapshot.json", "preview_plan_result.json"})
    with world.capture_snapshots():
        preview.plan_transition(SimpleNamespace(name="after_open_transition"), tmp_path/"return")
    assert calls[-1][:2] == (task._PHASE_ID, "avoid_door")
    assert len(calls) == (2 if distance else 1)
    if distance:
        assert calls[0][:2] == ("task/open_to_close/clearance_outward", "door_contact")
        assert calls[0][2] != calls[1][2]
    assert not list(world.output.rglob("collision_snapshot.json"))


def test_preview_refuses_wrong_collision_layer_without_reading_disk(observed_scene, tmp_path):
    from gene_agent.realworld.microwave.plan_only_world import PlanOnlyWorld
    world = PlanOnlyWorld(observed_scene, tmp_path/"preview", max_start_error_rad=.03)
    stage = stage_for(world)
    path = tmp_path/"unrelated.json"
    world._record_snapshot(path, "other")
    with pytest.raises(ValueError, match="碰撞显示层"):
        world.motion("mismatch", stage, collision_ref=path)
    assert not world.stages


def test_selection_archive_io_failure_preserves_selected_plan(tmp_path, monkeypatch):
    from gene_agent.feedback.curobo_log_policy import write_selection_report
    fail_archive(monkeypatch, {"selection.json.pending"})
    plan = {"selected_candidate_id": "a", "plan": {"stages": [planned_stage().to_dict()]}}
    assert write_selection_report(tmp_path/"selection.json", plan) is None
    assert not (tmp_path/"selection.json").exists()
    assert plan["plan"]["stages"][0]["result"]["success"]
