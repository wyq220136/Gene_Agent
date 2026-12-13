"""完整前瞻、回溯、跨宏轨迹复用；fake 只验证接线，不代表可达性。"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gene_agent.motion.model import (
    MotionFailure, MotionFailureKind, MotionResult, JointTrajectory, MotionOperation,
)
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.realworld.microwave import insert_lookahead as look
from gene_agent.realworld.microwave import macro_planning as macro
from gene_agent.realworld.microwave.plan_only_world import PlanOnlyWorld
from test_microwave_plan_only import observed_scene, stage_for


@pytest.mark.parametrize("lift_failures,insert_passed", [
    ((), (1,)), ((0,), (1,)), ((1,), (0, 2)), ((), (2,)),
    ((0, 1), (2,)), ((0, 1, 2), ()), ((), ()),
    ((), None), ((0,), None),
])
def test_lift_search_stops_at_first_complete_branch(
        observed_scene, tmp_path, monkeypatch, lift_failures, insert_passed):
    from gene_agent.realworld.microwave.pick_planning import _observed_case
    from gene_agent.tasks.policies.microwave_task.planning import bowl_lift_screen as screen
    case, _ = _observed_case(observed_scene, tmp_path / "case", generate_candidates=False)
    world = PlanOnlyWorld(observed_scene, tmp_path / "world", max_start_error_rad=.02)
    approach = stage_for(world).result
    calls = []
    results = []
    events = []
    class Adapter:
        def __init__(self, *a, **kw): pass
        def plan(self, request):
            index = len(calls)
            calls.append(request)
            events.append(("lift", index))
            endpoint = replace(approach.goal_state, positions_rad=tuple(
                q + .001 * (index + 1) for q in approach.goal_state.positions_rad))
            result = replace(approach, request_id=request.request_id, operation=request.operation,
                goal_state=endpoint,
                trajectory=JointTrajectory(request.start.joint_names, (0., .1),
                    (request.start.positions_rad, endpoint.positions_rad)))
            if index in lift_failures:
                result = replace(result, success=False, goal_state=None, trajectory=None,
                    failure=MotionFailure(MotionFailureKind.GOAL_IK_NO_SOLUTION, "测试 lift 失败"))
            results.append(result)
            return result
    monkeypatch.setattr(screen, "CuroboPlannerAdapter", Adapter)
    candidates = [world.tcp().copy() for _ in range(3)]
    monkeypatch.setattr(screen, "make_bowl_lift_candidates", lambda *a: candidates)
    lease = SimpleNamespace(planner=object(), to_dict=lambda: {})
    pool = SimpleNamespace(acquire=lambda *a, **kw: lease)
    downstream = []
    def check(*args):
        index = calls.index(args[1])
        saved_lifts = json.loads((tmp_path / "lift/lift_screen.json").read_text())
        assert saved_lifts["passed_indices"] == [i for i in range(index + 1) if i not in lift_failures]
        assert len(saved_lifts["attempts"]) == index + 1
        assert saved_lifts["attempts"][index]["result"] == results[index].to_dict()
        events.append(("insert", index))
        # insert 必须消费这一条 lift 的原请求、原轨迹及其各自终点。
        assert args[1] is calls[index]
        assert args[2] is results[index]
        downstream.append(args[2])
        return {"success": index in insert_passed,
                "insert_lookahead_ref": f"accepted_{index}.json"}
    report = screen.screen_bowl_lift(case, SimpleNamespace(candidate_id="b", closing_width_m=.007),
        approach, fk=lambda _: world.tcp(), distance_m=.1, base_position_world=[0, 0, 0],
        attachment_profile=json.loads((Path(__file__).resolve().parents[2] /
            "data/task_1/skills/skill_profiles.json").read_text(encoding="utf-8"))["pick_bowl_attachment_proxy"],
        pool=pool, seed=123, output=tmp_path / "lift",
        downstream_check=check if insert_passed is not None else None)
    passing = [i for i in range(3) if i not in lift_failures
               and (insert_passed is None or i in insert_passed)]
    selected = passing[0] if passing else None
    checked_count = selected + 1 if selected is not None else 3
    lift_passed = [i for i in range(checked_count) if i not in lift_failures]
    expected_events = []
    for i in range(checked_count):
        expected_events.append(("lift", i))
        if insert_passed is not None and i in lift_passed:
            expected_events.append(("insert", i))
    assert events == expected_events
    assert len(calls) == report["candidates_checked"] == checked_count
    assert len(downstream) == (len(lift_passed) if insert_passed is not None else 0)
    assert report["success"] is (selected is not None)
    assert report["selected_index"] == selected
    evidence = json.loads(Path(report["evidence_ref"]).read_text())
    assert evidence["lift_passed_indices"] == lift_passed
    if insert_passed is not None:
        assert evidence["insert_passed_indices"] == ([selected] if selected is not None else [])
    else:
        assert "insert_passed_indices" not in evidence
    assert len(evidence["attempts"]) == checked_count
    saved_lifts = json.loads((tmp_path / "lift/lift_screen.json").read_text())
    assert saved_lifts["passed_indices"] == lift_passed
    assert saved_lifts["attempts"] == evidence["attempts"]
    assert report["execution_must_reobserve_and_replan"] is (insert_passed is None)
    if selected is not None:
        assert report["selected_lift"]["result"] == results[selected].to_dict()
        if insert_passed is not None:
            assert report["selected_lift"]["downstream"]["insert_lookahead_ref"] == f"accepted_{selected}.json"
    else:
        assert report["selected_lift"] is None


def test_downstream_failure_uses_existing_pregrasp_then_grasp_backtracking():
    from gene_agent.knowledge.grasp.model import GraspProposal
    from gene_agent.motion.model import JointState, PlanningSceneRef
    from gene_agent.skills import GraspSkill, GraspSettings, SkillContext
    class Planner:
        def fk(self, state): return np.eye(4)
        def make(self, request):
            return MotionResult(request.request_id, request.operation, True, "fake",
                "development", 0., goal_state=request.start,
                trajectory=None if request.operation == MotionOperation.IK else
                    JointTrajectory(("j",), (0., 1.), ((0.,), (0.,))))
        def evaluate_candidates(self, requests): return tuple(map(self.make, requests))
        def plan(self, request): return self.make(request)
    proposals = [GraspProposal(n, "ring", "rim", np.eye(4), .007, {}) for n in ("a", "b")]
    checked = []
    def downstream(proposal, pre, approach):
        checked.append(proposal.candidate_id)
        return {"success": proposal.candidate_id == "b", "insert_lookahead_ref": "b.json"}
    targets = lambda final, distance: (final, final)
    plan = GraspSkill().plan(Planner(), proposals,
        SkillContext("right", JointState(("j",), (0.,)), PlanningSceneRef(0, "s", "s"), "bowl"),
        GraspSettings(candidate_selection="legacy_ik", pregrasp_search="first_valid_prefix"),
        pregrasp_target_generator=targets, candidate_postcheck=downstream)
    assert plan.selected_candidate_id == "b"
    assert len(checked) > 2
    assert checked[:-1] == ["a"] * (len(checked)-1)
    assert checked[-1] == "b"


def test_pick_reused_lift_writes_execution_record_without_selection_file(observed_scene, tmp_path, monkeypatch):
    from gene_agent.realworld.microwave import pick
    world = PlanOnlyWorld(observed_scene, tmp_path / "world", max_start_error_rad=.02)
    scene = world.scene()
    stage = replace(stage_for(world, offset=0.), name="lift")
    selection = {"selected_candidate_id": "b"}
    def grasp(**kwargs):
        return {"grasp_success": True, "selection": selection,
                "selection_ref": str(tmp_path/"not_written.json"),
                "stages": [{"observed_after": {"source_frame_number": 1}}]}
    def lift(current, selected, *args, **kwargs):
        assert selected is selection
        return {"macro_plan_reused": True, "success": True, "lift_stage": stage,
                "attached_collision_snapshot_sha256": stage.request.scene.snapshot_sha256}
    def flow(report, *, perform, **kwargs):
        assert perform("establish_hold")["success"]
        perform("lift")
        return SimpleNamespace(success=False)
    monkeypatch.setattr(pick, "run_observed_bowl_grasp", grasp)
    monkeypatch.setattr(pick, "_run_observed_pick_flow", flow)
    monkeypatch.setattr(pick, "prepare_observed_bowl_attachment", lambda *a, **kw: {
        "snapshot": scene["snapshot"]})
    monkeypatch.setattr(pick, "plan_observed_bowl_lift", lift)
    runtime = SimpleNamespace(run_motion_stage=lambda stage, execute: {"success": not execute})
    report = pick.run_observed_bowl_pick(observe_collision_scene=lambda: scene,
        make_runtime=lambda _: runtime, planner_pool=object(), output_dir=tmp_path/"execution",
        execute=False, max_bowl_translation_m=.02, max_bowl_rotation_rad=.3,
        max_start_error_rad=.02, max_gripper_width_error_m=.005)
    assert report["status"] == "validated_prefix", report.get("first_failure")
    path = Path(report["lift_plan_ref"])
    assert path == tmp_path/"execution/lift/lift_plan.json"
    assert json.loads(path.read_text())["lift_stage"]["result"]["trajectory"] == stage.result.trajectory.to_dict()


def test_snapshot_binding_fails_closed_on_missing_or_mismatched_source(tmp_path):
    path = tmp_path/"collision_snapshot.json"
    stage = {"name": "retreat_lift", "request": {"scene": {"snapshot_sha256": "selected"}}, "details": {}}
    with pytest.raises(FileNotFoundError):
        look.bind_snapshot_refs(path, [stage])
    path.write_text(json.dumps({"snapshot_sha256": "another_candidate"}))
    with pytest.raises(ValueError, match="retreat_lift"):
        look.bind_snapshot_refs(path, [stage])
    assert not stage["details"]


def test_rejected_candidate_does_not_overwrite_macro_cache():
    @macro.approved_plan
    def plan(name, branch): return {"branch": branch}
    active = macro.MacroPlans()
    token = macro._ACTIVE.set(active)
    try:
        plan("insert", "selected")
        with macro.candidate_planning_scope():
            assert plan("insert", "rejected")["branch"] == "rejected"
        active.mode = "consume"
        assert plan("insert", "unused")["branch"] == "selected"
    finally:
        macro._ACTIVE.reset(token)


def test_insert_macro_receives_pick_selected_bundle(observed_scene, tmp_path, monkeypatch):
    from gene_agent.realworld.microwave.plan_only import TaskPreview
    previous = {"insert_lookahead_ref": "selected_from_pick.json"}
    def preview(self, spec, folder):
        assert self.pick_report["insert_lookahead_ref"] == previous["insert_lookahead_ref"]
    monkeypatch.setattr(TaskPreview, "plan_insert", preview)
    macro._plan_skill("insert", observed_scene, {"output_dir": tmp_path,
        "planner_pool": object(), "pick_report": previous}, macro.MacroPlans())


@pytest.mark.parametrize("deviation", ["start", "width", "bowl", "environment"])
def test_execution_state_deviation_stops_without_planning(observed_scene, tmp_path,
                                                          monkeypatch, deviation):
    world = PlanOnlyWorld(observed_scene, tmp_path / "w", max_start_error_rad=.02)
    scene = world.scene()
    stage = stage_for(world)
    stage.details.update(exact_screened_plan=True, screened_anchor=look.stage_anchor(scene))
    look.validate_retained_stage(scene, stage)
    bad = deepcopy(scene)
    p = bad["provenance"]
    if deviation == "start": p["joint_positions_by_group_rad"]["right"][0] += .1
    if deviation == "width": p["gripper_widths_m"]["right"] += .02
    if deviation == "bowl": p["aligned_object_poses_world"]["Bowl/Bowl_0"][0][3] += .1
    if deviation == "environment": p["scene_config_sha256"] = "changed"
    with pytest.raises(ValueError, match="停止"):
        look.validate_retained_stage(bad, stage)


def test_new_observation_export_path_does_not_change_robot_identity(observed_scene, tmp_path):
    previous = look.stage_anchor(observed_scene)
    current = deepcopy(observed_scene)
    exported = tmp_path / "new_observation_robot.xml"
    exported.write_bytes(Path(current["robot_metadata"]["xml_path"]).read_bytes())
    current["robot_metadata"]["xml_path"] = str(exported)
    assert look.stage_anchor(current) == previous
    exported.write_bytes(exported.read_bytes() + b"<!-- changed model -->")
    assert look.stage_anchor(current)["robot_metadata_sha256"] != previous["robot_metadata_sha256"]


def test_selected_pregrasp_reuse_failure_never_falls_back_to_planner(
        observed_scene, tmp_path, monkeypatch):
    from gene_agent.realworld.microwave import pick_planning as pick, planning_reuse
    world = PlanOnlyWorld(observed_scene, tmp_path / "w", max_start_error_rad=.02)
    stage = stage_for(world)
    monkeypatch.setattr(pick, "_original_request", lambda *a: stage.request)
    monkeypatch.setattr(pick, "_check_anchor", lambda *a, **k: (.04, {}))
    monkeypatch.setattr(pick, "build_observed_bowl_grasp_stage_snapshots",
                        lambda *a, **k: (observed_scene["snapshot"], observed_scene["snapshot"]))
    monkeypatch.setattr(pick, "_planning_reuse_identity", lambda *a: "unchanged")
    monkeypatch.setattr(pick, "prepare_plan_only_context", lambda *a, **k: {
        "start": stage.request.start, "scene": stage.request.scene,
        "planner": SimpleNamespace(plan=lambda *a: pytest.fail("二次规划"))})
    monkeypatch.setattr(planning_reuse, "reuse_selected_motion",
                        lambda *a, **k: (None, {}, "collision_geometry_changed"))
    with pytest.raises(ValueError, match="不二次规划"):
        pick.plan_observed_bowl_motion_stage(observed_scene, {"exact_screened_plan": True},
            stage_name="pregrasp", planner_pool=object(), output_dir=tmp_path / "reuse",
            max_bowl_translation_m=.02, max_bowl_rotation_rad=.35,
            max_gripper_width_error_m=.005)


def test_accepted_bundle_keeps_all_original_trajectories_and_reuses_prefix(
        observed_scene, tmp_path, monkeypatch):
    from gene_agent.realworld.microwave import insert_planning as ins
    from gene_agent.realworld.microwave.pick_planning import _observed_case
    from gene_agent.realworld.microwave.strategy_planning import predicted_scene
    from gene_agent.realworld.microwave.prediction import report_basis, assumption_check
    case, _ = _observed_case(observed_scene, tmp_path / "case", generate_candidates=False)
    world = PlanOnlyWorld(observed_scene, tmp_path / "w", max_start_error_rad=.02)
    stage = stage_for(world, offset=0.)
    stages = {n: replace(stage, name=n) for n in
              ("preplace", "insert", "retreat_lift", "retreat_1", "retreat_2")}
    # fake 终点不移动关节，真实导出与 FK/松爪状态交接仍照常运行。
    initial_targets = {"insert_depth_offset_microwave_y_m": .02,
        "retreat_rotation_tcp_local_xyz_deg": [0., 0., 0.],
        "screened_retreat_stages": {n: stages[n].to_dict() for n in
                                   ("retreat_lift", "retreat_1", "retreat_2")}}
    prefix = {"success": True, "targets": initial_targets, "held_turn_stage": None,
              "preplace_stage": stages["preplace"], "insert_stage": stages["insert"]}
    monkeypatch.setattr(ins, "plan_observed_bowl_insert_prefix", lambda *a, **k: prefix)
    monkeypatch.setattr(look, "bind_snapshot_refs", lambda *a: None)
    options = {"microwave_frame_alignment": {"accepted_for_planning": True}}
    check = look.make_insert_check(observed_scene, case, options, object())
    pose = world.pose("bowl")
    report = check(SimpleNamespace(candidate_id="b"), stage.request, stage.result,
                   case.data, world.tcp(), pose, tmp_path / "lookahead")
    bundle = json.loads(Path(report["insert_lookahead_ref"]).read_text())
    assert bundle["lift_stage"]["result"]["trajectory"] == stage.result.trajectory.to_dict()
    for n in ("preplace", "insert"):
        assert bundle["prefix"][n+"_stage"]["result"]["trajectory"] == stages[n].result.trajectory.to_dict()
    for n, row in bundle["prefix"]["targets"]["screened_retreat_stages"].items():
        assert row["result"]["trajectory"] == stages[n].result.trajectory.to_dict()
        assert row["details"]["exact_screened_plan"]
    monkeypatch.setattr(ins, "build_observed_bowl_insert_targets", lambda *a, **k: {})
    monkeypatch.setattr(look, "validate_retained_stage", lambda *a, **k: None)
    # 选中后仅反序列化，传入无 planner 能力的对象也能交接。
    reused = look.reuse_insert_prefix(observed_scene, report,
        microwave_frame_alignment=options["microwave_frame_alignment"], current_hold_check={},
        output=tmp_path / "reuse", insert_depth_offset_m=.02, retreat_rotation_local_deg=(0., 0., 0.))
    assert reused["trajectory_reused"] and reused["planning_wall_s"] == 0.
    assert reused["insert_stage"].result.trajectory.to_dict() == stages["insert"].result.trajectory.to_dict()
    with pytest.raises(ValueError, match="不能二次规划"):
        look.reuse_insert_prefix(observed_scene, report,
            microwave_frame_alignment=options["microwave_frame_alignment"], current_hold_check={},
            output=tmp_path / "bad", insert_depth_offset_m=.03, retreat_rotation_local_deg=(0., 0., 0.))


@pytest.mark.parametrize("archive", [True, False])
def test_full_screen_handoff_replays_every_stage_without_solver(
        observed_scene, tmp_path, monkeypatch, archive):
    from gene_agent.motion.model import JointState, MotionRequest, PlanningSceneRef, PoseTarget
    from gene_agent.realworld.microwave import insert_planning as ins, strategy_planning as strategy
    from gene_agent.realworld.microwave.pick_planning import _observed_case
    world = PlanOnlyWorld(observed_scene, tmp_path / "world", max_start_error_rad=.02)
    world.event("close", width=.007, attach=True)
    scene = world.scene()
    case, _ = _observed_case(scene, tmp_path / "case", generate_candidates=False)
    lift = stage_for(world, offset=0.)
    lift_path = tmp_path / "screen/collision/collision_snapshot.json"
    lift_path.parent.mkdir(parents=True)
    lift_path.write_text(json.dumps(scene["snapshot"]))
    # 同级旧分支中断留下的损坏文件不能影响选中分支。
    stale = tmp_path / "screen/other/insert/collision_snapshot.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{")
    if not archive:
        monkeypatch.setattr(look, "save_optional_json", lambda *a, **kw: None)
        original_read = Path.read_text
        def read(path, *args, **kwargs):
            if path.name == "collision_snapshot.json":
                pytest.fail("本轮筛选和运动回放不能回读快照归档")
            return original_read(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", read)
    calls = []
    def fake_plan(scene, name, target, **kwargs):
        calls.append(name)
        start = kwargs.get("start") or JointState(tuple(world.names),
            tuple(scene["provenance"]["joint_positions_by_group_rad"]["right"]))
        request = MotionRequest(name, MotionOperation.PLAN, "right", start,
            PoseTarget("world_tcp", target), PlanningSceneRef(0,
                scene["snapshot"]["snapshot_sha256"], scene["snapshot"]["scope"]))
        result = MotionResult(name, request.operation, True, "curobo", "cuda_graph_benchmark", 0.,
            goal_state=start, trajectory=JointTrajectory(start.joint_names, (0., .1),
                                                        (start.positions_rad, start.positions_rad)))
        return {"success": True, "stage": SkillStage(name, "planned", request.target, request, result)}
    monkeypatch.setattr(strategy, "plan_stage", fake_plan)
    monkeypatch.setattr(strategy, "check_release_start", lambda *a, **kw: {"valid": True})
    options = {"microwave_frame_alignment": {"accepted_for_planning": True,
        "source": "fixture", "T_scene_asset_profile": np.eye(4).tolist()}}
    check = look.make_insert_check(scene, case, options, object())
    accepted = check(SimpleNamespace(candidate_id="b"), lift.request, lift.result,
        case.data, world.tcp(), world.pose("bowl"), tmp_path / "screen/insert_0")
    assert accepted["success"]
    original_calls = list(calls)
    monkeypatch.setattr(strategy, "plan_stage", lambda *a, **k: pytest.fail("二次规划"))
    ref = Path(accepted["insert_lookahead_ref"])
    assert ref.is_file() == archive
    if archive:
        # 仅保留路径，覆盖跨进程读取历史归档。
        accepted.pop("insert_lookahead")
    else:
        accepted.pop("insert_lookahead_ref")
    bundle = look.selected_insert_plan(accepted)
    targets = bundle["prefix"]["targets"]
    idx = targets["selected_candidate_index"]
    folder = ref.parent / "insert/sequence_screen" / f"candidate_{idx:03d}" / "release_clearance"
    assert json.loads((folder/"start_check.json").read_text())["valid"]
    assert json.loads((ref.parent/"insert/insert_plan.json").read_text())["success"]
    assert Path(bundle["lift_stage"]["details"]["screened_collision_snapshot_ref"]) == lift_path
    for row in targets["screened_retreat_stages"].values():
        assert Path(row["details"]["screened_collision_snapshot_ref"]) == folder / "collision_snapshot.json"
    for row in targets["screened_held_stages"].values():
        assert Path(row["details"]["screened_collision_snapshot_ref"]) == ref.parent / "insert/attachment/collision/collision_snapshot.json"
    lift = look.retained_stage(bundle["lift_stage"])
    look.validate_retained_stage(world.scene(), lift)
    world.motion("lift", lift)
    report = {**world.hold_report("b"), "grasp": world.hold_report("b"), **accepted}
    prefix = ins.plan_observed_bowl_insert_prefix(world.scene(), report,
        planner_pool=object(), output_dir=tmp_path / "consume", **options)
    for name in ("held_turn", "preplace", "insert"):
        stage = prefix.get(name+"_stage")
        if stage:
            look.validate_retained_stage(world.scene(), stage)
            world.motion(name, stage)
    maximum = world.robot["grippers"]["right"]["width_range_m"][1]
    from gene_agent.realworld.devices.grippers.realman.adapter import bounded_opening_width
    world.event("release", width=bounded_opening_width(maximum, maximum), attach=False)
    release = world.release_report()
    for name in ("retreat_lift", "retreat_1", "retreat_2"):
        planned = ins.plan_observed_bowl_detached_retreat_stage(world.scene(), prefix["targets"],
            release, stage_name=name, planner_pool=object(), output_dir=tmp_path / name,
            max_microwave_translation_m=.025, max_microwave_rotation_rad=.25,
            max_bowl_translation_m=.02, max_bowl_rotation_rad=.35, **options)
        world.motion(name, planned["stage"])
    assert calls == original_calls
    assert calls[-3:] == ["retreat_lift", "retreat_1", "retreat_2"]
