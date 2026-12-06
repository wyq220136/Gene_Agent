"""实体几何与完整链回归；无设备或GPU。"""
import numpy as np
import pytest
from test_strategy_alignment import scene
from gene_agent.realworld.microwave import door_planning as door
from gene_agent.realworld.microwave import knob_planning as knob
from gene_agent.realworld.microwave.knob_geometry import pad_contact_proposals
from gene_agent.realworld.microwave.strategy_planning import frozen_geometry, predicted_scene
import mujoco


def door_at(scene, deg, folder):
    frozen = frozen_geometry(scene)
    joint = frozen.model.joint("microwave_door_joint")
    frozen.data.qpos[joint.qposadr[0]] = np.deg2rad(deg)
    mujoco.mj_forward(frozen.model, frozen.data)
    result = predicted_scene(scene, frozen, folder)
    result["provenance"]["door_angle_rad"] = np.deg2rad(deg)
    return result


def test_pull_uses_current_door_angle_and_pad_candidates(scene, tmp_path):
    state = door_at(scene, 8., tmp_path / "partial")
    targets = door.build_observed_door_skill_targets(state, skill_id="handle_pull")
    k = targets["knowledge"]
    assert k.handle_pull_path.start_angle_rad == pytest.approx(np.deg2rad(8.))
    primary = next(p for p in targets["phases"] if p.name == "grasp")
    alternatives = list(door.handle_pull_alternatives(state, targets))
    assert alternatives
    for variant in alternatives:
        assert len(variant["phases"]) == len(targets["phases"])
        assert variant["knowledge"].handle_pull_path.start_angle_rad == pytest.approx(np.deg2rad(8.))
    assert any(not np.allclose(primary.tcp_pose_world, next(p for p in v["phases"]
               if p.name == "grasp").tcp_pose_world) for v in alternatives)


def test_knob_mesh_release_and_approved_plan_reuse(scene):
    frozen = frozen_geometry(scene)
    source = knob.build_observed_knob_targets(scene)
    choices = tuple(pad_contact_proposals(frozen.model, frozen.data, frozen.robot_metadata, "right",
                                          source["proposals"], source["settings"].open_width_m))
    assert choices
    for candidate in choices:
        assert 0 < candidate.closing_width_m < candidate.parameters["release_width_m"] <= .0792
        assert candidate.parameters["pad_span_m"] > 0
    cached = object()
    assert knob.plan_observed_knob_motion_stage(scene, {"complete_stage_plans": {"rotate_05": cached}},
        stage_name="rotate_05", planner_pool=None, output_dir=None, max_microwave_translation_m=.01,
        max_microwave_rotation_rad=.1, max_knob_angle_error_rad=.05) is cached


def test_late_knob_failure_restarts_from_original_open_state(scene, tmp_path, monkeypatch):
    monkeypatch.setattr(knob, "prepare_plan_only_context", lambda *a, **kw: {
        "planner": None, "scene": None, "start": None, "planner_cache_hit": False})
    monkeypatch.setattr(knob, "_select_legacy_grasp", lambda candidates, settings, **kw: (
        candidates[0], knob.RotateKnobSkill.pregrasp_candidates(candidates[0].tcp_pose_world,
        distance_m=settings.approach_distance_m)[0], [], len(candidates)))
    starts = []
    def screen(state, selection, **kw):
        starts.append(state["snapshot"]["snapshot_sha256"])
        if len(starts) == 1:
            return {}, {"stage": "retreat", "result": {"success": False}}
        return {"retreat": object()}, None
    monkeypatch.setattr(knob, "_plan_candidate_chain", screen)
    result = knob.select_observed_knob_grasp(scene, planner_pool=None, output_dir=tmp_path / "screen")
    assert result["success"] and result["selected_candidate_id"].startswith("pad_")
    assert starts == [scene["snapshot"]["snapshot_sha256"]] * 2
    assert result["complete_chain_attempts"][0]["failure"]["stage"] == "retreat"
    assert result["complete_chain_attempts"][1]["failure"] is None
    assert result["complete_stage_plans"]["retreat"] is not None

@pytest.mark.parametrize("angle, expected", [(8., ("handle_pull", "push_open")),
                                              (32., ("push_open",)), (89., ())])
def test_observed_open_routes(angle, expected):
    assert door.observed_door_sequence("open", np.deg2rad(angle),
        {"pull_angle_deg": 25., "push_angle_deg": 90.}, final_tolerance_rad=np.deg2rad(3)) == expected


@pytest.mark.parametrize("predicted", [False, True])
def test_open_measured_already_satisfied_without_motion(scene, tmp_path, predicted):
    from gene_agent.realworld.microwave.door import run_observed_door_subtask
    import json
    target_deg=json.loads(door._DEFAULT_CONFIG.read_text())["push_angle_deg"]
    actual = door_at(scene,target_deg,tmp_path/"satisfied_state")
    # 明确区分替身相机测量和FK预测；不能把预测开度当成真机成功。
    if not predicted:
        actual["provenance"]["state_source"] = "offline_camera_test_double"
        actual["provenance"]["perception_refresh"] = {
            "refreshed_object_ids":["Microwave/Microwave_0"], "estimated_object_ids":[]}
    source = actual["provenance"]
    result = run_observed_door_subtask(part="open", observe_collision_scene=lambda: actual,
        make_runtime=None, planner_pool=None, output_dir=tmp_path / "open", config_path=door._DEFAULT_CONFIG,
        execute=True, max_microwave_translation_m=.01, max_microwave_rotation_rad=.05, max_start_error_rad=.02,
        max_gripper_width_error_m=.003, max_door_angle_error_rad=np.deg2rad(3))
    assert not result["skills"]
    assert result["success"] is (not predicted), result
    assert result["status"] == ("unknown" if predicted else "already_satisfied"), result
    assert result["initial_postcondition"]["evidence"]["source_frame_number"] == source["source_frame_number"]

@pytest.mark.parametrize("mode", ["panel_top", "pad_top", "finite_top"])
def test_close_recovery_constructs_precontact_and_contact_from_scene(scene, tmp_path, mode):
    targets = door.build_observed_door_skill_targets(scene, skill_id="push_close")
    first = next(p for p in targets["phases"] if p.name == "pre_contact")
    alternatives = door.close_push_alternatives(scene, targets, failure={"failure_phase": first.phase_id})
    variant = next(v for v in alternatives if v["close_recovery"]["kind"] == mode)
    updated, facts = door.select_observed_door_phase_candidate(scene, variant,
        phase_id=first.phase_id, planner_pool=None, output_dir=tmp_path / mode)
    assert facts["source"] == "close_geometry_target"
    pre, contact = [p for p in updated["phases"] if p.name in {"pre_contact", "contact"}]
    assert np.linalg.norm(pre.tcp_pose_world[:3, 3] - contact.tcp_pose_world[:3, 3]) >= .009
    assert pre.contact_policy == "avoid_door"

def test_close_retreat_starts_at_current_tcp_and_preserves_configured_distance(scene):
    from gene_agent.realworld.scene import observed_tcp_pose
    from gene_agent.realworld.microwave.door_close_geometry import close_route_targets
    targets = door.build_observed_door_skill_targets(scene, skill_id="push_close")
    i = next(i for i, p in enumerate(targets["phases"]) if p.name == "retreat")
    u = close_route_targets(scene, targets, i, {"kind": "observed_normal"})[i]
    tcp = observed_tcp_pose(scene)
    expected = np.linalg.norm(targets["phases"][i].tcp_pose_world[:3, 3]
                              - targets["knowledge"].door_path.waypoints[-1].tcp_pose_world[:3, 3])
    np.testing.assert_allclose(u.tcp_pose_world[:3, :3], tcp[:3, :3])
    assert np.linalg.norm(u.tcp_pose_world[:3, 3] - tcp[:3, 3]) == pytest.approx(expected)


def test_knob_accepts_formal_trajectory_without_optional_goal(scene, tmp_path, monkeypatch):
    from gene_agent.motion.model import JointTrajectory, MotionResult, PlannerMode, PlanningSceneRef
    from gene_agent.realworld.scene import observed_joint_state
    source = knob.build_observed_knob_targets(scene)
    candidate = source["proposals"][0]
    selection = {"source": source, "selected_candidate_id": candidate.candidate_id,
                 "targets": knob.RotateKnobSkill().targets(candidate.tcp_pose_world, source["axis"],
                     start_angle_rad=source["start_angle_rad"], settings=source["settings"])}
    def context(current, **kwargs):
        snapshot = current["snapshot"]
        return {"start": observed_joint_state(current), "scene": PlanningSceneRef(
            0, snapshot["snapshot_sha256"], snapshot["scope"]), "planner": None,
            "planner_setup_duration_s": 0., "planner_cache_hit": False}
    def solve(target, request, adapter):
        state = request.start
        path = JointTrajectory(state.joint_names, (0., 1.), (state.positions_rad, state.positions_rad))
        return MotionResult(request.request_id, request.operation, True, "curobo",
            PlannerMode.CUDA_GRAPH_BENCHMARK, 0., trajectory=path), []
    monkeypatch.setattr(knob, "prepare_plan_only_context", context)
    monkeypatch.setattr(knob, "_plan_stage_with_fallback", solve)
    planned = knob._plan_knob_stage(scene, selection, stage_name="pregrasp", output_dir=tmp_path / "pre",
                                    planner_pool=None, seed=1, scene_revision=0)
    assert planned["success"] and planned["stage"].result.goal_state is None


def test_wrap_plans_next_segment_from_displayed_trajectory(scene, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gene_agent.realworld import planning
    from gene_agent.realworld.microwave import door_wrap as wrap
    from gene_agent.realworld.scene import observed_joint_state
    from gene_agent.tasks.policies.microwave_task.planning import door_scene
    from gene_agent.motion.model import JointTrajectory
    state = door_at(scene, 32., tmp_path / "open")
    targets = door.build_observed_door_skill_targets(state, skill_id="push_open")
    ik = SimpleNamespace(solve_ik_batch=lambda names, q, poses, **kw: [{"success": True} for _ in poses])
    monkeypatch.setattr(door_scene, "export_observed_door_stage_scene", lambda current, *args, **kw: current)
    monkeypatch.setattr(planning, "prepare_plan_only_context", lambda current, **kw: {
        "start": observed_joint_state(current), "planner": SimpleNamespace(planner=ik)})
    stages, starts, ends = [], [], []
    def solve(current, targets, **kwargs):
        start = observed_joint_state(current)
        starts.append(start.positions_rad)
        end = (start.positions_rad[0] + .001, *start.positions_rad[1:])
        ends.append(end)
        path = JointTrajectory(start.joint_names, (0., 1.), (start.positions_rad, end))
        stages.append(SimpleNamespace(name=kwargs["phase_id"],
            result=SimpleNamespace(trajectory=path, goal_state=None)))
        return {"success": True, "skill_stage_ref": len(stages)-1}
    monkeypatch.setattr(wrap, "plan_observed_door_stage", solve)
    monkeypatch.setattr(wrap, "load_planned_door_skill_stage", stages.__getitem__)
    result = wrap.plan_push_open_wrap(state, targets, planner_pool=None, output_dir=tmp_path / "wrap")
    assert result["success"] and len(starts) > 1
    np.testing.assert_allclose(starts[1:], ends[:-1])


@pytest.mark.parametrize("start_deg", [25.,26.404,32.,46.])
def test_real_geometry_push_targets_contain_fixed_checkpoint_and_85_goal(scene,tmp_path,start_deg):
    from gene_agent.realworld.microwave.door_push_chain import push_checkpoint_phase
    actual=door_at(scene,start_deg,tmp_path/f"start_{start_deg}")
    targets=door.build_observed_door_skill_targets(actual,skill_id="push_open")
    moving=[p for p in targets["phases"] if p.name.startswith("push_")]
    assert np.degrees(moving[-1].door_angle_rad)==pytest.approx(85.)
    assert targets["resolved_config"]["push_visual_feedback"]=={"enabled":False}
    checkpoint=push_checkpoint_phase(targets,0)
    if start_deg<45:
        assert checkpoint is not None
        assert np.degrees(checkpoint.door_angle_rad)==pytest.approx(45.)
        index=targets["phases"].index(checkpoint)
        assert push_checkpoint_phase(targets,index+1) is None
    else:assert checkpoint is None


def test_feedback_rebuilds_remaining_geometry_from_measured_angle(scene,tmp_path):
    actual=door_at(scene,50.,tmp_path/'actual_50')
    targets=door.build_observed_door_skill_targets(actual,skill_id="push_open",feedback_target_deg=78.)
    moving=[p for p in targets["phases"] if p.name.startswith("push_")]
    assert targets["observed_door_angle_rad"]==pytest.approx(np.deg2rad(50))
    assert all(np.deg2rad(50)<p.door_angle_rad<=np.deg2rad(78)+1e-9 for p in moving)
    assert moving[-1].door_angle_rad==pytest.approx(np.deg2rad(78))
    assert targets["resolved_config"]["push_open_checkpoint_deg"] is None
