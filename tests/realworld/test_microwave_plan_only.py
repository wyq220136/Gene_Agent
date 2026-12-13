"""完整预测规划的状态交接、只读边界和回放契约；不模拟 cuRobo 成功率。"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gene_agent.realworld.microwave.scene import build_observed_collision_scene
from gene_agent.realworld.microwave.plan_only_world import PlanOnlyWorld
from gene_agent.realworld.microwave.plan_only import TaskPreview, plan_microwave_task1
from gene_agent.realworld.microwave.prediction import (
    assumption_check, predicted_report, report_basis)
from gene_agent.realworld.checks import resolve_realworld_check
from gene_agent.motion.model import (
    JointState, JointTrajectory, MotionOperation, MotionRequest, MotionResult,
    PlanningSceneRef, PoseTarget)
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.tasks.policies.microwave_task.policy import (
    microwave_task_steps, MicrowaveTaskPolicy)
from gene_agent.visualization.replay import ReplayTimeline


@pytest.fixture
def observed_scene(tmp_path):
    from test_scene_shadow import _fixture
    config, observed, table, joints, support = _fixture()
    return build_observed_collision_scene(
        observed, T_world_sdk=np.eye(4),
        T_perception_object_scene_asset={n:np.eye(4) for n in observed.object_poses_sdk},
        table_pose_world=table, table_size_xy_m=config["table"]["size_xy_m"],
        accepted_support_size_xyz_m=support,
        accepted_support_center_xy_local_m=config["microwave_support"]["center_xy_local_m"],
        accepted_table_thickness_m=config["table"]["thickness_m"],
        joint_positions_by_group=joints, gripper_widths_m={"left":.08,"right":.04},
        door_angle_rad=0., knob_angle_rad=.1,
        turntable_height_offset_m=0., microwave_floor_height_offset_m=0.,
        active_group="right", output_dir=tmp_path/"initial")


def stage_for(world, *, offset=.001, start_offset=0., backend="curobo"):
    # 这是状态接线测试返回值，不作为求解器或可达性证据。
    scene = world.scene()
    q = np.array([world.joint(n) for n in world.names])
    end = q.copy()
    end[0] += offset
    start = JointState(world.names, tuple(q))
    request = MotionRequest("test", MotionOperation.PLAN, world.group, start,
        PoseTarget("world_tcp", world.tcp()),
        PlanningSceneRef(world.revision, scene["snapshot"]["snapshot_sha256"], scene["snapshot"]["scope"]))
    result = MotionResult("test", MotionOperation.PLAN, True, backend=backend,
        planner_mode="cuda_graph_benchmark", duration_s=0.,
        goal_state=JointState(world.names, tuple(end)),
        trajectory=JointTrajectory(world.names, (0.,.1),
                                   (tuple(q+start_offset),tuple(end))))
    return SkillStage("test", "planned", request.target, request, result)


def test_visual_pick_does_not_inherit_sdk_start_reuse_tolerance(tmp_path, monkeypatch):
    from gene_agent.realworld.microwave import pick_planning, contact_offsets

    class AtApproach(Exception):
        pass

    selection = {"grasp_prefix_planned": True, "plan": {"stages": [
        {"name": name, "details": {"width_m": .08}}
        for name in ("open", "pregrasp", "approach", "close")]}}
    monkeypatch.setattr(contact_offsets, "plan_real_bowl_grasp_stages",
                        lambda *args, **kwargs: selection)
    tolerances = []

    def motion(*args, stage_name, max_start_error_rad=0., **kwargs):
        tolerances.append(max_start_error_rad)
        if stage_name == "approach":
            raise AtApproach()
        return {"success": True, "stage": object()}

    monkeypatch.setattr(pick_planning, "plan_observed_bowl_motion_stage", motion)
    world = SimpleNamespace(scene=lambda: {}, event=lambda *a, **k: None,
                            motion=lambda *a, **k: None, revision=1)
    preview = TaskPreview(world, object(), {"pick": {"max_start_error_rad": .02}})
    with pytest.raises(AtApproach):
        preview.plan_pick(SimpleNamespace(name="pick_bowl"), tmp_path)
    assert tolerances == [0., 0.]


@pytest.mark.parametrize("start_valid", [True, False])
def test_visual_released_retreat_keeps_original_cabinet_y_direction(
        observed_scene, tmp_path, monkeypatch, start_valid):
    from scipy.spatial.transform import Rotation
    from gene_agent.realworld.microwave import insert_planning
    from gene_agent.tasks.policies.microwave_task.operations import transfer_scene

    world = PlanOnlyWorld(observed_scene, tmp_path / "plan", max_start_error_rad=.03)
    world.model.body("microwave").quat[:] = Rotation.from_euler(
        "xyz", [3., -2., 35.], degrees=True).as_quat()[[3, 0, 1, 2]]
    world.forward()
    world.event("attach", attach=True)
    scene = world.scene()
    alignment = {"accepted_for_planning": True, "source": "test",
                 "T_scene_asset_profile": np.eye(4).tolist()}
    targets = insert_planning.build_observed_bowl_insert_targets(
        scene, world.hold_report("candidate"), microwave_frame_alignment=alignment)
    expected = np.asarray(scene["provenance"]["aligned_object_poses_world"][
        "Microwave/Microwave_0"])[:3, 1]
    assert abs(expected[2]) > .01

    class AtClearance(Exception):
        pass

    def clearance(model, data, robot, nominal, direction, **kwargs):
        np.testing.assert_array_equal(direction, expected)
        raise AtClearance()

    monkeypatch.setattr(transfer_scene, "raise_retreat_for_released_pad_clearance", clearance)
    from gene_agent.realworld.microwave import strategy_planning
    monkeypatch.setattr(strategy_planning, "check_release_start", lambda *a, **kw: {"valid": start_valid})
    with pytest.raises(AtClearance if start_valid else ValueError,
                       match=None if start_valid else "开爪撤离起点"):
        insert_planning.plan_observed_bowl_detached_retreat_stage(
            scene, targets, world.release_report(), stage_name="retreat_lift",
            microwave_frame_alignment=alignment, planner_pool=object(),
            output_dir=tmp_path / "retreat", max_microwave_translation_m=.005,
            max_microwave_rotation_rad=.15, max_bowl_translation_m=.005,
            max_bowl_rotation_rad=.15)


@pytest.mark.parametrize("checkpoint,fail_second", [(None, False), (45., False), (45., True)])
def test_door_preview_consumes_only_planned_checkpoint_segment(
        observed_scene, tmp_path, monkeypatch, checkpoint, fail_second):
    from gene_agent.realworld.microwave import door_macro, door_planning, contact_offsets
    from gene_agent.realworld.microwave.door_push_chain import push_checkpoint_phase
    from gene_agent.realworld.microwave.plan_only_world import PlanningFailed
    from gene_agent.skills.library.door.sequence import DoorPhase

    phases = [DoorPhase(f"push_open/{i:02d}_{name}", "push_open", name, np.eye(4),
        np.deg2rad(angle), .04, "linear_tcp", "door_contact")
        for i, (name, angle) in enumerate([
            ("pre_contact", 0.), ("contact", 0.), ("push_01", 30.),
            ("push_02", 35.), ("push_03", 40.), ("push_04", 45.),
            ("push_05", 65.), ("push_06", 85.)])]
    phases.append(DoorPhase("push_open/08_release", "push_open", "release", np.eye(4),
        np.deg2rad(85.), .08, "gripper", "door_contact"))
    targets = {"phases": tuple(phases), "resolved_config": {
        "push_open_checkpoint_deg": checkpoint}}
    config = tmp_path / "door.json"
    config.write_text("{}", encoding="utf-8")
    w = PlanOnlyWorld(observed_scene, tmp_path / "preview", max_start_error_rad=.03)
    starts, directories, saved_stages = [], [], {}
    monkeypatch.setattr(door_planning, "observed_door_sequence", lambda *a, **k: ("push_open",))
    monkeypatch.setattr(contact_offsets, "build_real_door_skill_targets", lambda *a, **k: targets)
    monkeypatch.setattr(door_planning, "load_planned_door_skill_stage", saved_stages.__getitem__)

    def plan(scene, current, index, *, output_dir, **kwargs):
        starts.append((index, scene["provenance"]["door_angle_rad"],
                       scene["snapshot"]["qpos_snapshot"]))
        directories.append(output_dir)
        if fail_second and len(starts) == 2:
            return {"success": False, "failure_category": "native_second_segment_failure",
                    "failure_phase": phases[index].phase_id}
        # 替代求解器，按生产宏的检查点边界生成轨迹；验证真正的预测状态交接。
        shadow = PlanOnlyWorld(observed_scene, output_dir / "shadow", max_start_error_rad=.03)
        shadow.data.qpos[:] = scene["snapshot"]["qpos_snapshot"]
        shadow.forward()
        end = push_checkpoint_phase(current, index)
        plans = {}
        for phase in current["phases"][index:]:
            if phase.motion_kind == "gripper":
                shadow.event(phase.phase_id, width=phase.gripper_width_m)
            else:
                stage = stage_for(shadow)
                ref = str(output_dir / phase.phase_id)
                saved_stages[ref] = stage
                plans[phase.phase_id] = {"skill_stage_ref": ref,
                    "stage_collision_snapshot_ref": shadow.collision_ref(
                        stage.request.scene.snapshot_sha256)}
                shadow.motion(phase.phase_id, stage,
                    articulation=("microwave_door_joint", phase.door_angle_rad)
                    if phase.name.startswith("push_") else None)
            if end is not None and phase.phase_id == end.phase_id:
                break
        return {"success": True, "targets": current, "plans": plans}

    monkeypatch.setattr(door_macro, "plan_door_macro", plan)
    preview = TaskPreview(w, object(), {"door": {
        "config_path": str(config), "max_door_angle_error_rad": .1}})
    spec = SimpleNamespace(name="open_door_first", door_part="open")
    if fail_second:
        with pytest.raises(PlanningFailed, match="push_open/06_push_05"):
            preview.plan_door(spec, tmp_path / "door")
    else:
        preview.plan_door(spec, tmp_path / "door")
    assert [row[0] for row in starts] == ([0] if checkpoint is None else [0, 6])
    assert len(set(directories)) == len(directories)
    if checkpoint is not None:
        assert starts[1][1] == pytest.approx(np.deg2rad(45.))
        np.testing.assert_allclose(starts[1][2], w.stages[5]["planned_replay_samples"][-1]["qpos"])
    consumed = phases[:6] if fail_second else phases
    assert [row["name"] for row in w.stages] == [
        "open_door_first/" + phase.phase_id for phase in consumed]
    assert w.scene()["provenance"]["door_angle_rad"] == pytest.approx(
        np.deg2rad(45. if fail_second else 85.))


def test_prediction_does_not_retimestamp_or_move_other_arm(observed_scene, tmp_path):
    original = deepcopy(observed_scene)
    w = PlanOnlyWorld(observed_scene, tmp_path/"plan", max_start_error_rad=.03)
    w.event("open", width=.08)
    w.event("attach", attach=True, assumption="测试预测附着")
    hold = w.attachment.copy()
    w.motion("move", stage_for(w, offset=.02))
    scene = w.scene()
    for key in ("source_frame_number", "source_timestamp_ms"):
        assert scene["provenance"][key] == original["provenance"][key]
    assert scene["provenance"]["joint_positions_by_group_rad"]["left"] == original["provenance"]["joint_positions_by_group_rad"]["left"]
    np.testing.assert_allclose(w.pose("bowl"), w.tcp()@hold, atol=1e-10)
    assert observed_scene == original
    assert scene["provenance"]["prediction_step"] == 3
    assert scene["provenance"]["physics_stepped"] is False
    assert scene["snapshot"]["snapshot_sha256"] != original["snapshot"]["snapshot_sha256"]


def test_replay_is_published_after_each_committed_stage(observed_scene, tmp_path):
    output = tmp_path / "plan"
    w = PlanOnlyWorld(observed_scene, output, max_start_error_rad=.03)
    replay_path = output / "plan_preview.json"
    assert not replay_path.exists()

    w.event("open", width=.08)
    first = json.loads(replay_path.read_text(encoding="utf-8"))
    assert [stage["name"] for stage in first["stages"]] == ["open"]

    w.motion("move", stage_for(w))
    second = json.loads(replay_path.read_text(encoding="utf-8"))
    assert [stage["name"] for stage in second["stages"]] == ["open", "move"]


def test_viser_replays_door_bowl_attachment_release_and_reverse_seek(observed_scene, tmp_path):
    import mujoco
    from gene_agent.visualization.realworld_pick_debug import _load_trajectories
    from gene_agent.visualization.realworld_dashboard import RealworldDashboard

    output = tmp_path / "plan"
    w = PlanOnlyWorld(observed_scene, output, max_start_error_rad=.03)
    initial_bowl = w.pose("bowl").copy()
    initial_door = w.pose("microwave_door").copy()
    w.motion("open_door/pull", stage_for(w, offset=.02),
             articulation=("microwave_door_joint", .7))
    w.event("pick/close", width=.02)
    w.event("pick/attach", attach=True)
    hold = w.attachment.copy()
    w.motion("pick/lift", stage_for(w, offset=.1))
    held_bowl = w.pose("bowl").copy()
    assert np.linalg.norm(held_bowl[:3, 3] - initial_bowl[:3, 3]) > .001
    w.event("place/release", width=.08, attach=False)
    w.motion("place/retreat", stage_for(w, offset=.1))

    # 同一 run 的候选/宏预检也会保存轨迹；它们没有提交给世界状态链，
    # 即使与正式轨迹不同，也不能混入后续回放并将物体恢复到初态。
    candidate = stage_for(w, offset=.03).to_dict()
    (output / "selection.json").write_text(json.dumps({"stages": [candidate]}))
    precheck = output / "precheck"
    precheck.mkdir()
    (precheck / "plan_preview.json").write_text(json.dumps({
        "source_format": "microwave_plan_only", "stages": [w.stages[0]]}))
    rows = _load_trajectories(output, output / "_viewer_index", {})
    # 臂关节不变的闭爪、附着和释放事件必须保留，运动阶段不能退化为原始臂轨迹。
    assert [row["label"] for row in rows] == [stage["name"] for stage in w.stages]
    data = mujoco.MjData(w.model)
    rendered = []
    app = SimpleNamespace(model=w.model, data=data, base_qpos=np.array(
        observed_scene["snapshot"]["qpos_snapshot"]),
        plan=SimpleNamespace(value="000 · replay"), plan_frame=SimpleNamespace(value=0),
        plan_play=SimpleNamespace(), plan_info=SimpleNamespace(), previous_path=0,
        static=SimpleNamespace(geometry=SimpleNamespace(
            update_visuals=lambda state: rendered.append(state.qpos.copy()),
            set_robot_spheres_visible=lambda _: None)))
    for index in (0, 1, 2, 3, 4, 5, 3, 0):
        row = dict(rows[index], entry_kind="trajectory")
        app._selected_plan = lambda: row
        app.plan_frame.value = len(row["positions_rad"])-1
        RealworldDashboard._planning(app)
        np.testing.assert_allclose(rendered[-1], w.stages[index]["planned_replay_samples"][-1]["qpos"])
        if index == 0:
            assert data.qpos[w.model.joint("microwave_door_joint").qposadr[0]] == .7
            assert not np.allclose(data.body("microwave_door").xmat.reshape(3, 3), initial_door[:3, :3])
            np.testing.assert_allclose(data.body("bowl").xpos, initial_bowl[:3, 3])
        if index == 3:
            tcp = data.site(w.robot["tcp_sites"][w.group])
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = tcp.xmat.reshape(3, 3), tcp.xpos
            np.testing.assert_allclose(data.body("bowl").xpos, (pose @ hold)[:3, 3])
        if index == 5:
            np.testing.assert_allclose(data.body("bowl").xpos, held_bowl[:3, 3])
    assert "未模拟重力" in app.plan_info.content


def test_live_preview_does_not_play_uncommitted_candidate_before_first_motion(tmp_path):
    from gene_agent.visualization.realworld_pick_debug import _load_trajectories

    (tmp_path / "plan_preview.json").write_text(json.dumps({
        "source_format": "microwave_plan_only", "stages": []}))
    (tmp_path / "selection.json").write_text(json.dumps({"trajectory": {
        "joint_names": ["right_joint_1"], "times_s": [0., .1],
        "positions_rad": [[0.], [.1]]}}))
    assert _load_trajectories(tmp_path, tmp_path / "_viewer_index", {}) == []


def test_non_curobo_motion_cannot_advance_shadow(observed_scene, tmp_path):
    w = PlanOnlyWorld(observed_scene, tmp_path/"plan", max_start_error_rad=.03)
    before = w.data.qpos.copy()
    stage = stage_for(w, backend="diagnostic")
    with pytest.raises(ValueError):
        w.motion("bad", stage)
    np.testing.assert_array_equal(w.data.qpos, before)
    assert not w.stages


@pytest.mark.parametrize("kind", ["request_start", "trajectory_start", "reported_goal",
                                  "reported_goal_names", "shadow_limit"])
def test_preview_numeric_differences_are_diagnostic_not_live_admission(
        observed_scene, tmp_path, kind):
    from dataclasses import replace
    w = PlanOnlyWorld(observed_scene, tmp_path/"plan", max_start_error_rad=.03)
    stage = stage_for(w, offset=100. if kind == "shadow_limit" else .001,
                      start_offset=.1 if kind == "trajectory_start" else 0.)
    if kind == "request_start":
        stage = replace(stage, request=replace(stage.request, start=JointState(
            w.names, tuple(q+.001 for q in stage.request.start.positions_rad))))
    if kind == "reported_goal":
        stage = replace(stage, result=replace(stage.result, goal_state=JointState(
            w.names, tuple(q+.001 for q in stage.result.goal_state.positions_rad))))
    if kind == "reported_goal_names":
        stage = replace(stage, result=replace(stage.result,
            goal_state=JointState(("other_group_joint",), (0.,))))
    w.motion("numeric_diagnostic", stage)
    row = w.stages[-1]
    diagnostic = row["details"]["prediction_diagnostics"]
    assert diagnostic["policy"] == "record_only_not_execution_admission"
    assert row["execution_forbidden"] is True and row["predicted"] is True
    np.testing.assert_allclose([w.joint(n) for n in w.names],
                               stage.result.trajectory.positions_rad[-1])
    if kind == "request_start": assert diagnostic["request_start_error_rad"] > 1e-6
    if kind == "trajectory_start": assert diagnostic["trajectory_start_error_rad"] > .03
    if kind == "reported_goal": assert diagnostic["reported_goal_error_rad"] > 1e-6
    if kind == "reported_goal_names": assert diagnostic["reported_goal_error_rad"] is None
    if kind == "shadow_limit": assert diagnostic["shadow_joint_range_exceedances"]


def test_planning_assumption_is_rejected_by_real_checks(observed_scene, tmp_path):
    w = PlanOnlyWorld(observed_scene, tmp_path/"plan", max_start_error_rad=.03)
    report = w.hold_report("candidate")
    assert report["execute"] is False and report["grasp_success"] is False
    assert predicted_report(w.scene(), report, "hold")
    with pytest.raises(ValueError, match="同一"):
        predicted_report(observed_scene, report, "hold")
    with pytest.raises(ValueError, match="不能作为真机"):
        resolve_realworld_check(assumption_check(w.scene()))


@pytest.mark.parametrize("knob", [False, True])
def test_full_task_uses_shared_order_and_previous_predicted_end(
        observed_scene, tmp_path, monkeypatch, knob):
    seen = []
    def planned(self, spec, folder):
        seen.append((spec.name, self.world.state()))
        self.world.motion(spec.name+"/move", stage_for(self.world))
    for kind in ("door", "transition", "pick", "insert", "knob", "extract", "table"):
        monkeypatch.setattr(TaskPreview, "plan_"+kind, planned)
    out = tmp_path/"preview"
    report = plan_microwave_task1(observed_scene, planner_pool=object(), output_dir=out,
        subtask_options={"door":{"max_start_error_rad":.03}}, include_knob=knob)
    expected = [s.name for s in microwave_task_steps(MicrowaveTaskPolicy(include_knob=knob))]
    assert [n for n,_ in seen] == expected
    assert report["planning_success"] is True
    assert report["interaction_model"] == "ideal_kinematic"
    assert report["planning_scope"] == "complete_task"
    assert report["status"] == "planned" and report["task_success"] is None
    assert report["execute"] is False and not report["operation_success"]
    for left, right in zip(report["steps"], report["steps"][1:]):
        assert left["predicted_end"] == right["predicted_start"]
    timeline = ReplayTimeline.load(out).select(mode="planned")
    assert timeline.duration_s > 0
    end = timeline.seek(timeline.duration_s)
    np.testing.assert_allclose(end.qpos, report["predicted_final"]["qpos"])
    with pytest.raises(ValueError, match="实际执行"):
        timeline.select(mode="actual")


def test_hold_continues_into_insert_with_ideal_interactions(observed_scene, tmp_path, monkeypatch):
    from gene_agent.realworld.microwave import insert_planning
    from gene_agent.realworld.microwave.plan_only_world import (
        preview_progress_scope, report_preview_progress)
    w = PlanOnlyWorld(observed_scene, tmp_path / "plan", max_start_error_rad=.03)
    w.event("pick_bowl/attach", attach=True)
    w.event("pick_bowl/hold", assumption="理想稳定持碗")
    hold = w.hold_report("candidate")
    preview = TaskPreview(w, object(), {"insert": {
        "max_hold_translation_m": .02, "max_hold_rotation_rad": .2}})
    preview.pick_report = {**hold, "grasp": hold}

    def prefix(scene, report, *, folder=None, **kwargs):
        assert report["grasp_success"] is False  # 不依赖真机夹持成功标志。
        assert predicted_report(scene, report, "hold")
        assert kwargs["current_hold_check"]["source"] == "planning_assumption"
        report_preview_progress(candidate_index=0, candidate_count=2,
                                stage="preplace", stage_status="planning")
        state = json.loads((w.output / "planning_progress.json").read_text())
        assert state["candidate_index"] == 0 and state["stage"] == "preplace"
        # 仅替换求解器返回；正式状态提交、附着和释放仍使用生产实现。
        return {"success": True, "targets": {}, "preplace_stage": stage_for(w, offset=0.),
                "insert_stage": stage_for(w, offset=0.)}

    def retreat(scene, targets, released, **kwargs):
        assert predicted_report(scene, released, "release")
        assert w.attachment is None
        return {"success": True, "stage": stage_for(w)}

    monkeypatch.setattr(insert_planning, "plan_observed_bowl_insert_prefix", prefix)
    monkeypatch.setattr(insert_planning, "plan_observed_bowl_detached_retreat_stage", retreat)
    with preview_progress_scope(w.update_progress):
        preview.plan_insert(SimpleNamespace(name="insert_bowl"), tmp_path / "insert")
    assert w.attachment is None
    assert [s["name"] for s in w.stages][-7:] == [
        "insert_bowl/preplace", "insert_bowl/insert", "insert_bowl/release",
        "insert_bowl/settle", "insert_bowl/retreat_lift", "insert_bowl/retreat_1", "insert_bowl/retreat_2"]
    released = w.stages[-4]["planned_replay_samples"][-1]["object_poses_world"]["bowl"]
    np.testing.assert_allclose(w.pose("bowl"), released)


def test_interrupted_planning_saves_terminal_status_and_replay(observed_scene, tmp_path, monkeypatch):
    def interrupted(self, spec, folder):
        self.world.event("open_door/prefix")
        raise KeyboardInterrupt()
    monkeypatch.setattr(TaskPreview, "plan_door", interrupted)
    output = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        plan_microwave_task1(observed_scene, planner_pool=object(), output_dir=output,
                            subtask_options={"door": {"max_start_error_rad": .03}})
    report = json.loads((output / "task_result.json").read_text())
    progress = json.loads((output / "planning_progress.json").read_text())
    assert report["status"] == progress["status"] == "planning_interrupted"
    assert report["first_failure"]["code"] == "planning_interrupted"
    assert report["completed_steps"] == 0
    assert json.loads((output / "plan_preview.json").read_text())["stages"][0]["name"] == "open_door/prefix"


def test_insert_failure_report_supports_ascii_system_locale(tmp_path):
    import os
    import subprocess
    import sys
    output = tmp_path / "insert_sequence_screen.json"
    script = (
        "from gene_agent.realworld.microwave.strategy_planning import write_report\n"
        "import sys\n"
        "write_report(sys.argv[1], {'message': '\\u653e\\u5165\\u89c4\\u5212\\u5931\\u8d25'})\n"
    )
    result = subprocess.run([sys.executable, "-c", script, str(output)],
        env={**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
        capture_output=True)
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert json.loads(output.read_text(encoding="utf-8"))["message"] == "放入规划失败"


def test_failure_keeps_prefix_and_does_not_enter_later_steps(
        observed_scene, tmp_path, monkeypatch):
    seen=[]
    def planned(self, spec, folder):
        seen.append(spec.name)
        if spec.name=="pick_bowl":
            raise RuntimeError("injected planning failure")
        self.world.motion(spec.name+"/move", stage_for(self.world))
    for kind in ("door", "transition", "pick"):
        monkeypatch.setattr(TaskPreview, "plan_"+kind, planned)
    report=plan_microwave_task1(observed_scene, planner_pool=object(),
        output_dir=tmp_path/"preview", subtask_options={"door":{"max_start_error_rad":.03}})
    assert seen==["open_door_first","after_open_transition","pick_bowl"]
    assert report["status"]=="planning_failed" and not report["planning_success"]
    assert report["completed_steps"]==2
    assert report["first_failure"]["step_id"]=="pick_bowl"
    timeline=ReplayTimeline.load(tmp_path/"preview").select(mode="planned")
    np.testing.assert_allclose(timeline.seek(timeline.duration_s).qpos,
                               report["predicted_final"]["qpos"])


def test_failed_motion_keeps_backend_stage_and_source_in_task_result(
        observed_scene, tmp_path, monkeypatch):
    from gene_agent.motion.model import MotionFailure, MotionFailureKind
    origin = dict(kind="solver_result", module="gene_agent.motion.curobo.core",
                  function="SynchronousPlanner._solve", operation="pivot_tcp")
    failed = MotionResult("align", MotionOperation.PIVOT_TCP, False,
        backend="curobo", planner_mode="development", duration_s=0.,
        failure=MotionFailure(MotionFailureKind.CONSTRAINT_VIOLATION,
            "旋转 TCP 轨迹超出活动范围", backend_status="pivot_path_rejected",
            details=dict(failure_origin=origin, positions_rad=[[0.], [.2]])))
    stage = SkillStage("approach", "failed", result=failed)
    calls = []
    def plan(self, spec, folder):
        calls.append(spec.name)
        self.motion(spec.name+"/approach", dict(success=False, stage=stage,
            stage_name="approach", lift_stage=stage))
    monkeypatch.setattr(TaskPreview, "plan_door", plan)
    report = plan_microwave_task1(observed_scene, planner_pool=object(),
        output_dir=tmp_path/"preview", subtask_options={"door":{"max_start_error_rad":.03}})
    failure = report["first_failure"]
    assert calls == ["open_door_first"]
    assert not report["planning_success"] and report["completed_steps"] == 0
    assert failure["code"] == "constraint_violation"
    assert failure["failure_origin"] == origin
    assert failure["propagation_origin"]["function"] == "motion"
    assert failure["phase_id"] == "open_door_first/approach"
    assert failure["details"]["stage"] == stage.to_dict()
    assert "lift_stage" not in failure["details"]
    saved = json.loads((tmp_path/"preview/task_result.json").read_text())
    assert saved["first_failure"]["failure_origin"] == origin
    assert "旋转 TCP" in saved["first_failure"]["message"]


def test_read_only_connection_does_not_configure_gripper():
    from gene_agent.realworld.devices.arms.realman.connection import connect_realman
    class SDK:
        def rm_create_robot_arm(self, *args):
            return SimpleNamespace(id=1)
        def rm_delete_robot_arm(self):
            return 0
        def rm_set_gripper_route(self, *args, **kwargs):
            raise AssertionError("plan_only must not change gripper configuration")
    with connect_realman("127.0.0.1", group="right", sdk=SDK(),
                         configure_gripper=False):
        pass


def test_cli_rejects_execute_and_plan_only():
    from tools.run.run_microwave_task1_realworld import main
    with pytest.raises(SystemExit) as error:
        main(["--perception","unused","--left-ip","127.0.0.1","--right-ip","127.0.0.2",
              "--subtask","all","--plan-only","--execute","--yes"])
    assert error.value.code == 2


def test_viser_preview_launches_following_read_only_viewer(tmp_path, monkeypatch):
    from tools.run import run_microwave_task1_realworld as cli
    calls = []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda command, **kwargs:
        (calls.append((command, kwargs)) or SimpleNamespace(pid=4321)))
    record = cli._start_plan_viser(tmp_path, {"scene": "predicted"},
                                   host="127.0.0.1", port=8137)
    assert record["pid"] == 4321
    assert record["url"] == "http://127.0.0.1:8137"
    assert "--follow" in calls[0][0]
    assert "--planning-scene" in calls[0][0]
    assert (tmp_path / "viser_planning_scene.json").is_file()
    assert calls[0][1]["stdin"] is cli.subprocess.DEVNULL
    saved = json.loads((tmp_path / "viser_plan_preview.json").read_text())
    assert saved["read_only"] is True


def test_pure_visual_preview_bypasses_runtime_configuration_and_robot_ips(
        tmp_path, monkeypatch):
    from tools.run import run_microwave_task1_realworld as cli
    calls = []
    monkeypatch.setattr(cli, "runtime_configuration", lambda **kwargs:
                        pytest.fail("pure visual mode must not build hardware configuration"))
    monkeypatch.setattr(cli, "run_perception_visual_preview", lambda *args, **kwargs:
                        (calls.append((args, kwargs)) or {
                            "status": "planned", "planning_success": True,
                        }))
    code = cli.main(["--perception", "saved_perception", "--subtask", "all",
                     "--viser-preview", "--output", str(tmp_path / "visual")])
    assert code == 0
    assert len(calls) == 1
    assert calls[0][0][0] == "saved_perception"
    assert calls[0][1]["include_knob"] is False


def test_viewer_loads_planning_model_alongside_same_observation_cloud(
        observed_scene, tmp_path):
    from gene_agent.visualization.realworld_scene import load_planning_scene
    path = tmp_path / "planning_scene.json"
    path.write_text(json.dumps(observed_scene))
    scene, model, data = load_planning_scene(path, observed_scene)
    assert scene["snapshot"]["snapshot_sha256"] == observed_scene["snapshot"]["snapshot_sha256"]
    assert model.nq == len(observed_scene["snapshot"]["qpos_snapshot"])
    np.testing.assert_allclose(data.qpos, observed_scene["snapshot"]["qpos_snapshot"])
    mismatched = deepcopy(observed_scene)
    mismatched["provenance"]["source_frame_number"] += 1
    path.write_text(json.dumps(mismatched))
    with pytest.raises(ValueError, match="感知帧/活动臂"):
        load_planning_scene(path, observed_scene)


def test_live_entry_reads_once_and_never_constructs_runtime(observed_scene, tmp_path, monkeypatch):
    from contextlib import contextmanager
    from test_live_cli import _full_site_config, load_site_config
    from tools.run import run_microwave_task1_realworld as cli
    calls = []
    path, _ = _full_site_config(tmp_path)
    config = load_site_config(path, subtask="all", execute=False, no_knob=True)
    @contextmanager
    def connect(ip, **kwargs):
        assert kwargs["configure_gripper"] is False
        calls.append(("connect", kwargs["group"]))
        try:
            yield SimpleNamespace(robot=object(), gripper=object())
        finally:
            calls.append(("close", kwargs["group"]))
    def observe():
        calls.append("observe")
        return observed_scene
    def plan(scene, **kwargs):
        from gene_agent.motion.curobo.optimization import current_optimization
        assert current_optimization() is not None
        assert scene is observed_scene
        calls.append("plan")
        return {"status":"planned","success":True,"task_success":None}
    monkeypatch.setattr("gene_agent.realworld.devices.arms.realman.connection.connect_realman", connect)
    monkeypatch.setattr("gene_agent.realworld.microwave.scene.make_live_microwave_observer",
                        lambda **kwargs:observe)
    monkeypatch.setattr("gene_agent.realworld.microwave.plan_only.plan_microwave_task1", plan)
    monkeypatch.setattr("gene_agent.realworld.runtime.RealWorldRuntime",
                        lambda *a,**k:pytest.fail("plan_only cannot construct hardware runtime"))
    monkeypatch.setattr("gene_agent.realworld.microwave.task.run_observed_microwave_task1",
                        lambda **k:pytest.fail("plan_only cannot enter hardware task"))
    result=cli.run_site(config, subtask="all", output_dir=tmp_path/"live_preview",
                        execute=False, plan_only=True)
    assert result["status"]=="planned"
    assert calls.count("observe")==1 and calls.count("plan")==1
    assert ("close","left") in calls and ("close","right") in calls
    optimization = json.loads((tmp_path / 'live_preview/planning_optimization.json').read_text())
    assert optimization['mode'] == 'single_reuse' and optimization['closed']


def test_shared_hold_geometry_accepts_prediction_without_physical_success(observed_scene, tmp_path):
    from gene_agent.realworld.microwave.attachment import prepare_observed_bowl_attachment
    from gene_agent.realworld.microwave.insert_planning import build_observed_bowl_insert_targets
    from gene_agent.realworld.microwave.place_planning import build_observed_table_place_targets
    w=PlanOnlyWorld(observed_scene,tmp_path/"plan",max_start_error_rad=.03)
    w.event("attach",attach=True)
    scene=w.scene()
    hold=w.hold_report("candidate")
    attachment=prepare_observed_bowl_attachment(scene,hold,output_dir=tmp_path/"attachment")
    assert attachment["hold_origin"]=="planned_grasp_assumption"
    assert attachment["physical_hold_evidence"]["evidence"]["predicted"]
    assert len(attachment["spheres_tool_m"]) == 209
    assert attachment["proxy_stage"] == "lift"
    targets=build_observed_bowl_insert_targets(scene,hold,
        microwave_frame_alignment={"accepted_for_planning":True,"source":"test",
                                   "T_scene_asset_profile":np.eye(4).tolist()})
    assert set(targets["keyposes_world_tcp"])=={"preplace","insert","retreat_1","retreat_2"}
    table=build_observed_table_place_targets(scene,
        table_height_alignment={"accepted_for_planning":True,"source":"test","height_bias_m":0.},
        current_hold_check=assumption_check(scene))
    assert set(table["keyposes_world_tcp"])=={"preplace","place","retreat"}
    assert hold["grasp_success"] is False and hold["execute"] is False
    with pytest.raises(ValueError,match="同一"):
        prepare_observed_bowl_attachment(observed_scene,hold,output_dir=tmp_path/"bad")


@pytest.mark.parametrize("operation", [
    "insert_prefix", "insert_linear", "insert_retreat",
    "extract_motion", "extract_retreat",
    "table_prefix", "table_descent", "table_retreat", "lift"])
def test_prediction_reaches_existing_planner_with_unchanged_capture_frame(
        observed_scene, tmp_path, monkeypatch, operation):
    # 只替换求解器边界；实际运行目标、附着、frame/锚点校验。
    import hashlib
    from dataclasses import replace
    from gene_agent.realworld.microwave import (
        insert_planning as ins, extract_planning as ext,
        place_planning as plc, pick_planning as pk)
    from gene_agent.tasks.policies.microwave_task.operations.bowl import load_object_operation_profile
    class AtPlanner(Exception):
        pass
    def context(*a,**k):
        raise AtPlanner()
    from gene_agent.realworld.microwave import strategy_planning
    for module in (ins,ext,plc,pk,strategy_planning):
        monkeypatch.setattr(module,"prepare_plan_only_context",context)
    root=Path(__file__).resolve().parents[2]
    w=PlanOnlyWorld(observed_scene,tmp_path/"plan",max_start_error_rad=.03)
    w.set_joint("microwave_door_joint",np.pi/2)
    profile=load_object_operation_profile(root/"data/task_1","Bowl_0")
    w.event("open",width=profile["grasp_pregrasp_opening_width_m"])
    w.event("attach",attach=True)
    scene=w.scene()
    hold=w.hold_report("candidate")
    hold["grasp"]=dict(hold)
    check=assumption_check(scene)
    alignment={"accepted_for_planning":True,"source":"test",
               "T_scene_asset_profile":np.eye(4).tolist()}
    height={"accepted_for_planning":True,"source":"test","height_bias_m":0.}
    pose_limits=dict(max_microwave_translation_m=.005,max_microwave_rotation_rad=.15,
                     max_hold_translation_m=.005,max_hold_rotation_rad=.15)
    object_limits=dict(max_bowl_translation_m=.005,max_bowl_rotation_rad=.15)
    common=dict(planner_pool=object(),output_dir=tmp_path/"planned")
    initial=ins.build_observed_bowl_insert_targets(scene,hold,microwave_frame_alignment=alignment)
    table=plc.build_observed_table_place_targets(scene,table_height_alignment=height,current_hold_check=check)
    targets=ext.build_observed_bowl_extract_targets(scene,microwave_frame_alignment=alignment)
    release=w.release_report()
    with pytest.raises(AtPlanner):
        if operation=="insert_prefix":
            ins.plan_observed_bowl_insert_prefix(scene,hold,**common,
                microwave_frame_alignment=alignment,current_hold_check=check.to_dict())
        elif operation=="insert_linear":
            ins.plan_observed_bowl_insert_linear(scene,initial,hold,**common,**pose_limits,
                microwave_frame_alignment=alignment,hold_check=check.to_dict())
        elif operation=="insert_retreat":
            ins.plan_observed_bowl_detached_retreat_stage(scene,initial,release,
                **common,**object_limits,stage_name="retreat_lift",
                microwave_frame_alignment=alignment,
                max_microwave_translation_m=.005,max_microwave_rotation_rad=.15)
        elif operation=="extract_motion":
            ext.plan_observed_bowl_extract_motion_stage(scene,targets,**common,**object_limits,
                stage_name="pre_extract_2",microwave_frame_alignment=alignment,
                max_microwave_translation_m=.005,max_microwave_rotation_rad=.15)
        elif operation=="extract_retreat":
            ext.plan_observed_bowl_extract_retreat_stage(scene,targets,hold,**common,**pose_limits,
                stage_name="post_extract_1",current_hold_check=check,
                T_tcp_bowl_after_close=w.attachment,microwave_frame_alignment=alignment)
        elif operation=="table_prefix":
            plc.plan_observed_table_place_prefix(scene,hold,**common,
                current_hold_check=check,table_height_alignment=height)
        elif operation=="table_descent":
            plc.plan_observed_table_descent(scene,table,hold,**common,
                current_hold_check=check,table_height_alignment=height,
                max_table_height_delta_m=.005,max_hold_translation_m=.005,max_hold_rotation_rad=.15)
        elif operation=="table_retreat":
            plc.plan_observed_table_detached_retreat(scene,table,release,**common,**object_limits,
                max_table_translation_m=.005,max_table_rotation_rad=.15)
        elif operation=="lift":
            from gene_agent.realworld.microwave.attachment import prepare_observed_bowl_attachment
            approach=stage_for(w)
            request=replace(approach.request,operation=MotionOperation.LINEAR_TCP)
            result=replace(approach.result,operation=MotionOperation.LINEAR_TCP)
            approach=replace(approach,name="approach",request=request,result=result)
            hold["stages"]=[{"stage":"approach","status":"planned","plan":{"stage":approach.to_dict()}}]
            attachment=prepare_observed_bowl_attachment(scene,hold,output_dir=tmp_path/"attachment")
            selection={"selected_candidate_id":"candidate",
                "skill_profile_sha256":hashlib.sha256(pk._PROFILE_PATH.read_bytes()).hexdigest(),
                "skill_profile":"pick_bowl_legacy_visual",
                "plan":{"stages":[approach.to_dict()]}}
            pk.plan_observed_bowl_lift(scene,selection,hold,attachment,**common)


def test_playback_uses_the_same_collision_layer_as_the_planner(observed_scene,tmp_path):
    from dataclasses import replace
    from gene_agent.motion.curobo.scene import export_self_collision_only_snapshot
    w=PlanOnlyWorld(observed_scene,tmp_path/"plan",max_start_error_rad=.03)
    base=w.scene()
    layer=export_self_collision_only_snapshot(base["snapshot"],w.output/"contact_self_only")
    stage=stage_for(w)
    request=replace(stage.request,scene=PlanningSceneRef(
        w.revision,layer["snapshot_sha256"],layer["scope"]))
    stage=replace(stage,request=request)
    w.motion("specific_collision_layer",stage)
    row=w.stages[-1]
    collision=json.loads(Path(row["collision_snapshot_ref"]).read_text())
    assert collision["snapshot_sha256"]==request.scene.snapshot_sha256
    assert collision["snapshot_sha256"]!=base["snapshot"]["snapshot_sha256"]


def test_saved_prediction_is_rejected_before_hardware_access(observed_scene,tmp_path):
    from dataclasses import replace
    from gene_agent.realworld.runtime import RealWorldRuntime
    w=PlanOnlyWorld(observed_scene,tmp_path/"plan",max_start_error_rad=.03)
    stage=replace(stage_for(w),details={"execution_forbidden":True})
    runtime=object.__new__(RealWorldRuntime)
    # runtime 故意没有 robot/gripper，防护必须先于任何 SDK 读取或命令。
    result=runtime.run_motion_stage(stage,execute=True)
    assert result["success"] is False
    assert result["failure"]["code"]=="prediction_execution_forbidden"
