"""开门后的默认 TCP 撤离属于 Task 过渡，沿用门阶段规划语义。"""

import json
from types import SimpleNamespace

import numpy as np

from gene_agent.realworld.microwave import task as module
from gene_agent.tasks.policies.microwave_task.planning.door_scene import door_stage_collision_options, export_observed_door_stage_scene
from gene_agent.motion.curobo.scene import export_collision_scene
from gene_agent.simulation import build_scene
from gene_agent.skills.library.door.sequence import DoorPhase


def _scene(frame, *, q=(.1, .2), width=.06, door=1.57):
    return {
        "snapshot": {"snapshot_sha256": f"frame-{frame}", "active_group": "right"},
        "provenance": {
            "source_frame_number": frame, "source_timestamp_ms": frame * 100.,
            "joint_positions_by_group_rad": {"right": list(q)},
            "gripper_widths_m": {"right": width}, "door_angle_rad": door,
            "aligned_object_poses_world": {"Microwave/Microwave_0": np.eye(4).tolist()},
        },
        "robot_metadata": {"joint_groups": {"right": ["j1", "j2"]},
                           "home_joint_positions": {"j1": .3, "j2": .4}},
    }


def _config(tmp_path):
    path = tmp_path / "door_config.json"
    path.write_text(json.dumps({"schema_version": 1,
                                "return_default_tcp_non_linear_fallback": True}))
    return path


def _options(tmp_path, observe, runtime, *, execute):
    return dict(
        observe_collision_scene=observe, make_runtime=runtime,
        planner_pool=object(), output_dir=tmp_path / "transition",
        config_path=_config(tmp_path), execute=execute,
        max_start_error_rad=.02, max_gripper_width_error_m=.003,
        max_door_angle_error_rad=.04,
    )


def test_transition_uses_home_tcp_linear_after_door_clearance(tmp_path, monkeypatch):
    pose = np.eye(4)
    pose[0, 3] = .3
    monkeypatch.setattr(module, "_open_door_return_targets", lambda scene, target, config:
                        (target, target, {"clearance_outward_m": 0.}))
    monkeypatch.setattr(module, "_home_tcp_pose", lambda scene: pose)
    plans = []

    def plan(scene, targets, *, phase_id, **kwargs):
        phase = targets["phases"][0]
        plans.append((scene, targets, phase_id))
        assert phase.skill_id == "task_transition"
        assert phase.motion_kind == "linear_tcp"
        assert phase.contact_policy == "avoid_door"
        assert np.allclose(phase.tcp_pose_world, pose)
        assert door_stage_collision_options(phase)["moving_body_names"] == ()
        return {"success": True, "stage_collision_snapshot_sha256": "stage-collision",
                "skill_stage_ref": "planned-stage.json", "operation": "linear_tcp"}

    monkeypatch.setattr(module, "plan_observed_door_stage", plan)
    monkeypatch.setattr(module, "load_planned_door_skill_stage",
                        lambda path: SimpleNamespace(name="return_default_tcp"))
    calls = []

    class Runtime:
        def __init__(self, scene_hash):
            calls.append(scene_hash)

        def run_motion_stage(self, stage, *, execute):
            calls.append((stage.name, execute))
            return {"source_format": "realworld_motion_stage", "success": True,
                    "status": "validated", "measured_end": None}

    scene = _scene(1)
    result = module.run_observed_door_return_default_tcp(
        **_options(tmp_path, lambda: scene, Runtime, execute=False))
    assert result["status"] == "validated_prefix"
    assert result["success"] is False
    assert calls == ["stage-collision", ("return_default_tcp", False)]
    assert len(plans) == 1


def test_transition_executes_then_checks_new_observed_state(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_open_door_return_targets", lambda scene, target, config:
                        (target, target, {"clearance_outward_m": 0.}))
    monkeypatch.setattr(module, "_home_tcp_pose", lambda scene: np.eye(4))
    monkeypatch.setattr(module, "plan_observed_door_stage", lambda *args, **kwargs: {
        "success": True, "stage_collision_snapshot_sha256": "stage-collision",
        "skill_stage_ref": "planned-stage.json", "operation": "linear_tcp"})
    monkeypatch.setattr(module, "load_planned_door_skill_stage",
                        lambda path: SimpleNamespace(name="return_default_tcp"))

    class Runtime:
        def __init__(self, scene_hash):
            assert scene_hash == "stage-collision"

        def run_motion_stage(self, stage, *, execute):
            assert execute is True
            return {"source_format": "realworld_motion_stage", "success": True,
                    "status": "executed", "measured_end": {
                        "joint_names": ["j1", "j2"], "positions_rad": [.3, .4]}}

    scenes = iter((_scene(1), _scene(2, q=(.3, .4))))
    result = module.run_observed_door_return_default_tcp(
        **_options(tmp_path, lambda: next(scenes), Runtime, execute=True))
    assert result["success"] is True
    assert result["postcondition"]["status"] == "pass"
    assert result["postcondition"]["source"] == "observed_robot_and_door"
    assert (tmp_path / "transition/transition_result.json").is_file()


def test_transition_stops_when_door_moves_during_retreat(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_open_door_return_targets", lambda scene, target, config:
                        (target, target, {"clearance_outward_m": 0.}))
    monkeypatch.setattr(module, "_home_tcp_pose", lambda scene: np.eye(4))
    monkeypatch.setattr(module, "plan_observed_door_stage", lambda *args, **kwargs: {
        "success": True, "stage_collision_snapshot_sha256": "stage-collision",
        "skill_stage_ref": "planned-stage.json"})
    monkeypatch.setattr(module, "load_planned_door_skill_stage",
                        lambda path: SimpleNamespace(name="return_default_tcp"))

    class Runtime:
        def __init__(self, scene_hash):
            pass

        def run_motion_stage(self, stage, *, execute):
            return {"source_format": "realworld_motion_stage", "success": True,
                    "status": "executed", "measured_end": {
                        "joint_names": ["j1", "j2"], "positions_rad": [.3, .4]}}

    scenes = iter((_scene(1), _scene(2, q=(.3, .4), door=1.4)))
    result = module.run_observed_door_return_default_tcp(
        **_options(tmp_path, lambda: next(scenes), Runtime, execute=True))
    assert result["status"] == "failed"
    assert result["first_failure"]["code"] == "door_changed_during_transition"


def test_home_tcp_target_comes_from_robot_home_fk_not_current_arm_pose(tmp_path):
    import mujoco
    from gene_agent.simulation import build_scene

    model, data, metadata = build_scene(
        tmp_path / "asset_scene", seed=0, perturb=False,
        robot_profile="realman_dual_standard",
    )
    tcp_name = metadata["robot"]["tcp_sites"]["right"]
    site = data.site(tcp_name)
    expected = np.eye(4)
    expected[:3, :3] = np.asarray(site.xmat).reshape(3, 3)
    expected[:3, 3] = site.xpos
    joint = model.joint(metadata["robot"]["joint_groups"]["right"][0])
    data.qpos[joint.qposadr[0]] += .2
    mujoco.mj_forward(model, data)
    scene = {
        "scene_xml_path": metadata["xml_path"],
        "snapshot": {"qpos_snapshot": data.qpos.copy(), "active_group": "right"},
        "robot_metadata": metadata["robot"],
    }
    actual = module._home_tcp_pose(scene)
    np.testing.assert_allclose(actual, expected, atol=1e-8)


def _reopen_plans(monkeypatch):
    from gene_agent.realworld import scene as observed
    from gene_agent.realworld.microwave import strategy_planning
    monkeypatch.setattr(module, "_home_tcp_pose", lambda scene: np.eye(4))
    monkeypatch.setattr(observed, "observed_tcp_pose", lambda scene: np.eye(4))
    phases = []

    def plan(scene, name, target, **kwargs):
        phases.append((scene["provenance"]["source_frame_number"], name))
        if name.endswith("retreat_from_door"):
            assert kwargs["linear"] and kwargs["hold_orientation"]
            assert target[2, 3] == .02
        else:
            assert kwargs["joint_target"].positions_rad == (.3, .4)
        return {"success": True, "stage_collision_snapshot_sha256": "full-scene",
                "stage": SimpleNamespace(name=name, to_dict=lambda: {"name": name})}

    monkeypatch.setattr(strategy_planning, "plan_stage", plan)
    return phases


def test_before_reopen_preflight_stops_after_lift_and_execution_reobserves(tmp_path, monkeypatch):
    phases = _reopen_plans(monkeypatch)
    for execute in (False, True):
        phases.clear()
        motions = []
        def run(stage, *, execute):
            motions.append(stage.name)
            return {"success": True, "status": "executed" if execute else "validated"}

        def runtime(digest):
            assert digest == "full-scene"
            return SimpleNamespace(run_motion_stage=run)

        scenes = iter(_scene(i, door=0.) for i in (1, 2, 3))
        result = module.run_observed_door_return_default_tcp(
            **_options(tmp_path, lambda: next(scenes), runtime, execute=execute),
            phase_id="task/before_reopen/return_default_tcp",
            motion_kind="plan", contact_policy="avoid_door")
        assert result["success"] is execute, result.get("first_failure")
        assert result["status"] == ("executed" if execute else "validated_prefix")
        expected = [(1, "task/before_reopen/retreat_from_door")]
        if execute:
            expected.append((2, "task/before_reopen/return_default_tcp"))
            assert result["postcondition"]["evidence"]["source_frame_number"] == 3
        assert phases == expected
        assert motions == [name for _, name in expected]


def test_before_reopen_collision_snapshot_keeps_door_body_and_table(tmp_path):
    """检查真正导出的碰撞资产，不能只相信阶段策略中的空排除名单。"""
    model, data, metadata = build_scene(
        tmp_path / "scene", seed=0, perturb=False,
        robot_profile="realman_dual_standard",
    )
    base = export_collision_scene(
        model, data, metadata["robot"], "right", tmp_path / "base_collision",
    )
    scene = {
        "scene_xml_path": metadata["xml_path"],
        "robot_metadata": metadata["robot"],
        "snapshot": {**base, "qpos_snapshot": data.qpos.copy(), "active_group": "right"},
        "provenance": {
            "physics_stepped": False, "pose_frame_verified": True,
            "collision_snapshot_sha256": base["snapshot_sha256"],
        },
    }
    phase = DoorPhase(
        "task/before_reopen/return_default_tcp", "task_transition",
        "return_default_tcp", np.eye(4), 0., .08, "plan", "avoid_door",
    )
    exported = export_observed_door_stage_scene(
        scene, phase, output_dir=tmp_path / "before_reopen",
    )["snapshot"]
    bodies = {row["body_name"] for row in exported["records"]}
    table_geoms = {row["geom_name"] for row in exported["records"]
                   if row["body_name"] == "world"}
    assert {"microwave", "microwave_door", "microwave_support"} <= bodies
    assert "scene_table" in table_geoms
    assert exported["moving_body_names"] == []
    assert exported["disabled_body_names"] == []
