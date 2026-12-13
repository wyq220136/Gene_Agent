"""Viser 分段审批接线；不调用 cuRobo/SDK，不把示意轨迹当规划成功。"""
from types import SimpleNamespace
import json

import mujoco
import numpy as np
import pytest

from gene_agent.visualization.realworld_macro import (
    MacroPreviewApp, ViserMacroApproval, command_samples, load_cloud)


class Handle:
    def __init__(self, value=None, **kwargs):
        self.value = value
        self.content = ""
        self.disabled = kwargs.get("disabled", False)
        self.options = kwargs.get("options", ())
    def on_update(self, callback):
        self.update = callback
    def on_click(self, callback):
        self.click = callback
    def remove(self):
        pass


class Gui:
    def add_markdown(self, content):
        h = Handle(); h.content = content; return h
    def add_dropdown(self, label, *, options):
        return Handle(options[0], options=options)
    def add_slider(self, label, *, initial_value, **kwargs):
        return Handle(initial_value, **kwargs)
    def add_button(self, label, **kwargs):
        return Handle(**kwargs)
    def add_checkbox(self, label, *, initial_value):
        return Handle(initial_value)


class Connection:
    def __init__(self):
        self.messages = []
    def send(self, message):
        self.messages.append(message)


@pytest.fixture
def scene(tmp_path):
    path = tmp_path/"scene.xml"
    path.write_text('''<mujoco><worldbody>
      <body name="microwave"><body><joint name="door" type="hinge"/>
        <geom type="box" size=".1 .01 .1"/></body></body>
      <body name="arm"><joint name="right_joint" type="hinge"/>
        <geom type="sphere" size=".01"/></body>
      <body name="gripper"><joint name="finger" type="slide"/>
        <geom type="sphere" size=".01"/></body>
      <body name="bowl"><freejoint/><geom type="sphere" size=".02"/></body>
    </worldbody></mujoco>''')
    model = mujoco.MjModel.from_xml_path(str(path))
    return {"scene_xml_path": str(path),
        "snapshot": {"qpos_snapshot": model.qpos0.tolist(), "snapshot_sha256": "frozen"},
        "robot_metadata": {"grippers": {"right": {"joint_names": ["finger"]}}},
        "provenance": {"source_frame_number": 1}}


@pytest.fixture
def app(monkeypatch):
    server = SimpleNamespace(gui=Gui(), scene=SimpleNamespace(set_up_direction=lambda _: None),
                             initial_camera=SimpleNamespace())
    class Geometry:
        def __init__(self, *args):
            self.visual_handles = {}; self.collision_handles = {}; self.states = []
        def update_visuals(self, data):
            self.states.append(data.qpos.copy())
    monkeypatch.setattr("gene_agent.visualization.pick_bowl.scene.PickBowlScene", Geometry)
    monkeypatch.setattr("gene_agent.visualization.realworld_macro.load_cloud",
                        lambda _: (_ for _ in ()).throw(FileNotFoundError("test has no RGB-D")))
    return MacroPreviewApp(server, Connection())


def samples(scene):
    start = np.asarray(scene["snapshot"]["qpos_snapshot"])
    end = start.copy()
    end[:3] = [.6, .2, .03]  # 门、手臂、夹爪。
    end[3:6] = [.12, -.1, .2]  # 碗完整位姿与机械臂同时播放。
    return [dict(qpos=start.tolist(), group="right", phase_id="push_open/push_01", time_s=0.),
            dict(qpos=end.tolist(), group="right", phase_id="push_open/push_02", time_s=1.)]


def test_full_state_drives_door_bowl_and_gripper_without_physics(app, scene):
    app.handle(dict(kind="begin", scene=scene, macro="push"))
    app.handle(dict(kind="approve", scene=scene, macro="push", samples=samples(scene), sequence=8))
    assert app.connection.messages == []  # 显示/播放永远不自动批准。
    app._render(1)
    np.testing.assert_array_equal(app.data.qpos, samples(scene)[1]["qpos"])
    assert not app.approve.disabled
    app._decide(True)
    assert app.connection.messages == [dict(kind="decision", sequence=8, approved=True)]
    app._decide(True)
    assert len(app.connection.messages) == 1


def test_playback_stops_at_last_frame_speed_and_fps_are_independent(app, scene, monkeypatch):
    app.handle(dict(kind="begin", scene=scene, macro="pick"))
    app.handle(dict(kind="approve", scene=scene, macro="pick", samples=samples(scene), sequence=1))
    app.last_tick = app.last_render = 0.
    app.speed.value = 2.
    app.fps.value = 1
    monkeypatch.setattr("gene_agent.visualization.realworld_macro.time.monotonic", lambda: .6)
    app.tick()
    assert not app.playing and app.cursor == 1
    np.testing.assert_array_equal(app.data.qpos, samples(scene)[-1]["qpos"])
    app.tick()
    assert app.cursor == 1


def test_history_cannot_approve_a_new_macro_and_disconnect_is_not_approval(app, scene):
    for seq, name in enumerate(["pull", "push"], 1):
        app.handle(dict(kind="begin", scene=scene, macro=name))
        app.handle(dict(kind="approve", scene=scene, macro=name, samples=samples(scene), sequence=seq))
    app.select.value = app.entries[0]["label"]
    app._select()
    assert app.approve.disabled
    app._decide(True)
    assert app.connection.messages == []
    app.handle(dict(kind="disconnected"))
    assert app.pending is None and app.approve.disabled
    assert len(app.entries) == 2


def test_delayed_button_from_old_macro_cannot_approve_new_macro(app, scene):
    app.handle(dict(kind="begin", scene=scene, macro="pull"))
    app.handle(dict(kind="approve", scene=scene, macro="pull", samples=samples(scene), sequence=1))
    old_button = app.approve
    app._decide(True)
    app.handle(dict(kind="begin", scene=scene, macro="push"))
    app.handle(dict(kind="approve", scene=scene, macro="push", samples=samples(scene), sequence=2))
    old_button.click(None)
    assert app.pending == 2 and len(app.connection.messages) == 1


def test_failure_retains_prefix_and_cannot_be_approved(app, scene):
    app.handle(dict(kind="begin", scene=scene, macro="insert"))
    app.handle(dict(kind="failed", scene=scene, macro="insert", samples=samples(scene),
                    failure={"code": "path_not_found", "message": "insert", "traceback": "module.function"}))
    assert app.approve.disabled and app.pending is None
    assert "path_not_found" in app.error.content and "module.function" in app.error.content
    assert len(app.samples) == 2


def test_finish_preserves_failure_details_and_history_does_not_leak_errors(app, scene):
    app.handle(dict(kind="begin", scene=scene, macro="pick"))
    app.handle(dict(kind="approve", scene=scene, macro="pick", samples=samples(scene), sequence=1))
    app._decide(True)
    app.handle(dict(kind="begin", scene=scene, macro="insert"))
    app.handle(dict(kind="failed", scene=scene, macro="insert", samples=samples(scene),
                    failure={"code": "path_not_found", "traceback": "original_failure_trace"}))
    app.handle(dict(kind="finished", report={"status": "failed", "first_failure": {"code": "insert_failed"}}))
    assert "original_failure_trace" in app.error.content and "insert_failed" in app.error.content
    app.select.value = app.entries[0]["label"]
    app._select()
    assert "original_failure_trace" not in app.error.content
    app.select.value = app.entries[-1]["label"]
    app._select()
    assert "original_failure_trace" in app.error.content and "insert_failed" in app.error.content
    assert app.pending is None and app.approve.disabled


def test_independent_command_preview_uses_exact_planned_points(scene):
    from gene_agent.motion.model import JointTrajectory
    trajectory = JointTrajectory(("right_joint",), (0., .3), ((.1,), (.25,)))
    result = command_samples(scene, "right", "transfer", {"trajectory": trajectory})
    assert [r["qpos"][1] for r in result] == [.1, .25]
    assert [r["time_s"] for r in result] == [0., .3]
    assert [r["qpos"][0] for r in result] == [0., 0.]  # 不复位/修改门状态。
    result = command_samples(scene, "right", "close", {"target_width_m": .04})
    assert result[-1]["qpos"][2] == .04


def test_continuous_push_reuses_approved_source_phases_without_another_preview():
    approval = object.__new__(ViserMacroApproval)
    approval.approved_stages = {"push_open/push_01", "push_open/push_02"}
    messages = []
    approval._send = lambda *a, **kw: messages.append((a, kw))
    assert approval.approve_command(None, "push_open/continuous_push_to_45", {
        "source_phase_ids": ["push_open/push_01", "push_open/push_02"]})
    assert messages == [(("executing",), {"phase": "push_open/continuous_push_to_45"})]


def test_cloud_uses_same_frame_extrinsic_once(tmp_path):
    from PIL import Image
    capture = tmp_path/"capture"; capture.mkdir()
    tracked = tmp_path/"tracked/camera"; tracked.mkdir(parents=True)
    camera = {"frame_number": 5, "depth_unit": "mm", "intrinsic_matrix": np.eye(3).tolist()}
    (capture/"camera.json").write_text(json.dumps(camera))
    Image.fromarray(np.full((2, 2, 3), 120, dtype=np.uint8)).save(capture/"rgb.png")
    Image.fromarray(np.full((2, 2), 1000, dtype=np.uint16)).save(capture/"depth.png")
    (tracked.parent/"capture_provenance.json").write_text(json.dumps({"source_files": {
        name: str(capture/name) for name in ["camera.json", "rgb.png", "depth.png"]}}))
    extrinsic = np.eye(4); extrinsic[0, 3] = .3
    camera_path = tracked/"parameters.json"
    camera_path.write_text(json.dumps({"right_extrinsic_matrix": extrinsic.tolist()}))
    world_sdk = np.eye(4); world_sdk[1, 3] = .2
    scene = {"provenance": {"source_paths": {"camera": str(camera_path)},
        "source_frame_number": 5, "active_group": "right", "T_world_sdk": world_sdk.tolist()}}
    points, colors = load_cloud(scene)
    np.testing.assert_allclose(points[0], [.3, .2, 1.])
    assert colors.shape == (4, 3)
    scene["provenance"]["source_frame_number"] = 6
    with pytest.raises(ValueError, match="不一致"):
        load_cloud(scene)


def test_macro_planning_failure_is_published_without_approval_or_execution(monkeypatch, tmp_path):
    from gene_agent.realworld.microwave import macro_planning as m, operation_perception
    events = []
    approval = SimpleNamespace(
        begin=lambda s, k: events.append("begin"),
        failed=lambda s, k, f, samples: events.append(("failed", samples, f["code"])))
    def observe(): return {}
    observe.approve_macro = approval
    monkeypatch.setattr(operation_perception, "begin_observation_operation", lambda *a: None)
    def plan(kind, scene, options, active):
        active.preview_samples = [{"qpos": [1.]}]
        raise RuntimeError("planning failed")
    monkeypatch.setattr(m, "_plan_skill", plan)
    @m.approved_skill("pick")
    def execute(*, observe_collision_scene, output_dir, execute):
        pytest.fail("规划失败不得进入执行")
    report = execute(observe_collision_scene=observe, output_dir=tmp_path, execute=True)
    assert report["status"] == "failed"
    assert events == ["begin", ("failed", [{"qpos": [1.]}], "macro_planning_failed")]


@pytest.mark.parametrize("raises", [False, True])
def test_real_entry_wires_viser_and_retains_results_when_task_returns_or_raises(
        monkeypatch, tmp_path, raises):
    from test_live_cli import _site_config
    from tools.run import run_microwave_task1_realworld as cli
    config = cli.load_site_config(_site_config(tmp_path), subtask="pick_bowl", execute=False)
    events = []

    class ArmConnection:
        def __init__(self, group):
            self.robot = SimpleNamespace(group=group, tcp_height_from_sdk_fk=lambda _: 1.)
            self.gripper = object()
            self.group = group
        def __enter__(self):
            return self
        def __exit__(self, *args):
            events.append(("arm_closed", self.group))

    class Viewer:
        def __init__(self, output, *, host, port):
            events.append(("viewer", host, port))
        def approve_command(self, *args):
            pytest.fail("测试不得下发动作或请求实际审批")
        def finish(self, report):
            events.append(("finished", report["status"]))
        def close(self):
            events.append(("viewer_control_closed",))

    class Pool:
        def __init__(self, **kwargs):
            pass
        def clear(self):
            events.append(("pool_cleared",))

    class Video:
        def __init__(self, endpoint, serial, output, *, fps):
            assert fps == 15.
        def __enter__(self):
            events.append(("video_started",))
            return self
        def __exit__(self, *args):
            events.append(("video_closed",))

    monkeypatch.setattr("gene_agent.realworld.devices.arms.realman.connection.connect_realman",
                        lambda ip, *, group, **kwargs: ArmConnection(group))
    monkeypatch.setattr("gene_agent.realworld.microwave.gripper_preparation.prepare_right_gripper",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr("gene_agent.realworld.microwave.scene.make_live_microwave_observer",
                        lambda **kwargs: lambda: {"source": "test"})
    monkeypatch.setattr("gene_agent.perception_modules.pose_est.pose_client.PoseClient", lambda _: object())
    monkeypatch.setattr("gene_agent.motion.curobo.session.CuroboPlannerPool", Pool)
    monkeypatch.setattr("gene_agent.visualization.realworld_macro.ViserMacroApproval", Viewer)
    monkeypatch.setattr("gene_agent.realworld.camera_video.RealCameraVideo", Video)

    def task(**kwargs):
        approval = kwargs["observe_collision_scene"].approve_macro
        runtime = kwargs["make_runtime"]("frozen")
        assert runtime.stage_approval == approval.approve_command
        assert kwargs["execute"] is True
        events.append(("task",))
        if raises:
            raise RuntimeError("offline_entry_error")
        return {"status": "completed", "success": True}

    monkeypatch.setattr("gene_agent.realworld.microwave.task.run_observed_microwave_task1", task)
    options = dict(subtask="all", output_dir=tmp_path/"run", execute=True,
                   viser_host="127.0.0.1", viser_port=18234)
    if raises:
        with pytest.raises(RuntimeError, match="offline_entry_error"):
            cli.run_site(config, **options)
    else:
        assert cli.run_site(config, **options)["success"]
    assert events == [("video_started",), ("viewer", "127.0.0.1", 18234), ("task",),
        ("finished", "failed" if raises else "completed"), ("pool_cleared",),
        ("viewer_control_closed",), ("arm_closed", "left"), ("arm_closed", "right"),
        ("video_closed",)]
