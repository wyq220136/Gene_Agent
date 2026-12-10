"""只核对当前仿真新增的动作目标；不建立新的真机准入判断。"""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest


def test_open_return_uses_outward_clearance_and_camera_safe_home(tmp_path):
    from gene_agent.realworld.microwave.task import _open_door_return_targets

    xml = tmp_path / "door_return.xml"
    xml.write_text("""<mujoco><worldbody>
      <body name="microwave">
        <geom name="microwave_door_panel_collision" pos="0 0 0"
              type="box" size=".2 .01 .1"/>
      </body>
      <body name="right_arm">
        <geom name="right_gripper_positive_pad" pos="0 .015 0"
              type="sphere" size=".005"/>
        <geom name="right_right_wrist_camera_link_collision_1" pos="0 .02 0"
              type="box" size=".01 .005 .01"/>
      </body>
    </worldbody></mujoco>""", encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml))
    scene = {
        "scene_xml_path": str(xml),
        "snapshot": {
            "active_group": "right", "qpos_snapshot": [],
            "snapshot_sha256": "observed",
        },
        "robot_metadata": {"grippers": {"right": {
            "pad_geom_names": ["right_gripper_positive_pad"],
        }}},
        "provenance": {"tcp_poses_world": {"right": np.array([
            [1., 0., 0., 0.], [0., 1., 0., .03],
            [0., 0., 1., 0.], [0., 0., 0., 1.],
        ]).tolist()}},
    }
    home = np.eye(4)
    clearance, adjusted, evidence = _open_door_return_targets(scene, home, {})

    assert model.nq == 0
    assert evidence["clearance_outward_m"] == pytest.approx(.01)
    np.testing.assert_allclose(clearance[:3, 3], [0., .04, 0.])
    assert evidence["home_wrist_camera_gap_before_adjustment_m"] == pytest.approx(-.025)
    assert evidence["home_outward_adjustment_m"] == pytest.approx(.035)
    np.testing.assert_allclose(adjusted[:3, 3], [0., .035, 0.])


def test_before_knob_retreat_has_no_extra_vertical_lift(monkeypatch):
    from gene_agent.realworld.microwave import task_transitions

    current = np.eye(4)
    current[:3, 3] = [0., .1, .2]
    panel_model = SimpleNamespace(id=0, size=np.array([.2, .01, .1]))
    panel_actual = SimpleNamespace(
        xpos=np.zeros(3), xmat=np.eye(3).reshape(-1))
    frozen = SimpleNamespace(
        model=SimpleNamespace(geom=lambda _: panel_model),
        data=SimpleNamespace(geom=lambda _: panel_actual),
    )
    scene = {
        "snapshot": {"active_group": "right"},
        "robot_metadata": {
            "joint_groups": {"right": ["j1"]},
            "home_joint_positions": {"j1": .3},
        },
    }
    monkeypatch.setattr(task_transitions, "frozen_geometry", lambda _: frozen)
    monkeypatch.setattr(task_transitions, "observed_tcp_pose", lambda _: current)
    monkeypatch.setattr(
        "gene_agent.realworld.microwave.task._home_tcp_pose",
        lambda _: np.eye(4),
    )

    targets, geometry = task_transitions.before_knob_targets(scene)
    retreat = targets[0][1]
    assert geometry["lift_m"] == 0.
    assert retreat[2, 3] == pytest.approx(current[2, 3])
    assert retreat[1, 3] == pytest.approx(current[1, 3] + .015)


def test_extract_lift_uses_observed_support_and_floor_geometry():
    from gene_agent.tasks.policies.microwave_task.operations.transfer_scene import (
        actual_hold_retreat_targets,
        observed_hold_retreat_lift,
    )

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="microwave">
        <geom name="microwave_turntable_collision" pos="0 0 0"
              type="box" size=".1 .1 .01"/>
        <geom name="microwave_floor_collision" pos="0 0 .01"
              type="box" size=".1 .1 .01"/>
      </body>
      <body name="bowl" pos="0 0 .03">
        <geom name="bowl_bottom" type="box" size=".02 .02 .01"/>
      </body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lift, evidence = observed_hold_retreat_lift(
        SimpleNamespace(model=model, data=data))

    assert evidence["bowl_bottom_world_z_m"] == pytest.approx(.02)
    assert evidence["required_bowl_bottom_world_z_m"] == pytest.approx(.025)
    assert lift == pytest.approx(.01)
    tcp = np.eye(4)
    targets = actual_hold_retreat_targets(tcp, [0., 1., 0.], lift_m=lift)
    assert targets["post_extract_1"][2, 3] == pytest.approx(.01)
    np.testing.assert_allclose(
        targets["post_extract_2"][:3, 3], [0., -.19, .01])
