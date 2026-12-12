"""真机与 Viser 局部接触补偿；几何/接线替身，不调用 SDK 或 GPU 规划。"""

from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from gene_agent.realworld.microwave import contact_offsets as offsets
from gene_agent.realworld.microwave import door_planning, macro_planning, pick_planning
from gene_agent.realworld.microwave.plan_only import TaskPreview
from test_microwave_plan_only import observed_scene
from test_sim_door_knob_migration import door_at


@pytest.fixture
def offset_file(tmp_path, monkeypatch):
    source = tmp_path/"offset.yml"
    source.write_text(yaml.safe_dump({"schema_version": 1,
        "microwave": {"handle": {"xyz_m": [-.012, -.005, .003]}},
        "bowl": {"edge": {"xyz_m": [.002, -.003, .005]}}}), encoding="utf-8")
    monkeypatch.setattr(offsets, "OFFSET_PATH", source)
    return source


def test_default_config_is_relative_and_uses_supplied_values():
    assert not offsets.OFFSET_PATH.is_absolute()
    values = offsets.load_contact_offsets()
    np.testing.assert_allclose(values["handle"], [-.012, -.005, 0.])
    np.testing.assert_allclose(values["bowl"], [0., 0., .005])


@pytest.mark.parametrize("bad", [[1., 2.], [0., float("nan"), 0.], [0., 0., float("inf")]])
def test_bad_offset_is_rejected_as_configuration_error(offset_file, bad):
    value = yaml.safe_load(offset_file.read_text())
    value["bowl"]["edge"]["xyz_m"] = bad
    offset_file.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="有限三维向量"):
        offsets.load_contact_offsets()


@pytest.mark.parametrize("angle", [0., 8.])
def test_handle_offsets_follow_local_frame_and_door_without_moving_scene(
        observed_scene, tmp_path, offset_file, angle):
    scene = door_at(observed_scene, angle, tmp_path/"door")
    original_scene = deepcopy(scene)
    baseline = door_planning.build_observed_door_skill_targets(scene, skill_id="handle_pull")
    actual = offsets.build_real_door_skill_targets(scene, skill_id="handle_pull")
    k = baseline["knowledge"]
    delta = k.handle_pose_world[:3, :3] @ offsets.load_contact_offsets()["handle"]
    for before, after in zip(baseline["phases"], actual["phases"], strict=True):
        expected = Rotation.from_rotvec(k.handle_pull_path.axis_direction_world*before.door_angle_rad).apply(delta)
        np.testing.assert_allclose(after.tcp_pose_world[:3, 3]-before.tcp_pose_world[:3, 3], expected, atol=1e-12)
        np.testing.assert_array_equal(after.tcp_pose_world[:3, :3], before.tcp_pose_world[:3, :3])
        assert (after.phase_id, after.motion_kind, after.gripper_width_m, after.door_angle_rad) == (
            before.phase_id, before.motion_kind, before.gripper_width_m, before.door_angle_rad)
    for before, after in zip(k.handle_pull_candidates, actual["knowledge"].handle_pull_candidates, strict=True):
        np.testing.assert_allclose(after.grasp_tcp_pose_world[:3, 3]-before.grasp_tcp_pose_world[:3, 3], delta, atol=1e-12)
    # 不能只平移当前选中路线：重选另一把手姿态时仍须保留补偿。
    variants = {v["route_candidate_id"]: v for v in door_planning.handle_pull_alternatives(scene, baseline)}
    compensated = {v["route_candidate_id"]: v for v in door_planning.handle_pull_alternatives(scene, actual)}
    assert variants.keys() == compensated.keys()
    for name in variants:
        for before, after in zip(variants[name]["phases"], compensated[name]["phases"], strict=True):
            expected = Rotation.from_rotvec(k.handle_pull_path.axis_direction_world*before.door_angle_rad).apply(delta)
            np.testing.assert_allclose(after.tcp_pose_world[:3, 3]-before.tcp_pose_world[:3, 3], expected, atol=1e-12)
    again = offsets.build_real_door_skill_targets(scene, skill_id="handle_pull")
    for a, b in zip(actual["phases"], again["phases"], strict=True):
        np.testing.assert_array_equal(a.tcp_pose_world, b.tcp_pose_world)
    assert scene == original_scene
    unchanged = door_planning.build_observed_door_skill_targets(scene, skill_id="handle_pull")
    for a, b in zip(baseline["phases"], unchanged["phases"], strict=True):
        np.testing.assert_array_equal(a.tcp_pose_world, b.tcp_pose_world)


@pytest.mark.parametrize("skill", ["push_open", "push_close"])
def test_other_door_skills_do_not_read_offsets(observed_scene, tmp_path, monkeypatch, skill):
    monkeypatch.setattr(offsets, "load_contact_offsets", lambda: pytest.fail("推门不使用抓把手补偿"))
    scene = door_at(observed_scene, 30., tmp_path/"open_door")
    assert "contact_offset" not in offsets.build_real_door_skill_targets(scene, skill_id=skill)


@pytest.mark.parametrize("preview_mode", ["real", "viser"])
def test_all_bowl_banks_keep_policy_and_local_offset_without_changing_scene(
        observed_scene, tmp_path, offset_file, monkeypatch, preview_mode):
    original_scene = deepcopy(observed_scene)
    case, target = pick_planning._observed_case(observed_scene, tmp_path/"original")
    baseline = deepcopy(target["candidate_banks"])
    calls = []

    class UnselectedPlan:
        selected_candidate_id = None
        attempts = ()

        def stage(self, name):
            return SimpleNamespace(status="failed")

        def to_dict(self):
            return {"selected_candidate_id": None, "stages": []}

    def select(current, settings, *, seed, opposite_rim=False, lip_sectors=None):
        calls.append((deepcopy(current.candidates), current.bowl_pose.copy(), settings, opposite_rim))
        return SimpleNamespace(plan=UnselectedPlan(), proposals=(),
            strict_snapshot={"snapshot_sha256": "strict", "scene_model": {}},
            contact_snapshot={"snapshot_sha256": "contact", "scene_model": {}})

    monkeypatch.setattr(pick_planning, "plan_bowl_grasp_stages", select)
    preview = TaskPreview(None, None, {"pick": {}})
    def plan(folder):
        if preview_mode == "viser":
            return preview.call(pick_planning.plan_observed_bowl_grasp_stages,
                observed_scene, folder=folder, kind="pick")
        return offsets.plan_real_bowl_grasp_stages(observed_scene, output_dir=folder)
    active = macro_planning.MacroPlans()
    token = macro_planning._ACTIVE.set(active)
    try:
        report = plan(tmp_path/"selection")
        active.mode = "consume"
        monkeypatch.setattr(offsets, "load_contact_offsets", lambda: pytest.fail("审批后不重读或叠加偏移"))
        reused = plan(tmp_path/"execution")
    finally:
        macro_planning._ACTIVE.reset(token)
    assert reused["macro_plan_reused"]
    assert len(calls) == 3
    assert [row["bank"] for row in report["candidate_banks"]] == [name for name, _ in baseline]
    assert [c[3] for c in calls] == [False, False, True]
    assert all(c[2].max_grasp_candidates == 40 for c in calls)
    world_delta = case.bowl_pose[:3, :3] @ np.array([.002, -.003, .005])
    assert not np.allclose(world_delta, [.002, -.003, .005])
    for (_, before), (after, bowl_pose, _, _) in zip(baseline, calls, strict=True):
        np.testing.assert_array_equal(bowl_pose, case.bowl_pose)
        for a, b in zip(before, after, strict=True):
            assert a["candidate_id"] == b["candidate_id"]
            np.testing.assert_allclose(np.array(b["T_world_tcp"])[:3, 3]-np.array(a["T_world_tcp"])[:3, 3],
                                       world_delta, atol=1e-12)
            np.testing.assert_array_equal(np.array(a["T_world_tcp"])[:3, :3], np.array(b["T_world_tcp"])[:3, :3])
    saved = json.loads((tmp_path/"selection/selection.json").read_text())
    assert saved["contact_offset"]["frame"] == "bowl_local"
    assert observed_scene == original_scene


def test_real_approval_and_viser_use_same_offset_adapter_and_insert_options(monkeypatch, tmp_path):
    called = []
    lookahead = {"microwave_frame_alignment": {"accepted_for_planning": True}}

    def original(scene, *, output_dir):
        pytest.fail("Viser 不能绕过 offset 入口")

    def real(scene, *, output_dir, insert_lookahead_options=None):
        assert insert_lookahead_options is lookahead
        called.append("offset")
        return {}

    monkeypatch.setattr(pick_planning, "plan_observed_bowl_grasp_stages", original)
    monkeypatch.setattr(offsets, "plan_real_bowl_grasp_stages", real)
    options = {"pick": {"insert_lookahead_options": lookahead}}
    preview = TaskPreview(None, None, options)
    preview.call(original, {}, folder=tmp_path, kind="pick")
    offsets.real_task_preview(None, None, options).call(original, {}, folder=tmp_path, kind="pick")
    assert called == ["offset", "offset"]


@pytest.mark.parametrize("preview_mode", ["real", "viser"])
def test_frozen_candidates_are_already_compensated(monkeypatch, tmp_path, preview_mode):
    candidates = ({"T_world_tcp": np.eye(4).tolist()},)
    monkeypatch.setattr(offsets, "load_contact_offsets", lambda: pytest.fail("冻结输入不能再次补偿"))
    def consume(scene, **kwargs):
        assert kwargs["frozen_candidates"] is candidates
        return {"frozen": True}
    monkeypatch.setattr(pick_planning, "plan_observed_bowl_grasp_stages", consume)
    if preview_mode == "viser":
        result = TaskPreview(None, None, {"pick": {}}).call(
            pick_planning.plan_observed_bowl_grasp_stages, {}, folder=tmp_path,
            kind="pick", frozen_candidates=candidates)
    else:
        result = offsets.plan_real_bowl_grasp_stages({}, output_dir=tmp_path, frozen_candidates=candidates)
    assert result["frozen"]


def test_viser_door_macro_receives_same_compensated_targets(
        observed_scene, tmp_path, offset_file, monkeypatch):
    from gene_agent.realworld.microwave import door_macro
    original_scene = deepcopy(observed_scene)
    config = "data/task_1/realworld/door_strategy.json"
    expected = offsets.build_real_door_skill_targets(observed_scene,
        skill_id="handle_pull", config_path=config)
    monkeypatch.setattr(door_planning, "observed_door_sequence", lambda *a, **k: ("handle_pull",))
    class AtMacro(Exception):
        pass
    def macro(scene, targets, index, **kwargs):
        assert targets["contact_offset"] == expected["contact_offset"]
        for before, after in zip(expected["phases"], targets["phases"], strict=True):
            np.testing.assert_array_equal(before.tcp_pose_world, after.tcp_pose_world)
        raise AtMacro()
    monkeypatch.setattr(door_macro, "plan_door_macro", macro)
    preview = TaskPreview(SimpleNamespace(scene=lambda: observed_scene), object(),
        {"door": {"config_path": config, "max_door_angle_error_rad": .1}})
    with pytest.raises(AtMacro):
        preview.plan_door(SimpleNamespace(name="open_door_first", door_part="open"), tmp_path)
    assert observed_scene == original_scene


@pytest.mark.parametrize("selected_bank", [0, 1, 2])
def test_bowl_stops_at_same_first_successful_bank(monkeypatch, tmp_path, offset_file, selected_bank):
    names = ("object_grid", "shoulder_grid", "opposite_rim")
    banks = tuple((name, ({"candidate_id": name, "T_world_tcp": np.eye(4).tolist()},)) for name in names)
    target = {"candidate_banks": banks, "candidate_parameters": {}}
    monkeypatch.setattr(pick_planning, "_observed_case", lambda *a, **kw: (
        SimpleNamespace(bowl_pose=np.eye(4)), target))
    called = []

    def select(scene, *, frozen_candidates, frozen_parameters, **kwargs):
        name = frozen_parameters["candidate_bank"]
        called.append(name)
        chosen = name if len(called)-1 == selected_bank else None
        return {"candidate_banks": [{"bank": name}], "selected_candidate_id": chosen,
                "grasp_prefix_planned": chosen is not None, "plan": {"stages": []}}

    monkeypatch.setattr(pick_planning, "plan_observed_bowl_grasp_stages", select)
    result = offsets.plan_real_bowl_grasp_stages({}, output_dir=tmp_path/"selection")
    assert called == list(names[:selected_bank+1])
    assert result["grasp_prefix_planned"]
    assert result["selected_candidate_id"] == names[selected_bank]
