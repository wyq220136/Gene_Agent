"""真机与 Viser 补偿、生产几何筛选和回溯；不调用 SDK 或 GPU 规划。"""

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
from gene_agent.knowledge.geometry import load_concept
from gene_agent.tasks.policies.microwave_task.planning import grasp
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
    ring = load_concept("assets/objects/bowl_concept.json", part_name="bowl_rim").concept
    assert not np.allclose(world_delta, [.002, -.003, .005])
    for (_, before), (after, bowl_pose, _, _) in zip(baseline, calls, strict=True):
        np.testing.assert_array_equal(bowl_pose, case.bowl_pose)
        for a, b in zip(before, after, strict=True):
            assert a["candidate_id"] == b["candidate_id"]
            np.testing.assert_allclose(np.array(b["T_world_tcp"])[:3, 3]-np.array(a["T_world_tcp"])[:3, 3],
                                       world_delta, atol=1e-12)
            np.testing.assert_array_equal(np.array(a["T_world_tcp"])[:3, :3], np.array(b["T_world_tcp"])[:3, :3])
            np.testing.assert_allclose(case.bowl_pose @ b["T_object_tcp"], b["T_world_tcp"], atol=1e-12)
            np.testing.assert_allclose(case.bowl_pose @ ring.pose_in_object @ b["T_primitive_tcp"],
                                       b["T_world_tcp"], atol=1e-12)
            assert a["parameters"] == {k: v for k, v in b["parameters"].items()
                                       if k != "contact_azimuth_rad"}
            assert "contact_azimuth_rad" in b["parameters"]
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


def _plan_entry(mode, scene, output):
    if mode == "viser":
        return TaskPreview(None, None, {"pick": {}}).call(
            pick_planning.plan_observed_bowl_grasp_stages, scene, folder=output, kind="pick")
    if mode == "uncompensated":
        return pick_planning.plan_observed_bowl_grasp_stages(scene, output_dir=output)
    return offsets.plan_real_bowl_grasp_stages(scene, output_dir=output)


def test_zero_offset_preserves_original_geometry_order(observed_scene, tmp_path):
    case, target = pick_planning._observed_case(observed_scene, tmp_path)
    _, base, normal = pick_planning._selection_geometry(case)
    for name, candidates in target["candidate_banks"]:
        options = dict(object_pose_world=case.bowl_pose, base_position_world=base,
                       table_normal_world=normal, opposite_rim=name == "opposite_rim")
        expected = grasp.base_side_bowl_proposals(candidates, **options)
        unchanged = offsets._compensated_bowl_candidates(candidates, case.bowl_pose, np.zeros(3))
        actual = grasp.base_side_bowl_proposals(unchanged, **options)
        assert [p.candidate_id for p in actual] == [p.candidate_id for p in expected]
        assert all(a["parameters"] == b["parameters"] for a, b in zip(candidates, unchanged))


@pytest.mark.parametrize("mode", ["real", "viser", "uncompensated"])
@pytest.mark.parametrize("all_empty", [False, True])
def test_empty_geometry_bank_backtracks_with_production_screen(
        observed_scene, tmp_path, monkeypatch, mode, all_empty):
    original_case = pick_planning._observed_case
    visited = []
    actual_select = pick_planning.plan_bowl_grasp_stages

    def case_with_empty_bank(*args, **kwargs):
        case, target = original_case(*args, **kwargs)
        if kwargs.get("generate_candidates", True):
            banks = []
            for index, (name, candidates) in enumerate(target["candidate_banks"]):
                # 实际目标远离碗沿；让生产几何筛选淘汰，不伪造筛选返回值。
                if all_empty or index == 0:
                    candidates = offsets._compensated_bowl_candidates(
                        candidates, case.bowl_pose, np.array([0., 0., 1.]))
                banks.append((name, candidates))
            target["candidate_banks"] = tuple(banks)
        return case, target

    def observe_selection(case, *args, **kwargs):
        visited.append(case.output_dir.name)
        return actual_select(case, *args, **kwargs)

    class ReachedPlanner(Exception):
        pass

    def stop_at_planner(**kwargs):
        if all_empty:
            pytest.fail("全几何淘汰时不应构造规划器")
        raise ReachedPlanner()

    monkeypatch.setattr(pick_planning, "_observed_case", case_with_empty_bank)
    monkeypatch.setattr(pick_planning, "plan_bowl_grasp_stages", observe_selection)
    monkeypatch.setattr(grasp, "create_planner", stop_at_planner)
    output = tmp_path / mode
    expected_error = grasp.NoBowlGraspCandidates if all_empty else ReachedPlanner
    with pytest.raises(expected_error):
        _plan_entry(mode, observed_scene, output)
    assert visited == (["object_grid", "shoulder_grid", "opposite_rim"]
                       if all_empty else ["object_grid", "shoulder_grid"])
    if all_empty:
        evidence = json.loads((output / "candidate_selection.json").read_text())
        assert len(evidence["candidate_banks"]) == 3
        assert all(b["eligible_candidate_count"] == 0 for b in evidence["candidate_banks"])
        assert all(b["failure_stage"] == "grasp_geometry" for b in evidence["candidate_banks"])


@pytest.mark.parametrize("mode", ["real", "viser"])
def test_offset_entry_reaches_planner_through_actual_geometry(
        observed_scene, tmp_path, monkeypatch, mode):
    class ReachedPlanner(Exception):
        pass

    def stop_at_planner(**kwargs):
        raise ReachedPlanner()

    # 只在GPU构造边界中止；候选生成、补偿、几何筛选及快照全部保留生产实现。
    monkeypatch.setattr(grasp, "create_planner", stop_at_planner)
    with pytest.raises(ReachedPlanner):
        _plan_entry(mode, observed_scene, tmp_path / mode)


@pytest.mark.parametrize("mode", ["real", "viser", "uncompensated"])
def test_invalid_geometry_configuration_is_not_swallowed(
        observed_scene, tmp_path, monkeypatch, mode):
    def invalid(*args, **kwargs):
        raise ValueError("Bowl 候选接触支点必须是有限三维向量")

    monkeypatch.setattr(pick_planning, "plan_bowl_grasp_stages", invalid)
    with pytest.raises(ValueError, match="接触支点"):
        _plan_entry(mode, observed_scene, tmp_path / mode)


@pytest.mark.parametrize("tangent_m,radial_m,height_m,accepted", [
    (.005, 0., 0., True), (-.005, 0., 0., True),
    (0., .015, 0., False), (0., -.015, 0., False),
    (.04, 0., 0., False), (0., 0., .04, False),
])
def test_actual_contact_geometry_after_offset_keeps_physical_limits(
        observed_scene, tmp_path, tangent_m, radial_m, height_m, accepted):
    case, _ = pick_planning._observed_case(observed_scene, tmp_path)
    _, base, normal = pick_planning._selection_geometry(case)
    original = pick_planning._bowl_proposals(case)[0]
    ring = load_concept("assets/objects/bowl_concept.json", part_name="bowl_rim").concept
    ring_world = case.bowl_pose @ ring.pose_in_object
    contact = original.tcp_pose_world[:3, 3] + original.tcp_pose_world[:3, :3] @ np.asarray(
        original.parameters["tilt_pivot_tcp_m"])
    axis = ring_world[:3, 2]
    radial = contact - ring_world[:3, 3]
    radial -= float(radial @ axis) * axis
    radial /= np.linalg.norm(radial)
    tangent = np.cross(axis, radial)
    delta = tangent_m * tangent + radial_m * radial + height_m * axis
    candidate, = offsets._compensated_bowl_candidates(({
        "candidate_id": original.candidate_id, "T_world_tcp": original.tcp_pose_world.tolist(),
        "parameters": dict(original.parameters)},), case.bowl_pose, delta)
    options = dict(object_pose_world=case.bowl_pose, base_position_world=base, table_normal_world=normal)
    if not accepted:
        with pytest.raises(grasp.NoBowlGraspCandidates):
            grasp.base_side_bowl_proposals((candidate,), **options)
        return
    proposal, = grasp.base_side_bowl_proposals((candidate,), **options)
    metrics = grasp.bowl_grasp_geometry_metrics(proposal, **options)
    np.testing.assert_allclose(proposal.tcp_pose_world[:3, 3], original.tcp_pose_world[:3, 3] + delta)
    assert metrics["rim_straddled"]
    assert metrics["contact_tangent_error_m"] < 1e-12
    assert metrics["contact_radius_m"] == pytest.approx(np.linalg.norm(
        contact - ring_world[:3, 3] + delta -
        float((contact - ring_world[:3, 3] + delta) @ axis) * axis))
    # azimuth 是生成标签；实际接触方位已改变，仍从新TCP而非旧标签计算证据。
    assert metrics["contact_azimuth_rad"] != pytest.approx(proposal.parameters["azimuth_rad"], abs=.01)
