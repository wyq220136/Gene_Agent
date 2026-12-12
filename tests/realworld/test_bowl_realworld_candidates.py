"""与 Gene_Agent_new 的独立函数比对；不连接设备、不调用 GPU。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_strategy_alignment import scene, reference_function

from gene_agent.realworld.microwave.bowl_candidates import observed_bowl_candidate_banks
from gene_agent.realworld.microwave.pick_planning import _observed_case
from gene_agent.tasks.policies.microwave_task.planning import grasp
from gene_agent.tasks.policies.microwave_task.planning.bowl_candidates import auto_bowl_grasp_parameters


@pytest.mark.parametrize("yaw", [-120., 0., 77.])
def test_observed_candidate_geometry_and_order_equal_reference(scene, tmp_path, yaw):
    case, _ = _observed_case(scene, tmp_path, generate_candidates=False)
    bowl = case.bowl_pose.copy()
    bowl[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ bowl[:3, :3]
    qpos = case.data.qpos.copy()
    banks, params = observed_bowl_candidate_banks(
        scene, bowl, pose_source="test", model=case.model, data=case.data)
    ref_file = "gene_agent/tasks/policies/microwave_task/simulation_bowl/pick.py"
    namespace = {"np": np}
    anchor = reference_function(ref_file, "anchor_auto_bowl_grasp_parameters", namespace)
    make_banks = reference_function(ref_file, "make_bowl_candidate_banks", namespace)
    arguments = auto_bowl_grasp_parameters(case.model, case.data, case.metadata["robot"])
    _, base = grasp.active_arm_base_reference(case)
    anchored, _ = anchor(bowl, base, arguments)
    reference = make_banks(bowl, arguments, anchored)
    reference += (("opposite_rim", reference[0][1]),)
    assert len(banks[0][1]) == 48
    assert params["depth_m"] == .015
    np.testing.assert_allclose(np.rad2deg(params["tip_y_rad"]), [-35., -40., -30., -45., -25., -21.])
    for (name, candidates), (ref_name, expected) in zip(banks, reference):
        assert name == ref_name
        assert [c["candidate_id"] for c in candidates] == [c["candidate_id"] for c in expected]
        for actual, original in zip(candidates, expected):
            assert actual["pose_source"] == "test"
            assert actual["parameters"] == original["parameters"]
            for frame in ("T_world_tcp", "T_object_tcp", "T_primitive_tcp"):
                np.testing.assert_allclose(actual[frame], original[frame], atol=1e-12, rtol=0)
            np.testing.assert_allclose(bowl @ np.asarray(actual["T_object_tcp"]),
                                       actual["T_world_tcp"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(case.data.qpos, qpos)


@pytest.mark.parametrize("opposite", [False, True])
def test_geometry_filter_and_ranking_equal_reference(scene, tmp_path, opposite):
    case, target = _observed_case(scene, tmp_path)
    _, base = grasp.active_arm_base_reference(case)
    # 隔离参考函数的纯几何依赖，避免导入它的仿真/硬件运行时。
    namespace = dict(vars(grasp))
    original = reference_function(
        "gene_agent/tasks/policies/microwave_task/planning/grasp.py",
        "base_side_bowl_proposals", namespace)
    for _, candidates in target["candidate_banks"]:
        if not candidates:
            continue
        kwargs = dict(object_pose_world=case.bowl_pose, base_position_world=base,
            table_normal_world=case.data.geom("scene_table").xmat.reshape(3, 3)[:, 2],
            opposite_rim=opposite)
        expected = original(candidates, **kwargs)
        actual = grasp.base_side_bowl_proposals(candidates, **kwargs)
        assert [p.candidate_id for p in actual] == [p.candidate_id for p in expected]
        np.testing.assert_allclose([p.tcp_pose_world for p in actual],
                                   [p.tcp_pose_world for p in expected], atol=1e-12, rtol=0)


def test_observed_candidates_do_not_clamp_or_replace_perception(scene, tmp_path):
    case, _ = _observed_case(scene, tmp_path, generate_candidates=False)
    bowl = case.bowl_pose.copy()
    shifted = bowl.copy()
    shifted[2, 3] += .11
    original, _ = observed_bowl_candidate_banks(scene, bowl, pose_source="test",
                                                model=case.model, data=case.data)
    moved, _ = observed_bowl_candidate_banks(scene, shifted, pose_source="test",
                                             model=case.model, data=case.data)
    np.testing.assert_allclose(
        np.asarray([c["T_world_tcp"] for c in moved[0][1]])[:, :3, 3] -
        np.asarray([c["T_world_tcp"] for c in original[0][1]])[:, :3, 3],
        np.tile([0., 0., .11], (48, 1)), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(case.bowl_pose, bowl)


def test_measured_lip_ranking_equal_reference_and_keeps_azimuth_priority(scene, tmp_path):
    case, _ = _observed_case(scene, tmp_path)
    _, base = grasp.active_arm_base_reference(case)
    proposals = grasp.base_side_bowl_proposals(case.candidates,
        object_pose_world=case.bowl_pose, base_position_world=base)
    lip = np.column_stack((.06 + .004 * np.sin(np.arange(36)),
                           np.full(36, .07), np.full(36, .075)))
    original = reference_function(
        "gene_agent/tasks/policies/microwave_task/planning/grasp.py",
        "rank_bowl_pad_engagement", dict(vars(grasp)))
    expected = original(proposals, case.bowl_pose, lip)
    actual = grasp.rank_bowl_pad_engagement(proposals, case.bowl_pose, lip)
    assert [p.candidate_id for p in actual] == [p.candidate_id for p in expected]
    assert list(dict.fromkeys(p.parameters["azimuth_rad"] for p in actual)) == list(
        dict.fromkeys(p.parameters["azimuth_rad"] for p in proposals))
    for item, ref in zip(actual, expected):
        np.testing.assert_allclose(item.parameters["open_pad_depths_below_lip_m"],
                                   ref.parameters["open_pad_depths_below_lip_m"], atol=1e-12, rtol=0)
