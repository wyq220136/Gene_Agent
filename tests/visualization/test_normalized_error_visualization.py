"""公共 MotionResult 失败进入 Viser；缺少候选时不生成假轨迹。"""
import json

import numpy as np
from PIL import Image

from gene_agent.feedback.failure_archive import FailureArchive
from gene_agent.motion.model import (JointState, MotionFailure, MotionOperation, MotionRequest,
                                    MotionResult, PlanningSceneRef, PoseTarget)
from gene_agent.visualization.error_visualization import link_viser_capture
from gene_agent.visualization.realworld_failed_plans import failed_plan_entries, viewer_failures


def make_failure(root, full):
    req = MotionRequest("handle_pull/02_grasp", MotionOperation.PLAN, "right",
                        JointState(("q",), (0.,)), PoseTarget("world_tcp", np.eye(4)),
                        PlanningSceneRef(0, "snapshot", "offline"))
    detail = {"failure_category": "goal_ik_no_solution", "ik_diagnostic": {
        "seed_count": 1, "successful_seed_count": 0, "selected_seed_index": 0,
        "seeds": [{"index": 0, "success": False, "joint_positions_rad": [.2],
                   "position_error_m": .03, "rotation_error_rad": .1,
                   "fk_tcp_pose_world": np.eye(4).tolist()}]}}
    result = MotionResult(req.request_id, req.operation, False, "curobo", req.planner_mode, .1,
                          failure=MotionFailure("goal_ik_no_solution", "bounded IK failure", details=detail))
    archive = FailureArchive(root)
    ref = "motion_results/failure.json" if full else None
    if full:
        (root / "motion_results").mkdir()
        (root / ref).write_text(json.dumps(result.to_dict()))
    (root / 'context.json').write_text(json.dumps({'snapshot': {'snapshot_sha256': 'snapshot', 'qpos_snapshot': [0.]}}))
    archive.record(req, result, source_ref=ref, request_ref='context.json', full=full)
    index = archive.finish({"status": "failed", "first_failure": {
        "code": "door_planning_failed", "phase_id": "handle_pull/02_grasp"}})
    return index


def test_common_motion_result_displays_recorded_ik_candidate_and_shared_error_id(tmp_path):
    index = make_failure(tmp_path, full=True)
    rows = viewer_failures(tmp_path, [])
    assert len(rows) == 1
    assert rows[0]["error_id"] == index["primary_error_id"]
    assert rows[0]['qpos_snapshot'] == [0.]
    entries = failed_plan_entries(tmp_path, rows)
    assert [entry["entry_kind"] for entry in entries] == ["failed_target", "failed_candidate"]
    assert entries[1]["positions_rad"].shape == (1, 1)
    assert entries[1]["error_id"] == index["primary_error_id"]


def test_lightweight_candidate_index_displays_target_but_never_invents_path(tmp_path):
    make_failure(tmp_path, full=False)
    entries = failed_plan_entries(tmp_path, viewer_failures(tmp_path, []))
    assert len(entries) == 1 and entries[0]["entry_kind"] == "failed_target"
    assert "positions_rad" not in entries[0]


def test_actual_saved_viser_capture_is_linked_without_touching_planner_result(tmp_path):
    index = make_failure(tmp_path, full=True)
    raw = tmp_path / "motion_results/failure.json"
    before = raw.read_bytes()
    image = tmp_path / "visualizations/viser/overview.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), (220, 230, 240)).save(image)
    record = {"error_id": index["primary_error_id"], "source": "viser_reconstruction", "camera_view": "overview"}
    image.with_suffix(".json").write_text(json.dumps(record))
    link_viser_capture(tmp_path, record, image)
    updated = json.loads((tmp_path / "failure_index.json").read_text())
    visual = updated["errors"][0]["visualization"]
    assert visual["status"] == "available"
    assert visual["artifacts"][0]["source"] == "viser_reconstruction"
    assert visual["artifacts"][0]["ref"] == "visualizations/viser/overview.png"
    assert raw.read_bytes() == before


def test_failure_view_preserves_gripper_and_other_joints_from_phase_snapshot():
    import mujoco
    from types import SimpleNamespace
    from gene_agent.visualization.realworld_dashboard import RealworldDashboard
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint name="q"/>
      <geom size=".01" mass="1"/><body><joint name="gripper" type="slide"/>
      <geom size=".01" mass="1"/></body></body></worldbody></mujoco>''')
    app=RealworldDashboard.__new__(RealworldDashboard)
    app.model=model;app.dynamic_data=mujoco.MjData(model);app.base_qpos=np.zeros(2)
    app.failures=[dict(phase_id='grasp',result_ref='result.json',summary={},start_joint_names=['q'],
                      selected_joint_positions_rad=[.4],qpos_snapshot=[.1,.5])]
    app.failure_select=SimpleNamespace(value='000 · grasp');app.failure_candidate=SimpleNamespace(value=True)
    app.failure_info=SimpleNamespace(content='');app.timeline=SimpleNamespace(frames=[])
    app.dynamic_handles=[];app.frame=SimpleNamespace(value=0);app.server=SimpleNamespace(scene=object())
    app.robot=SimpleNamespace(update_visuals=lambda data:None);app.robot_root=SimpleNamespace(visible=False)
    app._failure()
    np.testing.assert_allclose(app.dynamic_data.qpos,[.4,.5])
    assert app._failure_qpos_snapshot_used
