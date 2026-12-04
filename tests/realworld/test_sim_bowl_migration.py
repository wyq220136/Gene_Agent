"""真机碗操作的冻结几何、候选优先级及前缀轨迹传递。测试不发送硬件命令。"""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_strategy_alignment import scene
from test_bowl_realworld_candidates import _scene, FAILURE_BOWL_POSES

from gene_agent.realworld.microwave import extract_planning, place_planning, strategy_planning
from gene_agent.realworld.microwave.bowl_candidates import observed_bowl_candidates
from gene_agent.realworld.scene import observed_tcp_pose


def test_shoulder_bank_preserves_calibrated_depth_width_and_adds_distinct_directions():
    bowl = np.array(FAILURE_BOWL_POSES[1])
    primary, first = observed_bowl_candidates(_scene(), bowl, pose_source="recorded")
    backup, other = observed_bowl_candidates(_scene(), bowl, pose_source="recorded", shoulder_world=[0., 0., 0.])
    assert len(primary) == len(backup) == 160
    assert {c["candidate_id"] for c in primary}.isdisjoint(c["candidate_id"] for c in backup)
    for k in ("depths_m", "tip_y_rad", "table_clearance_m", "pregrasp_opening_width_m"):
        assert first[k] == other[k]
    old = np.asarray([c["T_world_tcp"] for c in primary])
    for item in backup:
        assert np.min(np.max(np.abs(old - item["T_world_tcp"]), axis=(1, 2))) > 1e-8


def test_insert_release_projection_only_uses_endpoint_and_measured_hold(scene, monkeypatch):
    frozen = strategy_planning.frozen_geometry(scene)
    original = frozen.data.qpos.copy()
    names = frozen.robot_metadata["joint_groups"]["right"]
    end = SimpleNamespace(joint_names=names, positions_rad=[
        original[frozen.model.joint(n).qposadr[0]] + .01 for n in names])
    bowl = np.asarray(scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    relative = np.linalg.inv(observed_tcp_pose(scene)) @ bowl
    monkeypatch.setattr(mujoco, "mj_step", lambda *a: pytest.fail("physics execution"))
    released = strategy_planning.released_planning_geometry(frozen, end, relative, .05)
    tcp = released.data.site(frozen.robot_metadata["tcp_sites"]["right"])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = tcp.xmat.reshape(3, 3), tcp.xpos
    np.testing.assert_allclose(released.data.body("bowl").xpos, (t @ relative)[:3, 3])
    np.testing.assert_array_equal(frozen.data.qpos, original)


class Stage:
    def __init__(self, name, success, reason="goal_ik_no_solution"):
        self.name, self.status = name, "planned" if success else "failed"
        from gene_agent.motion.model import JointTrajectory
        self.result = SimpleNamespace(success=success, goal_state=None,
            failure=None if success else SimpleNamespace(kind=SimpleNamespace(value=reason)),
            trajectory=JointTrajectory(("j",), (0.,.1), ((0.,),(.25,))))

    def to_dict(self):
        return {"name": self.name, "status": self.status}


@pytest.mark.parametrize("failure,expected", [(None, 1), ("goal_ik_no_solution", 2), ("start_collision", 1)])
def test_extract_entry_fallback_only_for_nominal_ik(scene, tmp_path, monkeypatch, failure, expected):
    profile = extract_planning.load_object_operation_profile(extract_planning._ROOT/"data/task_1", "Bowl_0")
    scene["provenance"]["gripper_widths_m"]["right"] = profile["grasp_pregrasp_opening_width_m"]
    poses = {n: np.eye(4).tolist() for n in extract_planning._NAMES}
    monkeypatch.setattr(extract_planning, "build_observed_bowl_extract_targets", lambda *a, **kw: {
        "keyposes_world_tcp": poses, "target_policy":"nominal", "bowl_pose_world":np.eye(4).tolist(),
        "grasp_offset_world_m":[0., 0., 0.]})
    import gene_agent.tasks.policies.microwave_task.operations.transfer_scene as geometry
    monkeypatch.setattr(geometry, "shoulder_side_extract_targets", lambda *args: [
        ({n:np.eye(4) for n in extract_planning._NAMES[:3]}, {"target_policy":"shoulder"})])
    monkeypatch.setattr(strategy_planning, "without_bowl", lambda scene, *a: scene)
    calls = []
    def plan(scene, name, target, *, start, **kwargs):
        ok = bool(calls) or failure is None
        stage = Stage(name, ok, failure)
        calls.append((name, start, stage))
        return {"success":ok, "stage":stage}
    monkeypatch.setattr(strategy_planning, "plan_stage", plan)
    prefix = extract_planning.plan_observed_bowl_extract_prefix(
        scene, microwave_frame_alignment={}, planner_pool=None, output_dir=tmp_path/"extract")
    assert len(prefix["plan"]["candidate_attempts"]) == expected
    assert prefix["success"] == (failure != "start_collision")
    if prefix["success"]:
        assert calls[-1][1].positions_rad == calls[-2][2].result.trajectory.positions_rad[-1]
        assert prefix["grasp_stage"] is calls[-1][2]


def test_table_rejects_first_successful_preplace_if_descent_fails(scene, tmp_path, monkeypatch):
    pose = np.eye(4)
    pose[:3,:3] = Rotation.from_euler("x",90,degrees=True).as_matrix()
    keyposes = {n:pose.copy() for n in ("preplace","place","retreat")}
    keyposes["preplace"][2,3] += .12
    keyposes["retreat"][2,3] += .04
    monkeypatch.setattr(place_planning, "build_observed_table_place_targets", lambda *a, **kw: {
        "T_tcp_bowl_from_actual_hold": np.eye(4).tolist(), "target_object_pose_world":pose.tolist(),
        "object_goal": {}, "keyposes_world_tcp":{n:p.tolist() for n,p in keyposes.items()}})
    monkeypatch.setattr(place_planning, "prepare_observed_bowl_attachment",
        lambda *a, **kw: {**scene, "planning_attachment_enabled":False, "spheres_tool_m":[]})
    calls = []
    def plan(scene, name, target, *, start, **kw):
        ok = len(calls) != 1
        stage = Stage(name,ok)
        calls.append((name, start, stage))
        return {"success":ok, "stage":stage}
    monkeypatch.setattr(strategy_planning, "plan_stage", plan)
    result = place_planning.plan_observed_table_place_prefix(scene, {},
        current_hold_check=SimpleNamespace(to_dict=lambda: {}), table_height_alignment={},
        planner_pool=None, output_dir=tmp_path/"place")
    assert result["success"]
    assert [c[0] for c in calls] == ["preplace", "place", "preplace", "place"]
    assert result["preplace_stage"] is calls[-2][2] and result["place_stage"] is calls[-1][2]
    assert calls[-1][1].positions_rad == calls[-2][2].result.trajectory.positions_rad[-1]
    assert result["targets"]["object_goal"]["selection"] == "yaw_45"


@pytest.mark.parametrize("primary_ok", [False, True])
def test_capture_then_consume_pick_selection_without_native_replanning(
        primary_ok, scene, tmp_path, monkeypatch):
    from gene_agent.realworld.microwave import macro_planning, pick_planning
    calls = []
    class Plan:
        attempts = ()
        def stage(self, name):
            return SimpleNamespace(status="planned")
        def to_dict(self):
            return {"stages": [], "attempts": [], "selected_candidate_id": self.selected_candidate_id}

    def select(case, settings, *, proposals, linear_path_limits, independent_collision_checks, **kw):
        assert not independent_collision_checks and linear_path_limits is None
        plan = Plan()
        calls.append(proposals[0].candidate_id)
        plan.selected_candidate_id = proposals[0].candidate_id if primary_ok or len(calls) == 2 else None
        return SimpleNamespace(plan=plan, proposals=proposals, strict_snapshot=case.snapshot,
                               contact_snapshot=case.snapshot)
    monkeypatch.setattr(pick_planning, "plan_bowl_grasp_stages", select)
    active = macro_planning.MacroPlans()
    token = macro_planning._ACTIVE.set(active)
    try:
        report = pick_planning.plan_observed_bowl_grasp_stages(scene, output_dir=tmp_path/"preview")
        assert len(calls) == (1 if primary_ok else 2)
        count = len(calls)
        active.mode = "consume"
        replay = pick_planning.plan_observed_bowl_grasp_stages(scene, output_dir=tmp_path/"execute")
        assert replay["selected_candidate_id"] == report["selected_candidate_id"]
        assert replay["macro_plan_reused"] and len(calls) == count
        from pathlib import Path
        assert Path(replay["selection_ref"]).is_file()
    finally:
        macro_planning._ACTIVE.reset(token)


@pytest.mark.parametrize("has_reported_goal", [False, True])
def test_insert_release_fk_uses_dispatched_last_sample(scene, tmp_path, monkeypatch, has_reported_goal):
    from gene_agent.motion.model import JointState, JointTrajectory
    frozen = strategy_planning.frozen_geometry(scene)
    names = tuple(frozen.robot_metadata["joint_groups"]["right"])
    start = tuple(frozen.data.qpos[frozen.model.joint(n).qposadr[0]] for n in names)
    positions = tuple(q + .012 for q in start)
    trajectory = JointTrajectory(names, (0., .1), (start, positions))
    goal = JointState(names, start) if has_reported_goal else None
    result = SimpleNamespace(trajectory=trajectory, goal_state=goal)
    family = {"targets": {name: np.eye(4) for name in ("preplace","insert","retreat_1","retreat_2")}}
    captured_bowl = []
    def plan(current_scene, sequence, **kwargs):
        if sequence[0][0] == "retreat_lift":
            captured_bowl.append(current_scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
        return {"success":True, "rows":[], "stages":{name: SimpleNamespace(result=result) for name,_ in sequence}}
    monkeypatch.setattr(strategy_planning, "plan_sequence", plan)
    monkeypatch.setattr(strategy_planning, "raise_retreat_for_released_pad_clearance", lambda *a, **kw: (
        {**family["targets"], "retreat_lift":np.eye(4)}, {}))
    outcome = strategy_planning.screen_insert(scene, {**scene,"spheres_tool_m":[]}, [family],
                                               planner_pool=None, output=tmp_path/"insert")
    assert outcome["success"] and len(captured_bowl) == 1
    for name,q in zip(names, positions):
        frozen.data.qpos[frozen.model.joint(name).qposadr[0]] = q
    mujoco.mj_forward(frozen.model, frozen.data)
    tcp = frozen.data.site(frozen.robot_metadata["tcp_sites"]["right"])
    endpoint = np.eye(4)
    endpoint[:3,:3], endpoint[:3,3] = tcp.xmat.reshape(3,3), tcp.xpos
    measured = np.asarray(scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    np.testing.assert_allclose(captured_bowl[0], endpoint @ np.linalg.inv(observed_tcp_pose(scene)) @ measured,
                               atol=1e-12)


def test_lift_uses_current_joint_sample_when_executed_approach_has_no_goal(scene, tmp_path, monkeypatch):
    import hashlib
    from gene_agent.motion.model import (JointState, JointTrajectory, CollisionPolicy, PoseTarget,
        MotionRequest, MotionResult, MotionOperation, PlannerMode, PlanningSceneRef)
    from gene_agent.realworld.microwave import pick_planning as pick
    from gene_agent.skills.runtime.planning import SkillStage
    names = tuple(scene["robot_metadata"]["joint_groups"]["right"])
    measured = JointState(names, tuple(scene["provenance"]["joint_positions_by_group_rad"]["right"]))
    endpoint = tuple(q + .02 for q in measured.positions_rad)
    target = PoseTarget("world_tcp", observed_tcp_pose(scene))
    ref = PlanningSceneRef(1,scene["snapshot"]["snapshot_sha256"],"full_world")
    request = MotionRequest("approach",MotionOperation.LINEAR_TCP,"right",measured,target,ref,CollisionPolicy())
    result = MotionResult("approach",MotionOperation.LINEAR_TCP,True,"curobo",PlannerMode.CUDA_GRAPH_BENCHMARK,
        .1, trajectory=JointTrajectory(names,(0.,.1),(measured.positions_rad,endpoint)))
    approach = SkillStage("approach","planned",target,request,result).to_dict()
    selection = {"selected_candidate_id":"test", "skill_profile":pick.BOWL_AUTO_GRASP_PROFILE,
        "skill_profile_sha256":hashlib.sha256(pick._PROFILE_PATH.read_bytes()).hexdigest(),
        "plan":{"stages":[SkillStage("open","planned").to_dict(),SkillStage("pregrasp","planned",target).to_dict(),
                           approach,SkillStage("close","planned").to_dict()]},
        "right_arm_base_position_world":[0.,0.,0.]}
    check = {"source":"offline_fixture","status":"pass"}
    grasp = {"selected_candidate_id":"test", "execute":True, "status":"executed", "grasp_success":True,
        "physical_grasp_check":check,"stages":[{"stage":"approach","status":"executed","plan":{"stage":approach}}]}
    attachment = {**scene,"physical_hold_evidence":check,"base_collision_snapshot_sha256":ref.snapshot_sha256,
        "spheres_tool_m":[]}
    monkeypatch.setattr(pick,"prepare_plan_only_context",lambda *a,**kw: {
        "planner":SimpleNamespace(fk=lambda state:target.matrix),"start":measured,"scene":ref,
        "planner_cache_hit":False,"planner_setup_duration_s":0.})
    calls = []
    def lift(self, planner, initial, context, settings, *, candidate_poses):
        calls.append((initial.stage("approach").result.goal_state, context.start))
        assert len(candidate_poses) > 0
        return SimpleNamespace(stage=lambda _:SkillStage("lift","planned"),to_dict=lambda:{})
    monkeypatch.setattr(pick.PickSkill,"plan_visual_retreat",lift)
    planned = pick.plan_observed_bowl_lift(scene,selection,grasp,attachment,planner_pool=None,output_dir=tmp_path/"lift")
    assert result.goal_state is None and endpoint != measured.positions_rad
    assert planned["success"] and calls == [(measured, measured)]
