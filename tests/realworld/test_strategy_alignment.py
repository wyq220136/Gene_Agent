"""固定输入下比对迁移前后的策略；只运行几何与mock，不推进物理或调用GPU。"""
import ast
import os
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from gene_agent.motion.model import PoseTarget
from gene_agent.realworld.microwave import strategy_planning as planning
from gene_agent.tasks.policies.microwave_task.operations import transfer_scene as geometry
from gene_agent.tasks.policies.microwave_task.operations.transfer_scene import actual_bowl_extract_targets
from gene_agent.realworld.microwave.scene import build_observed_collision_scene

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(os.environ.get("GENE_AGENT_NEW_REFERENCE", str(ROOT.parent/"Gene_Agent_new")))

@pytest.fixture
def scene(tmp_path):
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
        door_angle_rad=np.pi/2, knob_angle_rad=.1,
        turntable_height_offset_m=0., microwave_floor_height_offset_m=0.,
        active_group="right", output_dir=tmp_path/"initial")

def reference_function(file, name, namespace):
    if not REFERENCE.exists():
        pytest.skip("设置GENE_AGENT_NEW_REFERENCE以运行独立参考比对")
    text = (REFERENCE/file).read_text()
    node = next(n for n in ast.parse(text).body
                if isinstance(n, ast.FunctionDef) and n.name==name)
    code = "\n".join(text.splitlines()[node.lineno-1:node.end_lineno])
    exec(compile(code, str(REFERENCE/file), "exec"), namespace)
    return namespace[name]

def compare(left, right):
    if isinstance(left, dict):
        assert left.keys()==right.keys()
        for key in left:
            compare(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left)==len(right)
        for x,y in zip(left,right):
            compare(x,y)
    elif isinstance(left, np.ndarray):
        np.testing.assert_allclose(left,right,atol=1e-12,rtol=0)
    elif isinstance(left, (float, np.floating)):
        assert left==pytest.approx(right,abs=1e-12)
    else:
        assert left==right

@pytest.mark.parametrize("yaw", [-120., 0., 77.])
def test_extract_targets_equal_reference_and_follow_object_translation(yaw):
    import gene_agent.knowledge as knowledge
    bowl=np.eye(4)
    bowl[:3,:3]=Rotation.from_euler("zx", [yaw,90],degrees=True).as_matrix()
    bowl[:3,3]=[.42,.35,.1]
    tcp=np.eye(4); tcp[:3,3]=[.3,.2,.2]
    pad=tcp[:3,3]+[.01,0,.05]
    namespace={"np":np,"bowl_grasp_candidates":knowledge.bowl_grasp_candidates,
               "bowl_azimuth_for_world_approach":knowledge.bowl_azimuth_for_world_approach}
    original=reference_function(
        "gene_agent/tasks/policies/microwave_task/operations/extract.py",
        "actual_bowl_extract_targets",namespace)
    actual=actual_bowl_extract_targets(bowl,tcp,pad,[1,0,0])
    compare(actual,original(bowl,tcp,pad,[1,0,0]))
    shifted=bowl.copy(); shifted[:3,3]+=[.01,-.02,.005]
    moved=actual_bowl_extract_targets(shifted,tcp,pad,[1,0,0])[0]
    for name in moved:
        np.testing.assert_allclose(moved[name][:3,3]-actual[0][name][:3,3],
                                  [.01,-.02,.005],atol=1e-12)

def test_nominal_insert_candidate_order_and_targets_equal_reference(scene):
    if not REFERENCE.exists():
        pytest.skip("缺少独立参考目录")
    frozen=planning.frozen_geometry(scene)
    from gene_agent.realworld.scene import observed_tcp_pose
    bowl=np.asarray(scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    tcp_bowl=np.linalg.inv(observed_tcp_pose(scene))@bowl
    path=REFERENCE/"gene_agent/tasks/policies/microwave_task/simulation_bowl/insert.py"
    source=path.read_text()
    # 以语义边界抽取纯目标生成段，避免仿真函数增删行后切进另一段代码。
    start=source.index('    microwave_body = runtime.data.body("microwave")',
                       source.index('def run_physical_insert_bowl('))
    # 参考仓后续为独立的转盘支撑和 link_7 修正策略，仅比较共享的原始目标。
    end=source.index('    from gene_agent.motion.curobo.core import load_realman_motion_config',start)
    original_code=("\ndef original(runtime, world_bowl, tcp_bowl, *, "
        "insert_depth_offset_m=.02, insert_tcp_table_angle_max_deg=70., "
        "insert_max_bowl_tilt_deg=14., retreat_clearance_margin_m=.005,"
        "retreat_rotation_local_deg=(0.,0.,0.)):\n"
        +source[start:end]+"\n    return candidate_families\n")
    namespace=dict(vars(geometry))
    exec(compile(original_code,str(path),"exec"),namespace)
    original=namespace["original"](frozen,bowl,tcp_bowl)
    actual=geometry.insert_candidate_families(frozen,bowl,tcp_bowl)
    nominal = [{k:v for k,v in f.items() if k != "clearance_policy"}
               for f in actual if "held_turn" not in f and not f["clearance_policy"]["adjusted"]
               and "lateral_shift_m" not in f["orientation_policy"]
               and "terminal_yaw_offset_deg" not in f["orientation_policy"]]
    compare(nominal,original)
    assert len(actual)>=3
    first_turn=next(i for i,f in enumerate(actual) if "held_turn" in f)
    assert first_turn>0 and all("held_turn" not in f for f in actual[:first_turn])

def test_nominal_table_target_equal_reference_before_sim_only_contact_sweep(scene):
    if not REFERENCE.exists():
        pytest.skip("缺少独立参考目录")
    frozen=planning.frozen_geometry(scene)
    from gene_agent.realworld.scene import observed_tcp_pose
    bowl=np.asarray(scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    tcp=observed_tcp_pose(scene)
    config=REFERENCE/"data/task_1/simulation/physical_table_place.json"
    options=json.loads(config.read_text())["object_goal"]
    from gene_agent.skills.library.transfer.planning.placement import PlacementTargets
    namespace={"np":np,"json":json,"mujoco":__import__("mujoco"),
        "PoseTarget":PoseTarget,"PlacementTargets":PlacementTargets,
        "PHYSICAL_PLACE_CONFIG":config,
        # 比较两路径共同的目标生成，不把独立仿真接触扫描搬进真机。
        "_clear_table_column":lambda runtime, nominal, attachment, margin: (nominal, {})}
    original=reference_function(
        "gene_agent/tasks/policies/microwave_task/simulation_bowl/place.py",
        "_object_relative_table_target",namespace)
    profile={"microwave_from_placed_object":np.eye(4)}
    old=SimpleNamespace(grasp=PoseTarget("world_tcp",np.eye(4)))
    expected=original(frozen,PoseTarget("world_tcp",np.eye(4)),old,np.eye(4),profile,bowl,tcp)
    actual=geometry.object_relative_table_target(frozen,options,bowl,tcp)
    np.testing.assert_allclose(actual[0],expected[0].matrix,atol=1e-12)
    np.testing.assert_allclose(actual[1],expected[1],atol=1e-12)
    for key in actual[2]:
        compare(actual[2][key],expected[2][key])
    goal=actual[0]@actual[1]
    np.testing.assert_allclose(goal[:3,1],[0,0,1],atol=1e-12)


@pytest.mark.parametrize("angles", [(2., -3., 40.), (-5., 4., -65.)])
def test_tilted_microwave_insertion_keeps_horizontal_direction(scene, monkeypatch, angles):
    import mujoco
    from gene_agent.realworld.scene import observed_tcp_pose
    frozen = planning.frozen_geometry(scene)
    body = frozen.model.body("microwave")
    quaternion = Rotation.from_euler("xyz", angles, degrees=True).as_quat()
    frozen.model.body_quat[body.id] = quaternion[[3, 0, 1, 2]]
    mujoco.mj_forward(frozen.model, frozen.data)
    pose = np.eye(4)
    pose[:3, :3] = frozen.data.body("microwave").xmat.reshape(3, 3)
    pose[:3, 3] = frozen.data.body("microwave").xpos
    inward = geometry.horizontal_insert_direction(pose)
    assert inward[2] == 0.
    assert np.linalg.norm(inward) == pytest.approx(1.)
    np.testing.assert_allclose(inward[:2], pose[:2, 1] / np.linalg.norm(pose[:2, 1]))
    directions = []
    original = geometry.object_relative_insert_targets
    def capture(goal, attachment, direction):
        directions.append(direction.copy())
        return original(goal, attachment, direction)
    monkeypatch.setattr(geometry, "object_relative_insert_targets", capture)
    bowl = np.asarray(scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    relation = np.linalg.inv(observed_tcp_pose(scene)) @ bowl
    families = geometry.insert_candidate_families(frozen, bowl, relation)
    assert families and directions
    for direction in directions:
        np.testing.assert_allclose(direction, inward)
    for family in families:
        targets = family["targets"]
        delta = targets["insert"][:3, 3] - targets["preplace"][:3, 3]
        # 炉外准备点仍保留原有 40mm 净空；柜体倾斜不会再叠加竖直漂移。
        assert delta[2] == pytest.approx(-.04, abs=1e-12)
        np.testing.assert_allclose(delta[:2], inward[:2] * .16, atol=1e-12)

def test_geometry_adapter_has_no_execution_or_step_interface(scene):
    frozen=planning.frozen_geometry(scene)
    for name in ("step","execute","attach_simulation_object"):
        assert not hasattr(frozen,name)
    original=frozen.data.qpos.copy()
    copy=frozen.copy_data();copy.qpos[:]=0.
    np.testing.assert_array_equal(frozen.data.qpos,original)
    assert scene["provenance"]["physics_stepped"] is False

def test_clearance_uses_released_tool_and_separates_nominal_from_adjusted(scene,monkeypatch):
    from gene_agent.realworld.scene import observed_tcp_pose
    frozen = planning.frozen_geometry(scene)
    qpos = frozen.data.qpos.copy()
    bowl = np.asarray(scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    relation = np.linalg.inv(observed_tcp_pose(scene)) @ bowl
    envelopes = []
    def clearance(goal, tcp_bowl, inward, spheres, *args, **kwargs):
        if len(spheres) == 65:
            envelopes.append(np.asarray(spheres))
        adjusted = goal.copy()
        adjusted[:3,3] -= .002 * inward
        return adjusted, dict(initial_expanded_ceiling_gap_m=-.001, adjusted=True,
                              adjusted_expanded_ceiling_gap_m=.001, feasible=True, outward_distance_m=.002)
    monkeypatch.setattr(geometry, "clearance_adjusted_insert_goal", clearance)
    for width in (.04, planning.release_width(frozen.robot_metadata)):
        families = geometry.insert_candidate_families(frozen, bowl, relation, release_width_m=width)
        policies = [f["clearance_policy"] for f in families]
        assert {p["feasible"] for p in policies} == {True, False}
        assert all(p["feasible"] == p["adjusted"] and p["release_width_m"] == width for p in policies)
    # 当前右臂冻结资产含腕、相机、夹爪底座及动态双指。
    assert envelopes[0].shape == envelopes[-1].shape == (65, 4)
    assert not np.allclose(envelopes[0], envelopes[-1])
    np.testing.assert_array_equal(qpos, frozen.data.qpos)


@pytest.mark.parametrize("stage,invalid", [("retreat_lift", True), ("retreat_1", False), ("retreat_2", False)])
def test_only_first_retreat_start_is_shared(stage,invalid):
    metrics = {"failure_evidence": {"classification": "confirmed_invalid_start"}}
    assert planning.invalid_retreat_start({"failure_stage": stage,
        "rows": [{"stage": {"result": {"metrics": metrics}}}]}) is invalid


@pytest.mark.parametrize("invalid_start", [False, True, "height"])
def test_full_insert_screen_retries_after_retreat_planning_failure(scene,tmp_path,monkeypatch,invalid_start):
    cabinet = np.asarray(scene["provenance"]["aligned_object_poses_world"][
        "Microwave/Microwave_0"]).copy()
    cabinet[:3, :3] = Rotation.from_euler("xyz", [3., -2., 35.], degrees=True).as_matrix()
    scene["provenance"]["aligned_object_poses_world"]["Microwave/Microwave_0"] = cabinet.tolist()
    held = ("preplace", "insert")
    retreat = ("retreat_lift", "retreat_1", "retreat_2")
    families = [{"targets": {n: np.eye(4) for n in (*held, *retreat)}, "object_goal":np.eye(4)}
                for _ in range(2)]
    frozen = planning.frozen_geometry(scene)
    names = frozen.robot_metadata["joint_groups"]["right"]
    end = SimpleNamespace(joint_names=names, positions_rad=[
        frozen.data.qpos[frozen.model.joint(n).qposadr[0]] for n in names])
    from gene_agent.motion.model import JointTrajectory
    q = tuple(end.positions_rad)
    trajectory = JointTrajectory(tuple(names), (0., .1), (q, q))
    stage = SimpleNamespace(result=SimpleNamespace(trajectory=trajectory, goal_state=None), details={})
    calls = []
    def sequence(current, sequence, **kwargs):
        stages = tuple(n for n,_ in sequence)
        calls.append(stages)
        ok = stages == held or calls.count(held) == 2
        return {"success":ok,"rows": [], "stages":{n:stage for n in stages}}
    monkeypatch.setattr(planning,"plan_sequence",sequence)
    checks = []
    def preflight(current, **kwargs):
        checks.append(current["snapshot"])
        assert checks[-1]["prediction_ceiling_clearance_margin_m"] == pytest.approx(.005)
        assert checks[-1]["gripper_snapshot"]["width_m"] == pytest.approx(planning.release_width(frozen.robot_metadata))
        return {"valid": not (invalid_start is True and len(checks) == 1)}
    monkeypatch.setattr(planning, "check_release_start", preflight)
    # 目标估计有 1 mm 重叠，实际插入末帧却通过。首选失败后必须回到此候选。
    families[0]["clearance_policy"] = {"feasible": False, "initial_expanded_ceiling_gap_m": -.001,
                                        "release_width_m": .0792}
    directions = []
    def clearance(model, data, metadata, targets, direction, **kwargs):
        if invalid_start == "height" and len(checks) == 1:
            raise geometry.InsufficientRetreatClearance("insufficient lift")
        directions.append(np.asarray(direction).copy())
        return families[1]["targets"], {"outward_fraction": kwargs["outward_fraction"]}
    monkeypatch.setattr(planning,"raise_retreat_for_released_pad_clearance", clearance)
    attachment={**scene,"spheres_tool_m":[[0.,0.,0.,.01]]}
    result=planning.screen_insert(scene,attachment,families,planner_pool=object(),output=tmp_path/"screen")
    assert result["success"] and result["index"] == 0
    assert len(checks) == 2
    attempts = 0 if invalid_start else len(planning.RETREAT_FRACTIONS)
    assert calls == [held, *([retreat] * attempts), held, retreat]
    first, selected = result["candidate_screen"]
    assert [first["index"], selected["index"]] == [1, 0]
    assert first["retreat_candidate_count"] == attempts
    saved = json.loads((tmp_path/"screen/insert_sequence_screen.json").read_text())
    assert saved["candidate_screen"] == result["candidate_screen"]
    if invalid_start == "height":
        assert first["failure_stages"][0]["failure"]["kind"] == "insufficient_retreat_clearance"
    if invalid_start is True:
        evidence = Path(first["failure_stages"][0]["failure"]["evidence_ref"])
        assert json.loads(evidence.read_text())["valid"] is False
        assert first["failure_stages"][0]["failure"]["kind"] == "confirmed_invalid_start"
    assert all(row["release_state_source"] == "insert_endpoint_fk_and_observed_attachment"
               for row in (first, selected))
    assert len(directions) == attempts + 1
    for direction in directions:
        np.testing.assert_array_equal(direction, cabinet[:3, 1])


def test_sdk_tcp_uses_same_sampled_joints_once_without_model_fk():
    from gene_agent.realworld.state_sampling import RobotStateSampler
    from gene_agent.motion.model import JointState
    calls=[]
    class Arm:
        def read_joint_state(self):
            calls.append("joints")
            return JointState(tuple("j"+str(i) for i in range(7)),tuple(.1 for _ in range(7)))
        def tcp_pose_from_sdk_fk(self,q):
            calls.append(("vendor_fk",tuple(q)))
            pose=np.eye(4);pose[:3,3]=[.1,.2,.3];return pose
    class Gripper:
        def read_width_m(self):return .04
    sampler=RobotStateSampler({"left":Arm(),"right":Arm()},
        {"left":Gripper(),"right":Gripper()})
    try:
        with sampler.sample() as pending:
            samples=pending.result()
        assert calls.count("joints")==2
        assert sum(isinstance(c,tuple) and c[0]=="vendor_fk" for c in calls)==2
        np.testing.assert_allclose(samples["right"]["tcp_pose_sdk"],[
            [1,0,0,.1],[0,1,0,.2],[0,0,1,.3],[0,0,0,1]])
    finally:sampler.close()

def test_live_tcp_cannot_fall_back_to_model_fk(monkeypatch):
    from gene_agent.realworld.scene import observed_tcp_pose
    measured=np.eye(4);measured[:3,3]=[.3,.2,.1]
    value={"snapshot":{"active_group":"right"},"provenance":{
        "live_state":{},"tcp_poses_world":{"right":measured.tolist()}}}
    np.testing.assert_allclose(observed_tcp_pose(value),measured)
    value["provenance"]["tcp_poses_world"].clear()
    with pytest.raises(ValueError,match="SDK TCP"):
        observed_tcp_pose(value)

def test_real_insert_executes_clearance_lift_from_actual_feedback(tmp_path,monkeypatch):
    from gene_agent.realworld.microwave import insert as module,attachment as attachments
    from gene_agent.tasks.checks import CheckResult
    from gene_agent.skills.runtime.planning import SkillStage
    import gene_agent.realworld.microwave.strategy_planning as planner
    action=[];reads=[]
    from gene_agent.motion.model import MotionRequest, MotionOperation, PlanningSceneRef, JointState, CollisionPolicy
    def stage(name):
        req = MotionRequest(name, MotionOperation.PLAN if name in {"preplace", "insert"} else MotionOperation.LINEAR_TCP,
            "right", JointState(("j1","j2"), (.1,.2)), PoseTarget("world_tcp",np.eye(4)),
            PlanningSceneRef(0, "attached" if name in {"insert","preplace"} else "now", "full_world"),
            CollisionPolicy(),seed=123)
        return SkillStage(name,"planned",req.target, req)
    poses={n:np.eye(4).tolist() for n in ("preplace","insert","retreat_1","retreat_2")}
    targets={"source_frame_number":1,"T_world_profile_microwave":np.eye(4).tolist(),
        "T_tcp_bowl_from_actual_hold":np.eye(4).tolist(),
        "keyposes_world_tcp":poses,"held_turn_world_tcp":None,
        "screened_held_trajectories":{}}
    def prefix(*args,**kw):
        return {"success":True,"targets":targets,"preplace_stage":stage("preplace"),"insert_stage":stage("insert"),
                "attached_collision_snapshot_sha256":"attached"}
    def current_plan(scene,name,*args,**kw):
        return {"success":True,"stage":stage(name),"stage_collision_snapshot_sha256":"now"}
    def linear(scene,*args,**kw):
        pytest.fail("选中完整前缀后不得再次规划直线插入")
    def retreat(scene,*args,stage_name,**kw):
        assert reads[-1]>=5
        return current_plan(scene,stage_name)
    monkeypatch.setattr(module,"plan_observed_bowl_insert_prefix",prefix)
    monkeypatch.setattr(module,"plan_observed_bowl_insert_linear",linear)
    monkeypatch.setattr(module,"plan_observed_bowl_detached_retreat_stage",retreat)
    monkeypatch.setattr(planner,"plan_stage",current_plan)
    monkeypatch.setattr(attachments,"prepare_observed_bowl_attachment",
        lambda scene,*args,**kw:{"snapshot":{"snapshot_sha256":"attached"},
                                "spheres_tool_m":[[0,0,0,.01]]})
    monkeypatch.setattr(module.time,"sleep",lambda s:None)
    def observe():
        frame=len(reads)+1;reads.append(frame)
        return {"snapshot":{"snapshot_sha256":str(frame),"active_group":"right"},
            "provenance":{"source_frame_number":frame,"source_timestamp_ms":frame*1000.,
                "physics_stepped":False,"pose_frame_verified":True,
                "collision_snapshot_sha256":str(frame),
                "joint_positions_by_group_rad":{"right":[.1,.2]},
                "gripper_widths_m":{"right":.0792 if "release" in action else .007},
                "aligned_object_poses_world":{"Bowl/Bowl_0":np.eye(4).tolist(),
                    "Microwave/Microwave_0":np.eye(4).tolist()}},
            "robot_metadata":{"joint_groups":{"right":["j1","j2"]},
                "grippers":{"right":{"width_range_m":[0.,.08]}}}}
    class Runtime:
        def run_motion_stage(self,stage,*,execute):
            if stage.name == "insert":
                assert stage.request.operation is MotionOperation.PLAN
            action.append(stage.name)
            return {"source_format":"realworld_motion_stage","status":"executed","success":True,
                "measured_end":{"joint_names":["j1","j2"],"positions_rad":[.1,.2]}}
        def run_gripper_stage(self,name,**kwargs):
            assert kwargs["target_width_m"]==pytest.approx(.0792)
            action.append(name)
            return {"source_format":"realworld_gripper_stage","status":"executed","success":True,
                "measured_end_width_m":.0792,"measured_joint_start":{
                    "joint_names":["j1","j2"],"positions_rad":[.1,.2]}}
    check=lambda *args:CheckResult("pass","manual_terminal",{"answer":"y"})
    pick={"execute":True,"status":"executed","pick_success":True,
        "post_lift_scene_snapshot_sha256":"1","post_lift_source_frame_number":1,
        "post_lift_source_timestamp_ms":1000.,"postcondition":check().to_dict(),
        "grasp":{"selected_candidate_id":"test"}}
    report=module.run_observed_bowl_insert(pick_report=pick,observe_collision_scene=observe,
        make_runtime=lambda key:Runtime(),planner_pool=object(),microwave_frame_alignment={},
        output_dir=tmp_path/"insert",execute=True,max_microwave_translation_m=.01,
        max_microwave_rotation_rad=.1,max_hold_translation_m=.01,max_hold_rotation_rad=.1,
        max_start_error_rad=.03,max_gripper_width_error_m=.002,
        check_hold=check,check_insert_path=check,check_release=check,check_place=check)
    assert report["insert_success"],report.get("first_failure")
    assert action==["preplace","insert","release","retreat_lift","retreat_1","retreat_2"]
    assert len(reads)==8

def test_default_knob_grasp_matches_simulation_parameters(scene):
    from gene_agent.realworld.microwave.knob_planning import build_observed_knob_targets
    result=build_observed_knob_targets(scene)
    assert len(result["proposals"])==1
    params=result["proposals"][0].parameters
    assert float(params["tip_x_rad"])==pytest.approx(np.deg2rad(10.))
    assert float(params["azimuth_rad"])==pytest.approx(np.deg2rad(210.))

def test_object_refresh_uses_current_frame_segmentation_registration(tmp_path):
    from test_pose_tracking import _settings
    from gene_agent.realworld.pose_tracking import track_observed_scene_from_capture
    calls=[]
    class Client:
        def stop(self,session_id):calls.append(("stop",session_id))
        def track_frame(self,*args,**kwargs):
            raise AssertionError("独立感知不得退回旧session单步track")
    client=Client()
    settings=_settings(tmp_path,client)
    settings["sessions"]={"Bowl/Bowl_0":"bowl-session"}
    def estimate(object_id,session_id,*,capture_dir,pose_client,camera_id):
        calls.append(("segment_register",object_id,session_id,str(capture_dir)))
        return {"ok":True,"session_id":session_id,"camera_id":camera_id,
                "T_camera_object":np.eye(4).tolist()}
    observed=track_observed_scene_from_capture(**settings,
        recover_session=estimate,fresh_estimation=True)
    assert calls[0]==("stop","bowl-session")
    assert calls[1][:3]==("segment_register","Bowl/Bowl_0","bowl-session")
    assert set(observed.object_poses_sdk)=={"Bowl/Bowl_0"}
    provenance=json.loads((settings["output_dir"]/"capture_provenance.json").read_text())
    assert provenance["pose_update_method"]=="current_frame_segmentation_then_registration"

def test_object_refresh_missing_estimator_does_not_destroy_session(tmp_path):
    from test_pose_tracking import _settings
    from gene_agent.realworld.pose_tracking import track_observed_scene_from_capture
    class Client:
        def stop(self,*args):raise AssertionError("参数不完整不应清除session")
    with pytest.raises(ValueError,match="感知参数"):
        track_observed_scene_from_capture(**_settings(tmp_path,Client()),fresh_estimation=True)

def test_predicted_release_snapshot_keeps_real_state_contract(scene,tmp_path):
    from gene_agent.realworld.planning import prepare_plan_only_context
    from gene_agent.realworld.microwave.prediction import is_prediction
    frozen=planning.frozen_geometry(scene)
    geometry._set_frozen_gripper_width(frozen.model,frozen.data,frozen.robot_metadata,"right",.0792)
    import mujoco
    mujoco.mj_forward(frozen.model,frozen.data)
    predicted=planning.predicted_scene(scene,frozen,tmp_path/"predicted")
    assert is_prediction(predicted)
    assert predicted["provenance"]["gripper_widths_m"]["right"]==pytest.approx(.0792)
    assert predicted["snapshot"]["other_arm_frozen"]
    assert predicted["snapshot"]["frozen_groups"]==["left"] or set(predicted["snapshot"]["frozen_groups"])=={"left"}
    class Pool:
        def acquire(self,settings,snapshot,**kwargs):
            self.settings=settings
            return SimpleNamespace(planner=SimpleNamespace(),cache_hit=True,
                setup_duration_s=0.,rebuild_reason=None)
    pool=Pool()
    context=prepare_plan_only_context(predicted,group="right",planner_pool=pool)
    assert tuple(context["start"].positions_rad)==tuple(
        predicted["provenance"]["joint_positions_by_group_rad"]["right"])
