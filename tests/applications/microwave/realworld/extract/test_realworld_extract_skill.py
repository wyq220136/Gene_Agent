"""真机取碗子任务逐段执行同一 Skill；未知夹持不能继续。"""

from types import SimpleNamespace
import numpy as np
import pytest

from gene_agent.realworld.microwave import extract as module
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.tasks.checks import CheckResult


def _planned(name):
    # 当前前缀一次返回各段的正式请求，各段按自己的碰撞快照执行。
    request = SimpleNamespace(scene=SimpleNamespace(snapshot_sha256=f"planned-{name}"))
    return SimpleNamespace(name=name, request=request, details={},
                           to_dict=lambda: {"name": name, "status": "planned"})


def _scene(frame, width):
    return {"snapshot": {"snapshot_sha256": f"scene-{frame}",
                         "active_group": "right"},
            "provenance": {"source_frame_number": frame,
                           "source_timestamp_ms": float(frame * 100),
                           "gripper_widths_m": {"right": width},
                           "joint_positions_by_group_rad": {"right": (.1, .2)},
                           "aligned_object_poses_world": {
                               "Bowl/Bowl_0": np.eye(4).tolist()}},
            "robot_metadata": {"joint_groups": {"right": ("j1", "j2")}}}


class _Runtime:
    def __init__(self, actions, execute):
        self.actions = actions
        self.execute = execute

    def run_gripper_stage(self, name, *, target_width_m, execute, **kwargs):
        self.actions.append(name)
        assert execute is self.execute
        if name == "close":
            assert kwargs["command_mode"] == "grasp"
            assert kwargs["grasp_force"] == .5
        return {"source_format": "realworld_gripper_stage", "stage": name,
                "success": True, "status": "executed" if execute else "validated",
                "measured_joint_start": {"joint_names": ["j1", "j2"],
                                         "positions_rad": [.1, .2]},
                "measured_end_width_m": target_width_m if execute else None}

    def run_motion_stage(self, stage, *, execute):
        self.actions.append(stage.name)
        assert execute is self.execute
        return {"source_format": "realworld_motion_stage", "stage": stage.name,
                "success": True, "status": "executed" if execute else "validated",
                "measured_end": {"joint_names": ["j1", "j2"],
                                 "positions_rad": [.1, .2]} if execute else None}


def _kwargs(tmp_path, observe, runtime, execute):
    return dict(
        observe_collision_scene=observe, make_runtime=runtime,
        planner_pool=object(), microwave_frame_alignment={},
        output_dir=tmp_path / "extract", execute=execute,
        max_microwave_translation_m=.01, max_microwave_rotation_rad=.1,
        max_bowl_translation_m=.01, max_bowl_rotation_rad=.1,
        max_hold_translation_m=.01, max_hold_rotation_rad=.1,
        max_start_error_rad=.03, max_gripper_width_error_m=.002,
    )


def test_extract_plan_only_stops_after_first_preflight(tmp_path, monkeypatch):
    actions = []
    observed = []

    def observe():
        observed.append(1)
        return _scene(20, .007)

    monkeypatch.setattr(module, "plan_observed_bowl_extract_prefix",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("未经执行开爪，不能规划后续阶段")))
    report = module.run_observed_bowl_extract(
        **_kwargs(tmp_path, observe, lambda hash: _Runtime(actions, False), False),
    )
    assert not report["shared_flow"]["executed"]
    assert report["shared_flow"]["stages"] == ["open"]
    assert report["status"] == "validated_prefix"
    assert report["extract_success"] is False
    assert actions == ["open"]
    assert len(observed) == 1


@pytest.mark.parametrize("final_evidence_frame, expected_success", [
    (None, True),
    (27, False),
    ("inside", False),
])
def test_extract_execute_reobserves_each_stage_and_checks_hold(
    tmp_path, monkeypatch, final_evidence_frame, expected_success,
):
    from gene_agent.realworld.microwave import strategy_planning
    from gene_agent.tasks.policies.microwave_task.operations import transfer_scene
    monkeypatch.setattr(strategy_planning, "frozen_geometry", lambda scene: scene)
    def exterior(scene):
        assert scene["provenance"]["source_frame_number"] == 28
        return {"clearance_m": .004 if final_evidence_frame == "inside" else .006}
    monkeypatch.setattr(transfer_scene, "bowl_exterior_clearance", exterior)
    actions = []
    widths = (.007, .041, .041, .041, .041, .007, .007, .007, .007)
    observed = []

    def observe():
        index = len(observed)
        scene = _scene(20 + index, widths[index])
        observed.append(scene)
        return scene

    def pass_check(scene, *args):
        return CheckResult("pass", "manual_terminal", {"answer": "yes"})

    targets = {"source_frame_number": 21,
               "T_world_profile_microwave": np.eye(4).tolist(),
               "bowl_pose_world": np.eye(4).tolist(),
               "keyposes_world_tcp": {name: np.eye(4).tolist() for name in (
                   "pre_extract_1", "pre_extract_2", "grasp",
                   "post_extract_1", "post_extract_2")}}

    def prefix(scene, **kwargs):
        assert scene["provenance"]["source_frame_number"] == 21
        return {"success": True, "targets": targets,
                **{name+"_stage": _planned(name) for name in ("pre_extract_1", "pre_extract_2", "grasp")}}

    def motion(*args, **kwargs):
        pytest.fail("不应重新规划已筛选的取碗前缀")

    def retreat(scene, initial, grasp, *, stage_name, current_hold_check, **kwargs):
        assert current_hold_check.passed
        assert current_hold_check.evidence["collision_snapshot_sha256"] == scene[
            "snapshot"]["snapshot_sha256"]
        assert grasp["grasp_success"] and grasp["T_tcp_bowl_after_close"]
        return {"success": True,
                "stage_collision_snapshot_sha256": f"planned-{stage_name}",
                "stage": SkillStage(stage_name, "planned",
                                    details={"operation": "linear_tcp"})}

    monkeypatch.setattr(module, "plan_observed_bowl_extract_prefix", prefix)
    monkeypatch.setattr(module, "plan_observed_bowl_extract_motion_stage", motion)
    monkeypatch.setattr(module, "plan_observed_bowl_extract_retreat_stage", retreat)
    monkeypatch.setattr(module, "_observed_tcp_pose", lambda scene: np.eye(4))
    def final_check(scene):
        if final_evidence_frame is None:
            return pass_check(scene)
        # 最后撤离后是第 28 帧；第 27 帧的旧通过结果不能作为
        # “已经完整取出”的终点证据。
        return CheckResult("pass", "vision", {
            "source_frame_number": final_evidence_frame,
            "collision_snapshot_sha256": f"scene-{final_evidence_frame}",
        })
    report = module.run_observed_bowl_extract(
        **_kwargs(tmp_path, observe, lambda hash: _Runtime(actions, True), True),
        check_grasp=pass_check, check_hold=pass_check,
        check_contact_path=pass_check, check_extracted=final_check,
    )
    assert report["status"] == ("executed" if expected_success else "failed")
    assert report["shared_flow"]["success"] is expected_success
    assert report["shared_flow"]["stages"][-1] == "extract_check"
    assert report["extract_success"] is expected_success
    if final_evidence_frame == "inside":
        assert report["first_failure"]["code"] == "bowl_not_fully_outside"
    elif not expected_success:
        assert "现场检查证据与当前观测帧不一致" in report["first_failure"]["message"]
    assert actions == ["open", "pre_extract_1", "pre_extract_2", "grasp",
                       "close", "post_extract_1", "post_extract_2"]
    assert len(observed) == len(widths)
    assert report["grasp"]["physical_grasp_check"]["evidence"][
        "source_frame_number"] == 26


def test_extract_unknown_grasp_stops_before_attachment(tmp_path, monkeypatch):
    actions = []
    widths = (.007, .041, .041, .041, .041, .007, .007)
    index = 0

    def observe():
        nonlocal index
        scene = _scene(20 + index, widths[index])
        index += 1
        return scene

    targets = {"source_frame_number": 21}
    monkeypatch.setattr(module, "plan_observed_bowl_extract_prefix",
                        lambda *args, **kwargs: {
                            "success": True, "targets": targets,
                            **{name+"_stage": _planned(name)
                               for name in ("pre_extract_1", "pre_extract_2", "grasp")}})
    monkeypatch.setattr(module, "plan_observed_bowl_extract_retreat_stage",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("夹持未知不能规划携物撤离")))
    report = module.run_observed_bowl_extract(
        **_kwargs(tmp_path, observe, lambda hash: _Runtime(actions, True), True),
        check_contact_path=lambda scene, plan: CheckResult(
            "pass", "manual_terminal", {"answer": "yes"}),
    )
    assert report["status"] == "unknown"
    assert report["first_failure"]["code"] == "grasp_not_confirmed"
    assert actions[-1] == "close"


def test_extract_failed_command_retains_sdk_endpoint_without_next_motion(tmp_path):
    from types import SimpleNamespace
    actions = []
    def command(name, **kwargs):
        actions.append(name)
        return {'success': False, 'status': 'failed', 'measured_end': {
            'joint_names': ['j1', 'j2'], 'positions_rad': [.3, .4]}}
    result = module.run_observed_bowl_extract(**_kwargs(
        tmp_path, lambda: _scene(20, .007),
        lambda scene_hash: SimpleNamespace(run_gripper_stage=command), True))
    assert actions == ['open']
    assert not result['shared_flow']['success']
    assert result['shared_flow']['end_state']['source'] == 'realworld_sdk'
    assert result['shared_flow']['end_state']['values']['positions_rad'] == [.3, .4]


def test_extract_command_exception_preserves_traceback_and_reobserves_end(tmp_path):
    from types import SimpleNamespace
    scenes = iter([_scene(20, .007), _scene(21, .025)])
    def command(name, **kwargs):
        raise RuntimeError('partial extract command')
    result = module.run_observed_bowl_extract(**_kwargs(
        tmp_path, lambda: next(scenes),
        lambda scene_hash: SimpleNamespace(run_gripper_stage=command), True))
    assert result['shared_flow']['failure_stage'] == 'open'
    assert result['shared_flow']['end_state']['source'] == 'realworld_observation'
    assert result['shared_flow']['end_state']['values']['gripper_widths_m']['right'] == .025
    assert 'partial extract command' in result['first_failure']['traceback']


@pytest.mark.parametrize("settled_in_runtime", [False, True])
def test_force_grasp_normal_closing_is_not_an_unexpected_state_change(
        tmp_path, monkeypatch, settled_in_runtime):
    """旧闭爪40mm瞬态→稳定24mm；实际夹持检查在新帧通过后才撤离。"""
    original_runtime = _Runtime
    original_kwargs = _kwargs
    waits=[]
    class ClosingRuntime(original_runtime):
        def run_gripper_stage(self, name, **kwargs):
            result=super().run_gripper_stage(name,**kwargs)
            if name=="close":
                assert kwargs["grasp_settle_time_s"]==.25
                result["measured_end_width_m"] = .024 if settled_in_runtime else .040
                if settled_in_runtime:
                    result.update(grasp_settle_time_s=.25,grasp_settle_completed=True)
            return result
    def options(tmp, observe, runtime, execute):
        def current():
            scene=observe(); frame=scene["provenance"]["source_frame_number"]
            if frame>=25:
                scene["provenance"]["gripper_widths_m"]["right"]=(
                    .040 if frame==25 and not settled_in_runtime else .024)
            return scene
        return {**original_kwargs(tmp,current,runtime,execute),"grasp_settle_time_s":.25}
    monkeypatch.setitem(globals(),"_Runtime",ClosingRuntime)
    monkeypatch.setitem(globals(),"_kwargs",options)
    monkeypatch.setattr(module.time,"sleep",lambda seconds:waits.append(seconds))
    test_extract_execute_reobserves_each_stage_and_checks_hold(
        tmp_path,monkeypatch,None,True)
    assert waits==([] if settled_in_runtime else [.25])
