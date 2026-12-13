"""门 Skill 现场编排：只推进实测终态，失败保留已执行前缀。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gene_agent.realworld.microwave import door as door_skill
from gene_agent.skills.library.door.sequence import DoorPhase


def _scene(name, *, q=(0., 0.), width=.06, door=0.):
    frame = {"initial": 10, "after-gripper": 11, "after-pull": 12,
             "after-failed-command": 11, "after": 11}[name]
    return {
        "snapshot": {"snapshot_sha256": name, "active_group": "right",
                     "world_frame": "right_sdk_base"},
        "provenance": {
            "physics_stepped": False, "pose_frame_verified": True,
            "collision_snapshot_sha256": name,
            "aligned_object_poses_world": {
                "Microwave/Microwave_0": np.eye(4).tolist(),
            },
            "scene_config_sha256": "asset-v1",
            "joint_positions_by_group_rad": {"right": list(q)},
            "gripper_widths_m": {"right": width},
            "door_angle_rad": door,
            "source_frame_number": frame, "source_timestamp_ms": float(frame),
        },
        "robot_metadata": {"joint_groups": {"right": ["joint_1", "joint_2"]}},
    }


def _targets():
    pose = np.eye(4)
    phases = (
        DoorPhase("handle_pull/00_open", "handle_pull", "open",
                  pose.copy(), 0., .08, "gripper", "avoid_door"),
        DoorPhase("handle_pull/01_pull_01", "handle_pull", "pull_01",
                  pose.copy(), .5, .08, "linear_tcp", "handle_contact"),
    )
    return {"skill_id": "handle_pull", "phases": phases,
            "collision_snapshot_sha256": "initial",
            "target_anchor": {
                "microwave_pose_world": pose.tolist(),
                "scene_config_sha256": "asset-v1", "active_group": "right",
                "world_frame": "right_sdk_base",
            }}


def _options(tmp_path, observe, make_runtime, *, execute):
    return dict(
        skill_id="handle_pull", observe_collision_scene=observe,
        make_runtime=make_runtime, planner_pool=object(),
        output_dir=tmp_path / "run", config_path=Path("unused.json"),
        execute=execute, max_microwave_translation_m=.005,
        max_microwave_rotation_rad=.02, max_start_error_rad=.02,
        max_gripper_width_error_m=.005, max_door_angle_error_rad=.04,
    )


@pytest.mark.parametrize('skill,target_deg,actual_deg,expected_success',[
    ('handle_pull',25.,32.0011337809,True),
    ('push_open',90.,97.,True),('push_close',0.,7.,False)])
def test_opening_uses_measured_handoff_while_closing_checks_angle(
        tmp_path,monkeypatch,skill,target_deg,actual_deg,expected_success):
    target=np.deg2rad(target_deg);actual=np.deg2rad(actual_deg)
    phase=DoorPhase(f'{skill}/08_release',skill,'release',np.eye(4),target,.08,'gripper','avoid_door')
    targets=_targets();targets.update(skill_id=skill,phases=(phase,))
    monkeypatch.setattr(door_skill,'build_observed_door_skill_targets',lambda *a,**k:targets)
    after=_scene('after',width=.08,door=actual)
    after['provenance']['perception_refresh']={'refreshed_object_ids':['Microwave/Microwave_0']}
    scenes=[_scene('initial',door=target),after]
    class Runtime:
        def run_gripper_stage(self,*a,**k):
            return {'source_format':'realworld_gripper_stage','success':True,'status':'executed',
                    'measured_end_width_m':.08}
    options=_options(tmp_path,lambda:scenes.pop(0),lambda _:Runtime(),execute=True)
    options['skill_id']=skill
    report=door_skill.run_observed_door_skill(**options)
    assert report['success'] is expected_success,report.get('first_failure')
    assert report['postcondition']['evidence']['actual_rad']==actual
    if skill=='handle_pull':
        assert report['postcondition']['evidence']['nominal_pull_target_rad']==target
        assert report['postcondition']['evidence']['completion_semantics']=='measured_angle_handoff'
        assert door_skill.has_realworld_success_evidence(report['postcondition'])
    elif skill == 'push_open':
        assert report['door_angle_handoff']['actual_rad'] == actual
    else:assert report['first_failure']['code']=='door_postcondition_failed'


def test_32_degree_handle_handoff_builds_and_plans_push_from_same_measured_scene(tmp_path,monkeypatch):
    from gene_agent.skills.library.door.sequence import door_skill_angle_range
    actual=np.deg2rad(32.0011337809);events=[]
    initial=_scene('initial',width=.08,door=0.)
    measured=_scene('after',width=.08,door=actual)
    measured['provenance']['perception_refresh']={'refreshed_object_ids':['Microwave/Microwave_0']}
    opened=_scene('after-pull',q=(.1,.2),width=.08,door=np.pi/2)
    opened['provenance']['perception_refresh']={'refreshed_object_ids':['Microwave/Microwave_0']}
    observations=[initial,measured,measured,opened]
    def observe():return observations.pop(0)
    def build(scene,*,skill_id,**kwargs):
        value=_targets();value.update(skill_id=skill_id,
            collision_snapshot_sha256=scene['snapshot']['snapshot_sha256'])
        if skill_id=='handle_pull':
            phase=DoorPhase('handle_pull/07_release',skill_id,'release',np.eye(4),
                           np.deg2rad(25.),.08,'gripper','avoid_door')
        else:
            assert scene is measured
            start,end=door_skill_angle_range(skill_id,{'push_angle_deg':90.},
                                            scene['provenance']['door_angle_rad'])
            assert start==pytest.approx(32.0011337809) and end==90.
            events.append('build_push_from_measured_32')
            phase=DoorPhase('push_open/01_push_01',skill_id,'push_01',np.eye(4),
                           np.pi/2,.08,'linear_tcp','door_contact')
        value['phases']=(phase,);return value
    monkeypatch.setattr(door_skill,'build_observed_door_skill_targets',build)
    monkeypatch.setattr(door_skill,'select_observed_door_phase_candidate',lambda scene,targets,**k:(targets,None))
    def plan(scene,targets,**kwargs):
        assert scene is measured and scene['provenance']['door_angle_rad']==actual
        assert targets['collision_snapshot_sha256']==measured['snapshot']['snapshot_sha256']
        events.append('plan_push_from_measured_32')
        return {'success':True,'stage_collision_snapshot_sha256':'push','skill_stage_ref':'push'}
    from gene_agent.realworld.microwave import door_push_chain
    def prepare(actual_scene,targets,index,**kwargs):
        planned=plan(actual_scene,targets)
        combined=SimpleNamespace(name='push_open/continuous_push',request=SimpleNamespace(
            scene=SimpleNamespace(snapshot_sha256=planned['stage_collision_snapshot_sha256'])))
        return {'success':True,'targets':targets,'continuous_stage_ref':'push',
                'chain_phases':targets['phases']},combined
    monkeypatch.setattr(door_push_chain,'prepare_push_chain',prepare)
    class Runtime:
        def run_gripper_stage(self,*a,**k):
            return {'source_format':'realworld_gripper_stage','success':True,'status':'executed',
                    'measured_end_width_m':.08}
        def run_motion_stage(self,*a,**k):
            return {'source_format':'realworld_motion_stage','success':True,'status':'executed',
                    'measured_end':{'joint_names':['joint_1','joint_2'],'positions_rad':[.1,.2]}}
    import gene_agent.realworld.microwave.door_handoff as handoff
    monkeypatch.setattr(handoff,'choose_push_open_handoff',lambda *a,**kw:{'selected':'direct_prepare_main_path'})
    options=_options(tmp_path,observe,lambda _:Runtime(),execute=True);options.pop('skill_id')
    report=door_skill.run_observed_door_subtask(part='open',**options)
    assert report['success'],report.get('first_failure')
    assert events==['build_push_from_measured_32','plan_push_from_measured_32']
    assert not observations


def test_plan_only_stops_before_using_unexecuted_gripper_state(tmp_path, monkeypatch):
    observations = [_scene("initial")]
    monkeypatch.setattr(door_skill, "build_observed_door_skill_targets",
                        lambda *_args, **_kwargs: _targets())
    monkeypatch.setattr(door_skill, "plan_observed_door_stage",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            AssertionError("不能从未执行的夹爪开口继续规划")))

    class Runtime:
        def run_gripper_stage(self, *_args, **kwargs):
            assert kwargs["execute"] is False
            return {"source_format": "realworld_gripper_stage",
                    "status": "validated", "success": True}

    report = door_skill.run_observed_door_skill(
        **_options(tmp_path, lambda: observations.pop(0),
                   lambda _hash: Runtime(), execute=False)
    )
    assert report["success"] is False
    assert report["status"] == "validated_prefix"
    assert report["first_failure"]["code"] == "not_executed"
    assert len(report["stages"]) == 1
    assert (tmp_path / "run/skill_result.json").is_file()


@pytest.mark.parametrize("last_microwave_shift_m, terminal_measurement, expected_success", [
    (0.0, True, True),
    (0.02, True, False),
    (0.0, False, False),
])
def test_executed_skill_rebases_each_stage_on_measured_scene(
    tmp_path, monkeypatch, last_microwave_shift_m, terminal_measurement, expected_success,
):
    observations = [
        _scene("initial"),
        _scene("after-gripper", width=.08),
        _scene("after-pull", q=(.1, .2), width=.08, door=.5),
    ]
    # 最后一段执行后，门角即使达到目标，柜体若被机械臂推走也不能
    # 把单个门 Skill 报为成功；后面已经没有下一段做起点复核。
    observations[-1]["provenance"]["aligned_object_poses_world"][
        "Microwave/Microwave_0"
    ][0][3] = last_microwave_shift_m
    observations[-1]["provenance"]["perception_refresh"] = {
        "refreshed_object_ids": ["Microwave/Microwave_0"] if terminal_measurement else [],
        "estimated_object_ids": [] if terminal_measurement else ["Microwave/Microwave_0"]}
    seen = []
    monkeypatch.setattr(door_skill, "build_observed_door_skill_targets",
                        lambda *_args, **_kwargs: _targets())

    def plan(scene, targets, **kwargs):
        seen.append((scene["snapshot"]["snapshot_sha256"],
                     targets["collision_snapshot_sha256"], kwargs["phase_id"]))
        return {"success": True, "stage_collision_snapshot_sha256": "stage-after-gripper",
                "skill_stage_ref": "synthetic-stage.json"}

    monkeypatch.setattr(door_skill, "plan_observed_door_stage", plan)
    monkeypatch.setattr(door_skill, "load_planned_door_skill_stage",
                        lambda _path: SimpleNamespace(name="handle_pull/01_pull_01"))

    class Runtime:
        def __init__(self, snapshot_hash):
            seen.append(("runtime", snapshot_hash))

        def run_gripper_stage(self, *_args, **kwargs):
            assert kwargs["execute"] is True
            return {"source_format": "realworld_gripper_stage",
                    "status": "executed", "success": True,
                    "measured_end_width_m": .08}

        def run_motion_stage(self, _stage, *, execute):
            assert execute is True
            return {"source_format": "realworld_motion_stage",
                    "status": "executed", "success": True,
                    "measured_end": {"joint_names": ["joint_1", "joint_2"],
                                     "positions_rad": [.1, .2]}}

    report = door_skill.run_observed_door_skill(
        **_options(tmp_path, lambda: observations.pop(0), Runtime, execute=True)
    )
    assert report["success"] is expected_success
    assert report["status"] == ("executed" if expected_success else
                                "unknown" if not terminal_measurement else "failed")
    if expected_success:
        assert report["postcondition"]["status"] == "pass"
    else:
        assert report["first_failure"]["code"] == (
            "target_anchor_changed" if last_microwave_shift_m else "door_final_observation_missing")
    assert seen == [("runtime", "initial"),
                    ("after-gripper", "after-gripper", "handle_pull/01_pull_01"),
                    ("runtime", "stage-after-gripper")]
    assert not observations


def test_failed_gripper_stage_stops_without_planning_next_phase(tmp_path, monkeypatch):
    observations = [_scene("initial"), _scene("after-failed-command", width=.07)]
    monkeypatch.setattr(door_skill, "build_observed_door_skill_targets",
                        lambda *_args, **_kwargs: _targets())
    monkeypatch.setattr(door_skill, "plan_observed_door_stage",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            AssertionError("失败后不能规划下一段")))

    class Runtime:
        def run_gripper_stage(self, *_args, **_kwargs):
            return {"source_format": "realworld_gripper_stage", "status": "failed",
                    "success": False, "failure": {"code": "gripper_start_mismatch",
                                                  "message": "夹爪起点不匹配"}}

    report = door_skill.run_observed_door_skill(
        **_options(tmp_path, lambda: observations.pop(0),
                   lambda _hash: Runtime(), execute=True)
    )
    assert report["status"] == "failed"
    assert report["first_failure"]["code"] == "gripper_start_mismatch"
    assert len(report["stages"]) == 1
    assert report["stages"][0]["observed_after_failure"]["gripper_width_m"] == .07


@pytest.mark.parametrize("skill,name,mode,force", [
    ("handle_pull", "close", "grasp", 1.),
    ("handle_pull", "release", "release", None),
    ("push_close", "close", "position", None),
])
def test_door_gripper_action_preserves_legacy_sdk_semantics(
    tmp_path, monkeypatch, skill, name, mode, force,
):
    """把手力控抓取/松开与推门前位置闭指是不同的硬件动作。"""
    pose = np.eye(4)
    first_width = .04 if name == "release" else .08
    target_width = .08 if name == "release" else 0.
    after_width = .08 if name == "release" else .04
    phase = DoorPhase(f"{skill}/00_{name}", skill, name, pose, 0.,
                      target_width, "gripper", "avoid_door")
    targets = {"skill_id": skill, "phases": (phase,),
               "collision_snapshot_sha256": "initial",
               "target_anchor": {
                   "microwave_pose_world": pose.tolist(),
                   "scene_config_sha256": "asset-v1", "active_group": "right",
                   "world_frame": "right_sdk_base",
               }}
    monkeypatch.setattr(door_skill, "build_observed_door_skill_targets",
                        lambda *_args, **_kwargs: targets)
    scenes = [_scene("initial", width=first_width),
              _scene("after", width=after_width)]
    seen = []

    class Runtime:
        def run_gripper_stage(self, _stage, **kwargs):
            seen.append(kwargs)
            return {"source_format": "realworld_gripper_stage", "status": "executed",
                    "success": True, "measured_end_width_m": after_width}

    options = _options(tmp_path, lambda: scenes.pop(0),
                       lambda _hash: Runtime(), execute=True)
    options["skill_id"] = skill
    door_skill.run_observed_door_skill(**options)
    assert seen[0].get("command_mode", "position") == mode
    if force is not None:
        assert seen[0]["grasp_force"] == force
    assert seen[0].get("endpoint_stability_timeout_s", 2.) == (
        20. if skill == "handle_pull" and name == "close" else 2.)


def test_closed_contact_rebuilds_remaining_targets_from_new_cabinet_anchor(tmp_path, monkeypatch):
    from dataclasses import replace
    from copy import deepcopy
    old = _targets()
    old["phases"] = (
        replace(old["phases"][0], phase_id="handle_pull/03_close", name="close", gripper_width_m=.015),
        replace(old["phases"][1], phase_id="handle_pull/04_pull_01"),
    )
    closed = _scene("after-gripper", width=.03)
    closed["provenance"]["aligned_object_poses_world"]["Microwave/Microwave_0"][0][3] = .02
    closed["provenance"]["microwave_root_anchor"] = {
        "contact_reanchor": {"frame_number": 11, "translation_sdk_m": [.02, 0., 0.]}}
    pulled = _scene("after-pull", q=(.1,.2), width=.03, door=.5)
    pulled["provenance"]["aligned_object_poses_world"]["Microwave/Microwave_0"][0][3] = .02
    observations = [_scene("initial"), closed, pulled]
    builds = []
    def build(scene, **kw):
        targets = deepcopy(old)
        targets["collision_snapshot_sha256"] = scene["snapshot"]["snapshot_sha256"]
        targets["target_anchor"]["microwave_pose_world"] = deepcopy(
            scene["provenance"]["aligned_object_poses_world"]["Microwave/Microwave_0"])
        builds.append(scene["snapshot"]["snapshot_sha256"])
        return targets
    monkeypatch.setattr(door_skill, "build_observed_door_skill_targets", build)
    def plan(scene, targets, **kw):
        assert targets["target_anchor"]["microwave_pose_world"][0][3] == .02
        return {"success": True, "stage_collision_snapshot_sha256": "stage", "skill_stage_ref": "unused"}
    monkeypatch.setattr(door_skill, "plan_observed_door_stage", plan)
    monkeypatch.setattr(door_skill, "load_planned_door_skill_stage", lambda _: SimpleNamespace(name="pull"))
    class Runtime:
        def run_gripper_stage(self, *args, **kw):
            return {"source_format":"realworld_gripper_stage","status":"executed","success":True,
                    "measured_end_width_m":.03}
        def run_motion_stage(self, *args, **kw):
            return {"source_format":"realworld_motion_stage","status":"executed","success":True,
                    "measured_end":{"joint_names":["joint_1","joint_2"],"positions_rad":[.1,.2]}}
    report = door_skill.run_observed_door_skill(**_options(
        tmp_path, lambda: observations.pop(0), lambda _: Runtime(), execute=True))
    assert report["success"], report.get("first_failure")
    assert builds == ["initial", "after-gripper"]
    assert report["stages"][0]["contact_reanchor"]["translation_sdk_m"] == [.02,0.,0.]


@pytest.mark.parametrize('planning_success',[True,False])
def test_release_preserves_simulation_retreat_delta_from_measured_pose(tmp_path,monkeypatch,planning_success):
    from dataclasses import replace
    events=[];hooks=[]
    release_pose=np.eye(4);release_pose[:3,:3]=np.diag([1.,-1.,-1.]);release_pose[:3,3]=[.25,.30,.16]
    old_lift=release_pose.copy();old_lift[:3,3]=[.249,.3003,.175]
    release=DoorPhase('handle_pull/07_release','handle_pull','release',release_pose,.5,.08,'gripper','avoid_door')
    retreat=replace(release,phase_id='handle_pull/08_retreat',name='retreat',tcp_pose_world=old_lift,
                    motion_kind='linear_tcp',contact_policy='handle_contact')
    targets=_targets();targets.update(phases=(release,retreat),collision_snapshot_sha256='s10')
    up_pose=old_lift.copy();up_pose[2,3]+=.01
    def scene(frame,q,pose):
        value=_scene('initial',q=q,width=.08,door=.5)
        value['snapshot'].update(snapshot_sha256=f's{frame}',records=[
            {'geom_name':name,'T_world_geom':np.eye(4).tolist(),'geom_size':size}
            for name,size in (('microwave_door_panel_collision',[.18,.008,.11]),
                ('microwave_floor_collision',[.18,.14,.01]),
                ('microwave_handle_grip_collision',[.007,.006,.08]))])
        value['snapshot']['records'][0]['T_world_geom'][2][3]=.15
        value['snapshot']['records'][1]['T_world_geom'][1][3]=.2
        value['snapshot']['records'][2]['T_world_geom'][0][3]=.15
        value['provenance'].update(collision_snapshot_sha256=f's{frame}',
            source_frame_number=frame,source_timestamp_ms=float(frame),
            tcp_poses_world={'right':pose.tolist()})
        return value
    observations=[scene(10,(0.,0.),release_pose),scene(11,(0.,0.),release_pose)]
    if planning_success:observations.append(scene(12,(.2,.3),up_pose))
    def observe():return observations.pop(0)
    observe.after_door_phase=lambda phase:hooks.append(phase.name)
    monkeypatch.setattr(door_skill,'build_observed_door_skill_targets',lambda *a,**k:targets)
    def plan(actual,current,**kwargs):
        assert events==['release']
        assert actual['provenance']['source_frame_number']==11
        selected=next(p for p in current['phases'] if p.phase_id==kwargs['phase_id'])
        np.testing.assert_allclose(selected.tcp_pose_world,up_pose)
        assert current['fixed_orientation_phase_ids']==('handle_pull/08_retreat',)
        events.append('plan_lift')
        return {'success':planning_success,'stage_collision_snapshot_sha256':'up',
            'skill_stage_ref':'up','failure_category':'path_not_found','message':'no path'}
    monkeypatch.setattr(door_skill,'plan_observed_door_stage',plan)
    monkeypatch.setattr(door_skill,'load_planned_door_skill_stage',lambda _:SimpleNamespace(name='lift'))
    class Runtime:
        def run_gripper_stage(self,*a,**k):
            events.append('release')
            return {'source_format':'realworld_gripper_stage','status':'executed','success':True,
                    'measured_end_width_m':.08}
        def run_motion_stage(self,*a,**k):
            events.append('lift')
            return {'source_format':'realworld_motion_stage','status':'executed','success':True,
                    'measured_end':{'joint_names':['joint_1','joint_2'],'positions_rad':[.2,.3]}}
    report=door_skill.run_observed_door_skill(**_options(tmp_path,observe,lambda _:Runtime(),execute=True))
    assert report['success'] is planning_success,report.get('first_failure')
    assert events==(['release','plan_lift','lift'] if planning_success else ['release','plan_lift'])
    assert hooks==(['release','retreat'] if planning_success else ['release'])
    assert not observations and 'pre_lift_retreat' not in report
    assert report['retreat_clearance']['actual_lift_m']==pytest.approx(.025)
    assert report['retreat_clearance']['max_lift_m'] is None
    np.testing.assert_allclose(report['retreat_clearance']['nominal_delta_world_m'],[-.001,.0003,.015])
    assert report['retreat_clearance']['height_margin_m']==.01
    if not planning_success:assert report['first_failure']['code']=='path_not_found'
    np.testing.assert_array_equal(retreat.tcp_pose_world,old_lift)


@pytest.mark.parametrize('gripper_success',[True,False])
def test_push_width_command_precedes_precontact_and_scene_uses_actual_width(tmp_path,monkeypatch,gripper_success):
    from gene_agent.realworld.microwave.door_planning import _prepare_push_open_phases
    events=[]
    goal=np.eye(4);goal[:3,3]=[.3,.4,.2]
    phase=DoorPhase('push_open/00_pre_contact','push_open','pre_contact',goal,.5,.06,'plan','avoid_door')
    targets=_targets();targets.update(skill_id='push_open',phases=_prepare_push_open_phases((phase,)))
    initial=_scene('initial',width=.0792,door=.5)
    ready=_scene('initial',width=.0201,door=.5)  # 相同帧号、门角，只有SDK开口更新。
    final=_scene('after-pull',q=(.2,.3),width=.0201,door=.5)
    scenes=[initial,ready,final] if gripper_success else [initial,ready]
    def observe():return scenes.pop(0)
    monkeypatch.setattr(door_skill,'build_observed_door_skill_targets',lambda *a,**kw:targets)
    def select(scene,current,**kw):
        if kw['phase_id'].endswith('pre_contact'):
            assert scene is ready and scene['provenance']['gripper_widths_m']['right']==.0201
            events.append('select_inner')
        return current,None
    monkeypatch.setattr(door_skill,'select_observed_door_phase_candidate',select)
    def plan(scene,current,**kw):
        assert scene is ready
        assert current['collision_snapshot_sha256']==scene['snapshot']['snapshot_sha256']
        np.testing.assert_array_equal(current['phases'][1].tcp_pose_world,goal)
        assert current['phases'][1].gripper_width_m==.02
        events.append('plan_inner')
        return {'success':True,'stage_collision_snapshot_sha256':'inner','skill_stage_ref':'inner'}
    monkeypatch.setattr(door_skill,'plan_observed_door_stage',plan)
    monkeypatch.setattr(door_skill,'load_planned_door_skill_stage',lambda _:SimpleNamespace(name='inner'))
    class Runtime:
        def run_gripper_stage(self,phase_id,**kw):
            assert phase_id=='push_open/prepare_width' and kw['execute']
            assert kw['target_width_m']==.02 and kw['planned_start_width_m']==.0792
            events.append('prepare_20mm')
            return {'source_format':'realworld_gripper_stage','success':gripper_success,
                    'status':'executed' if gripper_success else 'failed',
                    'measured_end_width_m':.0201,'failure':{'code':'gripper_execution_failed'}}
        def run_motion_stage(self,stage,*,execute):
            events.append('execute_inner')
            return {'source_format':'realworld_motion_stage','success':True,'status':'executed',
                    'measured_end':{'joint_names':['joint_1','joint_2'],'positions_rad':[.2,.3]}}
    options=_options(tmp_path,observe,lambda _:Runtime(),execute=True)
    options.update(skill_id='push_open')
    from gene_agent.realworld.microwave import door_wrap
    monkeypatch.setattr(door_wrap,'execute_push_open_wrap',lambda scene,current,**kw:(scene,{'success':True,'selected':'free_edge_tilt_5','precontact_plan':plan(scene,current)}))
    report=door_skill.run_observed_door_skill(**options)
    assert report['success'] is gripper_success,report.get('first_failure')
    assert events==(['prepare_20mm','select_inner','plan_inner','execute_inner']
                    if gripper_success else ['prepare_20mm'])
    assert not scenes


def test_door_intermediate_assumptions_do_not_reject_measured_handoff_or_sdk_readback(tmp_path,monkeypatch):
    target=np.deg2rad(25.);actual=np.deg2rad(32.)
    phase=DoorPhase('handle_pull/06_pull_25','handle_pull','pull_25',np.eye(4),
                    target,.08,'linear_tcp','handle_contact')
    targets=_targets();targets.update(phases=(phase,))
    initial=_scene('initial',width=.08,door=0.)
    measured=_scene('initial',q=(.3,.4),width=.08,door=actual)
    measured['provenance']['perception_refresh']={'refreshed_object_ids':['Microwave/Microwave_0']}
    observations=[initial,measured]
    monkeypatch.setattr(door_skill,'build_observed_door_skill_targets',lambda *a,**k:targets)
    monkeypatch.setattr(door_skill,'plan_observed_door_stage',lambda *a,**k:{
        'success':True,'stage_collision_snapshot_sha256':'planned','skill_stage_ref':'planned'})
    monkeypatch.setattr(door_skill,'load_planned_door_skill_stage',lambda _:SimpleNamespace(name='pull'))
    class Runtime:
        def run_motion_stage(self,*a,**k):
            return {'success':True,'status':'executed','source_format':'realworld_motion_stage',
                'measured_end':{'joint_names':['joint_1','joint_2'],'positions_rad':[.1,.2]}}
    result=door_skill.run_observed_door_skill(**_options(tmp_path,lambda:observations.pop(0),
        lambda _:Runtime(),execute=True))
    assert result['success'],result.get('first_failure')
    assert result['postcondition']['evidence']['actual_rad']==actual
    assert 'observation_freshness' not in result['stages'][0]
    assert 'door_angle_error_rad' not in result['stages'][0]
