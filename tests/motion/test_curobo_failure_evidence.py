"""只读失败证据必须区分存在性见证、坏候选和不可达证明。"""
from types import SimpleNamespace
import json
import numpy as np
from gene_agent.motion.curobo.diagnostics import DiagnosticOptions
from gene_agent.motion.curobo.failure_evidence import collect_solver_failure_evidence
from gene_agent.feedback.motion_diagnostics import summarize_motion_failure


def planner_fixture(*, start_collision=False):
    native=SimpleNamespace(success=np.array([True]),feasible=np.array([True]),
        position_error=np.array([0.]),rotation_error=np.array([0.]),solution=np.array([[0.]]))
    calls=[]
    def solve(goal,**kwargs):calls.append('ik');return native
    def collision(q,*,context_label,diagnostic_only):
        assert diagnostic_only
        hit=start_collision or float(q[0])>0.
        return dict(checked=True,diagnostic_only=True,scene_collision=hit,self_collision=False,
            joint_limit_violation=False,colliding_obstacles=['door'] if hit else [],
            robot_collision_spheres_world=[dict(link='finger',sphere_index=1,
                colliding_obstacles=['door'])] if hit else [])
    planner=SimpleNamespace(scene_snapshot_sha256='scene',joint_names=('q',),
        diagnostic_options=DiagnosticOptions(budget_s=10.,max_solver_calls=2),
        _planner=SimpleNamespace(ik_solver=SimpleNamespace(config=SimpleNamespace(
            num_seeds=1,position_tolerance=.005,orientation_tolerance=.05),solve_pose=solve)),
        _followup_ik_goal=lambda *a:a[-1],fk_batch=lambda names,qs:np.repeat(np.eye(4)[None],len(qs),axis=0),
        _collision_diagnostic=collision,
        _configuration_validity=lambda path:[float(q[0])==0. for q in path])
    return planner,calls


def collect(planner,raw=None):
    result={'success':False,'status':'solver_failed','failure_category':'path_not_found'}
    evidence=collect_solver_failure_evidence(planner,result,start=None,goal=np.eye(4),target=np.eye(4),
        target_frame='world_tcp',operation='plan',positions=(0.,),raw=raw)
    assert result=={'success':False,'status':'solver_failed','failure_category':'path_not_found'}
    json.dumps(evidence,allow_nan=False)
    return evidence


def test_valid_goal_is_proven_by_native_success_and_world_tcp_fk():
    planner,calls=planner_fixture()
    evidence=collect(planner)
    assert calls==['ik']
    assert evidence['classification']=='validated_goal_but_path_optimizer_failed'
    assert evidence['goal']['validated_solution']['joint_positions_rad']==[0.]
    assert not evidence['absolute_unreachability_proven']
    assert evidence['affects_execution_acceptance'] is False


def test_actual_invalid_start_and_returned_paths_have_exact_attribution():
    planner,_=planner_fixture()
    raw=SimpleNamespace(success=np.array([False]),js_solution=SimpleNamespace(position=np.array([[[0.],[1.],[1.]],[[0.],[0.],[0.]]])))
    evidence=collect(planner,raw)
    assert evidence['classification']=='confirmed_invalid_returned_path'
    assert len(evidence['returned_paths'])==2
    path=evidence['returned_paths'][0]
    assert path['first_invalid_waypoint']==1 and path['first_invalid_configuration']==[1.]
    assert path['collision']['colliding_obstacles']==['door']
    assert any('finger/sphere#1' in s and 'door' in s for s in evidence['facts'])
    planner,_=planner_fixture(start_collision=True)
    assert collect(planner)['classification']=='confirmed_invalid_start'


def test_probe_error_has_traceback_and_never_claims_absolute_unreachability():
    planner,_=planner_fixture()
    planner._planner.ik_solver.solve_pose=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('probe failed'))
    planner._diagnose_world_obstruction=lambda *a,**k:(_ for _ in ()).throw(ValueError('world probe failed'))
    report=collect(planner)
    assert report['collection_status']=='partial'
    assert report['errors'][0]['operation']=='failure_goal_ik'
    assert 'RuntimeError: probe failed' in report['errors'][0]['traceback']
    assert not report['absolute_unreachability_proven']


def test_only_an_analytic_bound_can_mark_this_model_target_unreachable():
    raw={'failure_category':'goal_ik_no_solution','failure_detail':{'reason_code':'goal_pose_not_converged'},
         'target_kinematics':{'reach_envelope':{'tolerance_target_outside_envelope':True,
             'min_required_with_tolerances_m':.6,'max_shoulder_wrist_m':.5}}}
    summary=summarize_motion_failure(raw)
    assert summary.absolute_unreachability_proven
    assert summary.evidence_strength=='model_bound_proof'
    assert '600.00 mm' in summary.conclusion and '500.00 mm' in summary.conclusion
    del raw['target_kinematics']
    assert not summarize_motion_failure(raw).absolute_unreachability_proven


def test_exact_path_point_and_collision_are_collected_before_optional_budget():
    planner, calls = planner_fixture()
    planner.diagnostic_options = DiagnosticOptions(mode='on_failure', budget_s=0., max_solver_calls=0)
    path = np.zeros((200, 1))
    path[37] = 1.  # 64点抽查会漏掉这个点。
    raw = SimpleNamespace(js_solution=SimpleNamespace(position=path[None]))
    evidence = collect(planner, raw)
    assert not calls  # 不需要追加求解即可定位碰撞。
    row = evidence['returned_paths'][0]
    assert len(row['waypoint_validity']) == 200
    assert row['first_invalid_waypoint'] == 37
    assert row['collision']['colliding_obstacles'] == ['door']
    assert len(row['tcp_path_world_m']) == 200
    assert np.asarray(row['first_invalid_tcp_pose_world']).shape == (4, 4)
    assert evidence['start']['checked']


def test_rejected_interpolated_path_is_checked_with_its_own_sampling():
    planner, calls = planner_fixture()
    planner.diagnostic_options = DiagnosticOptions(mode='on_failure', budget_s=0., max_solver_calls=0)
    result = dict(success=False, status='pivot_path_rejected', message='TCP偏移超限',
        positions_rad=[[0.], [1.], [0.]], interpolation_dt_s=.025)
    raw = SimpleNamespace(js_solution=SimpleNamespace(position=np.zeros((1, 2, 1))))
    evidence = collect_solver_failure_evidence(planner, result, start=None, goal=np.eye(4),
        target=np.eye(4), target_frame='world_tcp', operation='pivot_tcp', positions=(0.,), raw=raw)
    row = evidence['returned_paths'][0]
    assert row['positions_rad'] == result['positions_rad']
    assert row['times_s'] == [0., .025, .05]
    assert row['first_invalid_waypoint'] == 1
    assert not calls


def test_ik_candidate_configurations_are_not_returned_paths():
    planner, calls = planner_fixture()
    planner.diagnostic_options = DiagnosticOptions(mode='on_failure', budget_s=0., max_solver_calls=0)
    result = dict(success=False, status='goal_ik_no_solution',
        ik_diagnostic=dict(seed_count=2, successful_seed_count=0, seeds=[]))
    raw = SimpleNamespace(js_solution=SimpleNamespace(position=np.zeros((1, 2, 1))))
    evidence = collect_solver_failure_evidence(planner, result, start=None, goal=np.eye(4),
        target=np.eye(4), target_frame='world_tcp', operation='ik', positions=(0.,), raw=raw)
    assert evidence['returned_paths'] == []
    assert evidence['target'] == np.eye(4).tolist()
