import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gene_agent.feedback import realworld_progress as module
from gene_agent.feedback.realworld_diagnostics import inspect_realworld_run, print_realworld_console_summary


def failed_run(root):
    phase=root/'open_door_first/handle_pull/phase_06'
    phase.mkdir(parents=True)
    result=dict(phase_id='handle_pull/06_pull_25', success=False,
        effective_tcp_pose_world=np.eye(4).tolist(), start_joint_names=['q'], start_joint_positions_rad=[0.])
    raw=dict(failure_category='goal_ik_no_solution', failure_detail={'reason_code':'goal_pose_not_converged', 'evidence_strength':'finite_search'},
        ik_diagnostic=dict(seed_count=2, successful_seed_count=0, selected_seed_index=1,
            position_tolerance_m=.005, rotation_tolerance_rad=.05,
            collision_check=dict(scene_collision=False,self_collision=False,joint_limit_violation=False,checked_configuration='failed_solver_best_candidate'),
            seeds=[dict(index=0,position_error_m=.011,rotation_error_rad=.046),
                   dict(index=1,position_error_m=.0128,rotation_error_rad=.035, fk_tcp_pose_world=np.eye(4).tolist())]))
    for name,payload in [('result.json',result),('plan.json',raw),('observed_stage_provenance.json',{'source_frame_number':77})]:
        (phase/name).write_text(json.dumps(payload))
    report=dict(execute=True,status='failed',first_failure={'phase_id':result['phase_id'],'code':'goal_ik_no_solution'},
        stages=[dict(phase_id='handle_pull/05_pull_17',status='executed',execution={'status':'executed','success':True}),
                dict(phase_id=result['phase_id'],status='failed')])
    (phase.parent/'skill_result.json').write_text(json.dumps(report))
    return report


def test_door_legacy_result_is_indexed_even_without_motion_events(tmp_path,capsys):
    report=failed_run(tmp_path)
    value=inspect_realworld_run(tmp_path)
    assert not value['events'] and len(value['planning_failures'])==1
    e=value['planning_failures'][0]
    assert e['source_frame_number']==77
    assert e['summary']['best_position_error_m']==.0128
    assert e['summary']['minimum_position_error_m']==.011
    assert e['summary']['collision_evidence_source']=='failed_solver_best_candidate'
    print_realworld_console_summary(tmp_path,report,subtask='all',execute=True,collision_mode='full')
    out=capsys.readouterr().out
    assert '05_pull_17=executed' in out and '尚未生成可执行阶段' not in out
    assert 'FK_position_mm=12.8' in out and 'limit_mm=5.0' in out
    assert '--follow' in out and '没有关闭场景碰撞' in out


def test_runtime_wrapper_preserves_result_and_execution_flag(monkeypatch):
    events=[]
    monkeypatch.setattr(module,'emit',lambda kind,**kw:events.append((kind,kw)))
    result={'status':'validated','success':True}
    class Runtime:
        def run_motion_stage(self,stage,*,execute=False):
            assert execute is False
            return result
    original=Runtime()
    wrapped=module.trace_runtime(original)
    wrapped.pre_execute_scene_check = 'preserved forwarding'
    assert original.pre_execute_scene_check == 'preserved forwarding'
    assert wrapped.run_motion_stage(SimpleNamespace(name='move'),execute=False) is result
    assert events[0][1]['execute'] is False
    assert events[-1][1]['status']=='validated'


def test_runtime_wrapper_does_not_swallow_hardware_exception(monkeypatch):
    events=[]
    monkeypatch.setattr(module,'emit',lambda kind,**kw:events.append(kind))
    class Runtime:
        def run_gripper_stage(self,*args,**kwargs): raise RuntimeError('original hardware error')
    with pytest.raises(RuntimeError,match='original hardware error'):
        module.trace_runtime(Runtime()).run_gripper_stage('close',execute=True)
    assert events==['execution_start','execution_exception']


def test_readonly_evidence_does_not_rewrite_old_logs(tmp_path):
    failed_run(tmp_path)
    before={p:p.read_bytes() for p in tmp_path.rglob('*.json')}
    assert module.stage_failure_evidence(tmp_path)[0]['execution_status'].startswith('not_executed')
    assert before=={p:p.read_bytes() for p in tmp_path.rglob('*.json')}


@pytest.mark.parametrize('kind',['execution_result','planning_result'])
def test_progress_separates_operation_duration_from_run_timeline(tmp_path,monkeypatch,capsys,kind):
    from gene_agent.feedback import realworld_diagnostics as diagnostics
    recorder=diagnostics.RealworldRunDiagnostics(tmp_path)
    recorder._progress_started=100.
    monkeypatch.setattr(diagnostics.time,'monotonic',lambda:105.)
    recorder.progress(kind,phase='handle_pull/08_retreat',elapsed_s=1.25,
        status='executed',success=True,record={})
    event=json.loads((tmp_path/'progress.jsonl').read_text())
    assert not recorder.errors
    assert event['elapsed_s']==5. and event['duration_s']==1.25
    assert event['kind']==kind
    text=capsys.readouterr().out
    assert '+5.00s' in text
    if kind=='execution_result':assert 'duration_s=1.250' in text


def test_lightweight_trajectory_record_keeps_request_target(tmp_path):
    from gene_agent.feedback.realworld_diagnostics import RealworldRunDiagnostics
    from gene_agent.motion.model import JointState,JointTrajectory,PlanningSceneRef,MotionRequest,MotionOperation,PoseTarget,CollisionPolicy,MotionResult,PlannerMode
    request=MotionRequest('target-viewer',MotionOperation.PLAN,'right',JointState(('j1',),(0.,)),
        PoseTarget('world_tcp',np.eye(4)),PlanningSceneRef(0,'hash','test'),CollisionPolicy())
    result=MotionResult(request.request_id,request.operation,True,'curobo',PlannerMode.DEVELOPMENT,.1,
        trajectory=JointTrajectory(('j1',),(0.,1.),((0.,),(.1,))))
    recorder=RealworldRunDiagnostics(tmp_path)
    path=recorder.record_trajectory(request,result,stage='move')
    assert path and not recorder.errors
    saved=json.loads((tmp_path/path).read_text())
    assert saved['target']==request.target.to_dict()


def test_legacy_failed_wrap_target_is_indexed_without_a_result_file(tmp_path):
    folder=tmp_path/'push_open/door_wrap/outside_edge';folder.mkdir(parents=True)
    target=np.eye(4);target[:3,3]=[.1,.2,.3]
    value={'phase_id':'push_open/reposition_outside_edge','success':False,'plan':{
        'name':'push_open/reposition_outside_edge','request':{'target':{'frame':'world_tcp','matrix':target.tolist()},
            'start':{'joint_names':['q'],'positions_rad':[.1]},'scene':{'snapshot_sha256':'stage'}},
        'result':{'success':False,'failure':{'kind':'path_not_found','backend_status':'solver_failed',
            'summary':'failed','details':{'failure_category':'path_not_found'}}}}}
    (folder/'transition_result.json').write_text(json.dumps(value))
    (folder/'observed_stage_provenance.json').write_text(json.dumps({'source_frame_number':77}))
    rows=module.stage_failure_evidence(tmp_path)
    assert len(rows)==1 and rows[0]['phase_id']==value['phase_id']
    assert rows[0]['source_frame_number']==77
    np.testing.assert_allclose(rows[0]['target_tcp_pose_world'],target)
    assert rows[0]['selected_fk_tcp_pose_world'] is None
    assert rows[0]['result_ref'].endswith('transition_result.json')
    assert not (folder/'result.json').exists()


def test_confirmed_start_collision_does_not_require_execution_video_or_generic_goal_probe(tmp_path,capsys):
    report=failed_run(tmp_path)
    path=tmp_path/'open_door_first/handle_pull/phase_06/plan.json'
    raw=json.loads(path.read_text())
    raw['failure_evidence']={
        'classification':'confirmed_invalid_start',
        'conclusion':'规划起点手指与门板重叠', 'collection_status':'partial',
        'start':{'checked':True,'scene_collision':True,'self_collision':False,
                 'joint_limit_violation':False,'colliding_obstacles':['door_panel']},
        'goal':{},'facts':['r_inspire_jaw_link22/sphere#136 ↔ door_panel'],
        'budget':{'solver_calls':1,'max_solver_calls':1,
                  'skipped':['world_relaxed_ik'],
                  'skip_reasons':{'world_relaxed_ik':['max_solver_calls_reached']}}}
    path.write_text(json.dumps(raw))
    evidence=module.stage_failure_evidence(tmp_path,report)[0]
    assert evidence['evidence_strength']=='confirmed_configuration'
    assert evidence['root_cause_status']=='confirmed_configuration_violation'
    assert evidence['summary']['scene_collision'] is True
    assert evidence['summary']['start_state_valid'] is False
    assert evidence['summary']['collision_evidence_source']=='failed_request_start'
    assert evidence['summary']['colliding_obstacles']==['door_panel']
    module.print_failure_evidence(evidence)
    out=capsys.readouterr().out
    assert '缺少执行视频' not in out and '没有实际执行视频' not in out
    assert '[unknown] 没有关闭场景碰撞' not in out
    assert '[diagnostic]' in out and 'max_solver_calls_reached' in out
    assert 'scene=True' in out and 'r_inspire_jaw_link22' in out


def test_probe_saved_in_new_evidence_is_not_reported_missing(tmp_path):
    report=failed_run(tmp_path)
    path=tmp_path/'open_door_first/handle_pull/phase_06/plan.json'
    raw=json.loads(path.read_text())
    raw['failure_evidence']={'goal':{'world_obstruction_probe':{
        'world_collision_disabled_for_probe':True,'relaxed_ik_success':True,
        'strict_collision_check':{'scene_collision':True,'self_collision':False,
            'joint_limit_violation':False,'colliding_obstacles':['door_panel']}}}}
    path.write_text(json.dumps(raw))
    evidence=module.stage_failure_evidence(tmp_path,report)[0]
    assert not any('关闭场景碰撞' in text for text in evidence['missing_evidence'])
    assert evidence['summary']['world_disabled_still_failed'] is False
    assert evidence['summary']['collision_evidence_source']=='world_relaxed_ik_solution'
    assert evidence['summary']['colliding_obstacles']==['door_panel']


def test_branch_probe_failure_is_not_indexed_as_terminal_operation_failure(tmp_path):
    report=failed_run(tmp_path)
    path=tmp_path/'open_door_first/handle_pull/phase_06/result.json'
    result=json.loads(path.read_text());result['planning_role']='branch_probe'
    path.write_text(json.dumps(result))
    assert module.stage_failure_evidence(tmp_path,report)==[]
