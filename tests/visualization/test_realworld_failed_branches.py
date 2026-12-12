import json
import numpy as np
import pytest
from gene_agent.visualization.realworld_failed_plans import viewer_failures


def test_viewer_includes_failed_probe_without_rewriting_terminal_failure(tmp_path):
    p=tmp_path/'probe';p.mkdir()
    (p/'plan.json').write_text(json.dumps({'success':False,'failure_category':'goal_ik_no_solution'}))
    (p/'result.json').write_text(json.dumps({'phase_id':'wrap','planning_role':'branch_probe',
        'success':False,'effective_tcp_pose_world':np.eye(4).tolist()}))
    known=[]
    rows=viewer_failures(tmp_path,known)
    assert len(rows)==1 and rows[0]['plan_ref']=='probe/plan.json'
    assert '失败筛选分支' in rows[0]['phase_id'] and known==[]


@pytest.mark.parametrize('status', ['planning', 'planned'])
def test_full_preview_hides_rejected_candidates_and_stale_index_without_terminal_error(tmp_path, status):
    from gene_agent.visualization.realworld_failed_plans import failed_plan_entries
    folder = tmp_path/'insert_bowl/preplace/sequence_screen/candidate_001/retreat_0.0/retreat_lift'
    folder.mkdir(parents=True)
    path = folder/'stage.json'
    original = json.dumps(dict(success=False, stage_name='retreat_lift',
        target_world_tcp=np.eye(4).tolist(), stage=dict(name='retreat_lift',
        result=dict(success=False, failure=dict(kind='path_collision', summary='顶板碰撞',
            details=dict(failure_category='path_collision'))))))
    path.write_text(original)
    # 已保存的旧错误索引也不能越过当前完整任务的终态判定。
    (tmp_path/'failure_index.json').write_text(json.dumps(dict(errors=[dict(
        error_id='candidate_collision', failure_owner='collision_postcheck', terminal=True,
        phase='insert_bowl/retreat_lift', result_ref=str(path.relative_to(tmp_path)))])))
    (tmp_path/'task_result.json').write_text(json.dumps(dict(mode='plan_only',
        status=status, first_failure=None, planning_success=status == 'planned')))
    known = [dict(phase_id='insert_bowl/retreat_lift', terminal=True,
        plan_ref=str(path.relative_to(tmp_path)), result_ref=str(path.relative_to(tmp_path)))]
    assert viewer_failures(tmp_path, known) == []
    assert failed_plan_entries(tmp_path, viewer_failures(tmp_path, known)) == []
    assert path.read_text() == original
    assert len(known) == 1


def test_terminal_failure_retains_current_step_and_excludes_recovered_previous_step(tmp_path):
    for step in ('insert_bowl', 'extract_bowl'):
        folder = tmp_path/step/'prefix/candidate_001'
        folder.mkdir(parents=True)
        (folder/'stage.json').write_text(json.dumps(dict(success=False,
            target_world_tcp=np.eye(4).tolist(), stage_name='preplace', stage=dict(name='preplace',
            result=dict(success=False, failure=dict(kind='path_collision', summary='顶板碰撞',
                details=dict(failure_category='path_collision')))))))
    report = dict(mode='plan_only', status='planning_failed', first_failure=dict(
        step_id='extract_bowl', code='extract_prefix_failed', message='取碗规划失败'))
    (tmp_path/'task_result.json').write_text(json.dumps(report))
    rows = viewer_failures(tmp_path, [])
    assert any(row.get('error_id') == 'task_failure' and row['terminal'] for row in rows)
    assert any(row.get('plan_ref', '').startswith('extract_bowl/') for row in rows)
    assert all(not row.get('plan_ref', '').startswith('insert_bowl/') for row in rows)
