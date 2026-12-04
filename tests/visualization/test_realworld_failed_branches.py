import json
import numpy as np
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
