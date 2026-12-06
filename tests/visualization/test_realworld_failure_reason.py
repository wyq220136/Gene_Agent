"""具体失败原因必须同时显示数值、接受标志与证据边界。"""
import json
from gene_agent.visualization.realworld_failed_plans import detailed_failure_markdown, primary_failure_index


def test_reach_boundary_and_backend_tcp_disagreement_are_both_visible():
    row={'phase_id':'handle_pull/08_retreat','raw_motion_result':{
        'target_kinematics':{'reach_envelope':{'exact_target_outside_envelope':True,
            'exact_target_excess_m':.0087802,'required_shoulder_wrist_m':.4747802,
            'max_shoulder_wrist_m':.466,'tolerance_target_outside_envelope':False}},
        'ik_diagnostic':{'seed_count':16,'successful_seed_count':0,'selected_seed_index':5,
            'position_tolerance_m':.005,'rotation_tolerance_rad':.05,
            'seeds':[{'index':5,'position_error_m':.00667443,'rotation_error_rad':.01422351,'tcp_pose_converged':False},
                {'index':6,'position_error_m':.00476526,'rotation_error_rad':.0204332,'tcp_pose_converged':True}]},
        'failure_evidence':{'collection_status':'partial','budget':{'skipped':['converged_goal_collision_attribution']},
            'goal':{'world_obstruction_probe':{'world_collision_disabled_for_probe':True,'relaxed_ik_success':False}}}}}
    text=detailed_failure_markdown(row)
    for fact in ['8.78 mm','474.780 mm','466.000 mm','0/16','6.674 mm','5.000 mm','**6**','partial','converged_goal_collision_attribution']:
        assert fact in text
    assert '不能据此证明全局不可达' in text
    assert '仍须核对后端接受及严格约束检查' in text


def test_missing_values_are_not_printed_as_none_or_invented_collision():
    text=detailed_failure_markdown({'phase_id':'unknown'})
    assert '未记录具体原因' in text and 'None' not in text
    assert '场景碰撞=是' not in text and '超出模型伸展界' not in text


def test_confirmed_collision_names_are_retained():
    text=detailed_failure_markdown({'phase_id':'push','summary':{
        'scene_collision':True,'colliding_obstacles':['microwave_door'], 'conclusion':'目标约束检查失败'}})
    assert '场景碰撞' in text and 'microwave_door' in text


def test_terminal_request_wins_over_earlier_rejected_branch(tmp_path):
    rows=[{'error_id':'branch','terminal':False},{'error_id':'stop','terminal':True}]
    assert primary_failure_index(tmp_path,rows)==1
    (tmp_path/'failure_index.json').write_text(json.dumps({'primary_error_id':'stop'}))
    assert primary_failure_index(tmp_path,rows)==1
