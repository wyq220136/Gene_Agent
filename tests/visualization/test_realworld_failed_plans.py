"""失败显示只读取证据；不把可行标志当碰撞，也不插值伪造路径。"""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from gene_agent.visualization.realworld_failed_plans import (
    failed_plan_entries, collision_reason, show_failure_annotations)


def saved(tmp_path, raw):
    (tmp_path/'plan.json').write_text(json.dumps(raw), encoding='utf-8')
    return dict(phase_id='retreat', result_ref='result.json', plan_ref='plan.json',
        target_tcp_pose_world=np.eye(4), start_joint_names=['right_joint_1'],
        start_joint_positions_rad=[0.], summary={})


def test_failed_ik_is_one_configuration_without_synthetic_path(tmp_path):
    row=saved(tmp_path, {'failure_category':'goal_ik_no_solution','ik_diagnostic':{
        'seeds':[{'index':2,'success':False,'constraint_feasible':False,
            'tcp_pose_converged':False,'joint_positions_rad':[.4],
            'fk_tcp_pose_world':np.eye(4).tolist()}]},'failure_evidence':{'returned_paths':[]}})
    entries=failed_plan_entries(tmp_path,[row])
    assert [e['entry_kind'] for e in entries]==['failed_target','failed_candidate']
    assert 'positions_rad' not in entries[0]
    assert entries[1]['positions_rad'].shape==(1,1)
    assert entries[1]['failure_annotations'][0]['kind']=='ik'
    assert collision_reason({'constraint_feasible':False})==('', 'unknown')


@pytest.mark.parametrize('field,kind,text',[
    ('scene_collision','scene','场景碰撞'),('self_collision','self','自碰撞'),
    ('joint_limit_violation','joint','关节越限')])
def test_real_failed_path_keeps_exact_samples_and_first_invalid_attribution(tmp_path,field,kind,text):
    points=[[0.],[.2],[.3]]
    row=saved(tmp_path, {'failure_evidence':{'returned_paths':[{
        'trajectory_index':0,'positions_rad':points,'first_invalid_waypoint':1,
        'waypoint_validity':[True,False,False],
        'collision':{'checked':True,field:True,'colliding_obstacles':['door']}}]}})
    entries=failed_plan_entries(tmp_path,[row]);path=entries[1]
    assert path['entry_kind']=='failed_trajectory'
    np.testing.assert_array_equal(path['positions_rad'],points)
    assert path['failure_annotations'][0]['sample_index']==1
    assert path['failure_annotations'][0]['kind']==kind
    assert text in path['label']
    assert path['failure_annotations'][1]['kind']=='unknown'
    assert path['time_source']=='sample_index'


def test_unattributed_invalid_waypoint_is_not_called_collision(tmp_path):
    row=saved(tmp_path, {'failure_evidence':{'returned_paths':[{
        'positions_rad':[[0.],[.2]],'first_invalid_waypoint':1,'collision':{
            'checked':False,'scene_collision':None,'self_collision':None}}]}})
    path=failed_plan_entries(tmp_path,[row])[1]
    assert path['failure_annotations'][0]['kind']=='unknown'
    assert '未通过关节配置约束检查' in path['failure_annotations'][0]['text']


def test_markers_use_saved_collision_position_and_fk_waypoint():
    markers=[];labels=[];forks=[]
    app=SimpleNamespace(server=SimpleNamespace(scene=SimpleNamespace(
        add_icosphere=lambda p,**kw:markers.append(kw) or SimpleNamespace(remove=lambda:None),
        add_line_segments=lambda p,**kw:forks.append(kw) or SimpleNamespace(remove=lambda:None),
        add_label=lambda p,t,**kw:labels.append(t) or SimpleNamespace(remove=lambda:None))))
    pose=np.eye(4);pose[:3,3]=[1.,2.,3.]
    row={'failure_annotations':[{'sample_index':1,'kind':'self','text':'自碰撞',
        'tcp_pose_world':pose,'marker':'gripper'},
        {'position_world_m':[.2,.3,.4],'kind':'scene','text':'link_5 / microwave_door',
         'marker':'collision_sphere','radius_m':.035}]}
    show_failure_annotations(app,row,np.array([[0.,0.,0.],[1.,2.,3.]]))
    from gene_agent.visualization.curobo_failure import _fork_segments
    np.testing.assert_allclose(forks[0]['points'],pose[:3,3]+1.8*(np.asarray(_fork_segments(pose))-pose[:3,3]))
    assert len(markers)==1 and markers[0]['radius']==.035
    np.testing.assert_array_equal(markers[0]['position'],[.2,.3,.4])
    assert labels==['自碰撞','link_5 / microwave_door']
