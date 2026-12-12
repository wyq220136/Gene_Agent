"""真机迁移的完整候选、批准缓存和预测状态接线；无设备调用。"""
from types import SimpleNamespace
import json
import numpy as np
import pytest

from gene_agent.realworld.microwave import door_macro, door_planning, plan_only
from gene_agent.realworld.microwave.task import _postcondition_evidence


@pytest.mark.parametrize('primary_success', [True, False])
@pytest.mark.parametrize('skill', ['handle_pull','push_close'])
def test_door_recovery_uses_original_start_and_only_after_complete_primary_failure(
        monkeypatch, tmp_path, primary_success, skill):
    initial={'state':'same original state'}
    phase=SimpleNamespace(skill_id=skill,name='pregrasp')
    primary={'phases':(phase,), 'route_candidate_id':'primary'}
    alternative={'phases':(phase,), 'route_candidate_id':'shoulder_side'}
    calls=[]
    def candidate(scene,targets,index,**kw):
        assert scene is initial and index==0 and kw['seed']==37
        calls.append(targets['route_candidate_id'])
        success=primary_success or targets is alternative
        return {'success':success,'targets':targets,'failure_phase':None if success else 'pregrasp',
                'failure_category':None if success else 'goal_ik_no_solution','plans':{}}
    def alternatives(*args,**kw):
        assert calls==['primary']
        assert not primary_success, '原主路成功时不得展开备用分支'
        yield alternative
    monkeypatch.setattr(door_macro,'_plan_door_candidate',candidate)
    monkeypatch.setattr(door_planning,'handle_pull_alternatives',alternatives)
    monkeypatch.setattr(door_planning,'close_push_alternatives',alternatives)
    result=door_macro.plan_door_macro(initial,primary,0,planner_pool=object(),
        output_dir=tmp_path,seed=37)
    assert result['success']
    assert calls==(['primary'] if primary_success else ['primary','shoulder_side'])
    if not primary_success:
        assert result['primary_failure']['failure_category']=='goal_ik_no_solution'
        assert result['targets'] is alternative


def test_complete_door_preview_consumes_the_same_macro_without_second_solve(monkeypatch,tmp_path):
    from gene_agent.realworld.microwave import contact_offsets
    phases=tuple(SimpleNamespace(skill_id='handle_pull',name=n,phase_id='handle_pull/'+n,
        motion_kind='gripper' if n in {'open','release'} else 'plan',
        gripper_width_m=.02,door_angle_rad=.5) for n in ['open','pull_25','release','retreat'])
    targets={'phases':phases}
    calls=[]
    class World:
        def scene(self):return {'provenance':{'door_angle_rad':0.}}
        def event(self,name,**kw):calls.append(('event',name))
        def motion(self,name,stage,**kw):calls.append(('motion',stage.name))
    def macro(scene,current,index,**kw):
        label=door_macro.macro_name(phases[index]);calls.append(('macro',label))
        return {'success':True,'targets':targets,'wrap':None,'plans':{
            p.phase_id:{'skill_stage_ref':p.phase_id,'stage_collision_snapshot_ref':'actual-request-snapshot'}
            for p in phases if p.motion_kind!='gripper' and door_macro.macro_name(p)==label}}
    monkeypatch.setattr(door_macro,'plan_door_macro',macro)
    monkeypatch.setattr(door_planning,'observed_door_sequence',lambda *a,**kw:('handle_pull',))
    monkeypatch.setattr(contact_offsets,'build_real_door_skill_targets',lambda *a,**kw:targets)
    monkeypatch.setattr(door_planning,'load_planned_door_skill_stage',lambda p:SimpleNamespace(name=p))
    monkeypatch.setattr(door_planning,'plan_observed_door_stage',lambda *a,**kw:pytest.fail('不得再次求解'))
    config=tmp_path/'door.json';config.write_text(json.dumps({}))
    preview=plan_only.TaskPreview(World(),object(),{'door':{'config_path':config,
        'max_door_angle_error_rad':.1}})
    preview.plan_door(SimpleNamespace(name='open_door_first',door_part='open'),tmp_path/'preview')
    assert calls==[('macro','pull'),('event','open_door_first/handle_pull/open'),
        ('motion','handle_pull/pull_25'),('event','open_door_first/handle_pull/release'),
        ('macro','retreat'),('motion','handle_pull/retreat')]


def test_initial_goal_accepts_measured_evidence_and_never_a_planning_assumption():
    actual={'status':'pass','source':'observed_door_angle','evidence':{
        'angle_rad':1.57,'source_frame_number':12}}
    evidence,accepted=_postcondition_evidence('door',{'skills':[],
        'initial_postcondition':actual})
    assert accepted and evidence is actual
    predicted={**actual,'evidence':{**actual['evidence'],'predicted':True}}
    assert _postcondition_evidence('door',{'skills':[],
        'initial_postcondition':predicted})[1] is False


@pytest.mark.parametrize('accepts_pool',[False,True])
def test_preview_preserves_existing_planner_signatures_and_output(monkeypatch,tmp_path,accepts_pool):
    pool=object();calls=[]
    def with_pool(scene,*,planner_pool,output_dir):
        assert planner_pool is pool;calls.append(output_dir);return 'result'
    def without_pool(scene,*,output_dir):calls.append(output_dir);return 'result'
    preview=plan_only.TaskPreview(object(),pool,{'pick':{}})
    assert preview.call(with_pool if accepts_pool else without_pool,{},folder=tmp_path,kind='pick')=='result'
    assert calls==[tmp_path]
