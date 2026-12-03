"""Every requested complete skill is approved once and reuses its formal results."""
from types import SimpleNamespace
import pytest
from gene_agent.realworld.microwave import macro_planning as m

@pytest.mark.parametrize('kind',['pick','insert','extract','table','knob','before_knob'])
@pytest.mark.parametrize('approve',[False,True])
def test_complete_skill_is_planned_then_approved_once_before_any_dispatch(monkeypatch,kind,approve,tmp_path):
    from gene_agent.realworld.microwave import operation_perception
    calls=[];initial={'observed':True};later={'observed':'later'}
    observations=[initial,later]
    def observe():calls.append('observe');return observations.pop(0)
    def approval(scene,label,samples):
        assert scene is initial and label==kind and len(samples)==20
        calls.append('approve');return approve
    observe.approve_macro=approval
    monkeypatch.setattr(operation_perception,'begin_observation_operation',lambda *a,**kw:None)
    @m.approved_plan
    def native_planning(name):calls.append('native:'+name);return {'stage':name,'planning_wall_s':1.5}
    def plan(current_kind,scene,options,active):
        assert scene is initial and current_kind==kind
        native_planning('first');native_planning('second')
        return [{'qpos':[0.]}]*20
    monkeypatch.setattr(m,'_plan_skill',plan)
    @m.approved_skill(kind)
    def skill(*,observe_collision_scene,output_dir,execute):
        assert observe_collision_scene() is initial
        selected=native_planning('first')
        assert selected['stage']=='first' and selected['planning_wall_s']==0.
        assert selected['original_planning_wall_s']==1.5
        calls.append('dispatch:first')
        assert observe_collision_scene() is later
        assert native_planning('second')['stage']=='second';calls.append('dispatch:second')
        return {'success':True}
    result=skill(observe_collision_scene=observe,output_dir=tmp_path,execute=True)
    if approve:
        assert calls==['observe','native:first','native:second','approve','dispatch:first','observe','dispatch:second']
        assert result['macro_approval']['reused_planner_results']==2
    else:
        assert calls==['observe','native:first','native:second','approve']
        assert result['status']=='cancelled'
    assert m._ACTIVE.get() is None

def test_unapproved_motion_cannot_be_silently_planned_after_approval():
    @m.approved_plan
    def plan(name):pytest.fail('must not call planner during execution')
    token=m._ACTIVE.set(m.MacroPlans(mode='consume'))
    try:
        with pytest.raises(RuntimeError,match='outside the approved macro'):plan('unshown')
    finally:m._ACTIVE.reset(token)

def test_distinct_knob_joint_stages_do_not_overwrite_each_other():
    @m.approved_plan
    def plan(stage_target):return stage_target.name
    active=m.MacroPlans();token=m._ACTIVE.set(active)
    try:
        assert plan(SimpleNamespace(name='rotate'))=='rotate'
        assert plan(SimpleNamespace(name='reset'))=='reset'
        active.mode='consume'
        assert plan(SimpleNamespace(name='rotate'))=='rotate'
        assert plan(SimpleNamespace(name='reset'))=='reset'
    finally:m._ACTIVE.reset(token)


from test_microwave_plan_only import observed_scene

@pytest.mark.parametrize('kind',['insert','table'])
@pytest.mark.parametrize('source',['manual_prepared_held_bowl','executed_pick'])
def test_future_hold_preview_uses_explicit_prediction_not_old_physical_report(
        observed_scene,tmp_path,monkeypatch,kind,source):
    from gene_agent.realworld.microwave.plan_only import TaskPreview
    from gene_agent.realworld.microwave.prediction import predicted_report
    previous={'source_format':source,'physical_evidence':'from previous scene'}
    def inspect_preview(self,spec,folder):
        scene=self.world.scene()
        assert predicted_report(scene,self.pick_report,'hold')
        assert predicted_report(scene,self.pick_report['grasp'],'hold')
        assert predicted_report(scene,self.grasp_report,'hold')
        assert self.pick_report is not previous
    monkeypatch.setattr(TaskPreview,'plan_'+kind,inspect_preview)
    m._plan_skill(kind,observed_scene,{'output_dir':tmp_path,'planner_pool':object(),
        'pick_report':previous,'grasp_report':previous},m.MacroPlans())
    assert previous=={'source_format':source,'physical_evidence':'from previous scene'}
