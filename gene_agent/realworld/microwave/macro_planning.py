"""Complete non-door skill planning, one approval, then reuse selected plans.

Future object attachment/release in the preview is an explicit prediction.
Real execution and physical completion checks remain in the existing skill.
"""
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass,field,replace
from functools import wraps
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
import traceback
import numpy as np
from gene_agent.realworld.reporting import save_optional_json

_ACTIVE=ContextVar('approved_macro_planning',default=None)
_STANDALONE_PICK=ContextVar('standalone_pick_preview',default=False)

@contextmanager
def candidate_planning_scope():
    """候选分支不写审批缓存；只有选中的正式阶段随后进入 capture。"""
    token=_ACTIVE.set(None)
    try:yield
    finally:_ACTIVE.reset(token)

@contextmanager
def standalone_pick_preview():
    """只由独立 pick_bowl 入口启用，退出/取消/异常时均恢复原作用域。"""
    token=_STANDALONE_PICK.set(True)
    try:yield
    finally:_STANDALONE_PICK.reset(token)

def _reused_stage(stage):
    if stage.result is None:return stage
    result=stage.result
    return replace(stage,result=replace(result,duration_s=0.,metrics={**result.metrics,
        'macro_plan_reused':True,'original_planning_duration_s':result.duration_s}))

def _reused_report(report):
    if not isinstance(report,dict):return report
    result={**report,'macro_plan_reused':True}
    for key in ('planning_wall_s','planning_duration_s'):
        if key in result:
            result['original_'+key]=result[key];result[key]=0.
    for key in ('stage','lift_stage','preplace_stage','insert_stage','place_stage','held_turn_stage',
                'pre_extract_1_stage','pre_extract_2_stage','grasp_stage'):
        if key in result and hasattr(result[key],'request'):result[key]=_reused_stage(result[key])
    return result

@dataclass
class MacroPlans:
    mode:str='capture'
    reports:dict=field(default_factory=dict)
    stages:dict=field(default_factory=dict)
    hits:list=field(default_factory=list)
    standalone_pick_preview:bool=False
    preview_samples:list=field(default_factory=list)

def approved_plan(fn):
    """Capture the formal planner result; execution never re-solves it."""
    sig=signature(fn)
    @wraps(fn)
    def call(*args,**kwargs):
        active=_ACTIVE.get()
        if active is None:return fn(*args,**kwargs)
        bound=sig.bind_partial(*args,**kwargs).arguments
        slot=bound.get('stage_name',bound.get('phase_id',bound.get('name',
            getattr(bound.get('stage_target'),'name',''))))
        key=(fn.__module__,fn.__name__,str(slot))
        if active.mode=='consume':
            if key not in active.reports:
                raise RuntimeError(f'Motion is outside the approved macro: {fn.__name__}/{slot}')
            active.hits.append(key)
            return _reused_report(active.reports[key])
        result=fn(*args,**kwargs)
        if isinstance(result,dict):
            stage=result.get('stage')
            if (getattr(stage,'name',None)=='approach' and stage.result is not None
                    and stage.result.success and stage.result.backend=='composite'):
                from .pick_preview_compat import prepare_approach_preview
                stage,_=prepare_approach_preview(stage)
                result={**result,'stage':stage}
        active.reports[key]=result
        return result
    return call

def selected_macro_stage(stage):
    active=_ACTIVE.get()
    if active is None or active.mode!='consume':return None
    approved=active.stages.get(stage.name)
    if approved is None:raise RuntimeError(f'Motion not shown in the approved macro: {stage.name}')
    return _reused_stage(approved)

def macro_execution_active():
    active=_ACTIVE.get()
    return active is not None and active.mode=='consume'

def approved_skill(kind):
    def decorate(fn):
        sig=signature(fn)
        @wraps(fn)
        def call(*args,**kwargs):
            bound=sig.bind_partial(*args,**kwargs)
            bound.apply_defaults()
            options=dict(bound.arguments)
            observe=options.get('observe_collision_scene')
            approval=getattr(observe,'approve_macro',None)
            if not options.get('execute',False) or approval is None or _ACTIVE.get() is not None:
                return fn(*args,**kwargs)
            from .operation_perception import begin_observation_operation
            operation={'pick':'pick_bowl','insert':'insert_bowl','extract':'extract_bowl',
                'table':'place_bowl_on_table','knob':'rotate_knob','before_knob':'transition'}[kind]
            begin_observation_operation(observe,operation)
            scene=observe()
            begin=getattr(approval,'begin',None)
            if begin is not None:begin(scene,kind)
            active=MacroPlans(standalone_pick_preview=(kind=='pick' and _STANDALONE_PICK.get()))
            token=_ACTIVE.set(active)
            try:
                samples=_plan_skill(kind,scene,options,active)
            except Exception as error:
                failure=getattr(error,'failure',None) or {'code':'macro_planning_failed',
                    'message':f'{type(error).__name__}: {error}'}
                failure={**failure,'traceback':traceback.format_exc()}
                failed=getattr(approval,'failed',None)
                if failed is not None:failed(scene,kind,failure,samples=active.preview_samples)
                folder=Path(options['output_dir'])/'approved_macro'
                save_optional_json(folder/'macro_failure.json',failure,default=str)
                return {'success':False,'status':'failed','first_failure':failure,
                    'macro_approval':{'macro':kind,'approved':False,'hardware_commands':0}}
            finally:_ACTIVE.reset(token)
            if not approval(scene,kind,samples):
                return {'success':False,'status':'cancelled','first_failure':{
                    'code':'operator_rejected','message':'Viser macro was not approved'}}
            active.mode='consume'
            # The planning input was already observed. Do not collect it a second time.
            first=[scene]
            @wraps(observe)
            def initial_then_live(*a,**kw):
                return first.pop() if first else observe(*a,**kw)
            for attr in getattr(observe,'__dict__',{}):setattr(initial_then_live,attr,getattr(observe,attr))
            options['observe_collision_scene']=initial_then_live
            token=_ACTIVE.set(active)
            try:
                result=fn(**options)
                result['macro_approval']={'macro':kind,'approved':True,'complete_preview':True,
                    'reused_planner_results':len(active.hits),'prediction_is_not_physical_success':True}
                folder=Path(options['output_dir'])/'approved_macro'
                save_optional_json(folder/'execution_cache.json',result['macro_approval'])
                return result
            finally:_ACTIVE.reset(token)
        return call
    return decorate

def _plan_skill(kind,scene,options,active):
    from .plan_only_world import PlanOnlyWorld
    from .contact_offsets import real_task_preview
    approval=getattr(options.get('observe_collision_scene'),'approve_macro',None)
    def update(world):
        active.preview_samples=_preview_samples(world)
        callback=getattr(approval,'update_preview',None)
        if callback is not None:callback(scene,kind,active.preview_samples)
    class ExecutionMacroWorld(PlanOnlyWorld):
        def save_replay(self):
            # 实时预览通过 IPC 传递，回放归档失败不改变已生成的内存轨迹。
            try:super().save_replay()
            except OSError as error:
                print(f'[archive] 真机预览归档写入失败：{error}',flush=True)

        def motion(self,name,stage,**kwargs):
            if (stage.name=='approach' and stage.status=='planned'
                    and stage.result is not None and stage.result.success
                    and stage.result.backend=='composite'):
                from .pick_preview_compat import prepare_approach_preview
                stage,_=prepare_approach_preview(stage)
            # Keep the formal contract, not the execution-forbidden replay row.
            active.stages[stage.name]=stage
            result=super().motion(name,stage,**kwargs)
            update(self)
            return result
        def event(self,*args,**kwargs):
            result=super().event(*args,**kwargs)
            update(self)
            return result
    output=Path(options['output_dir'])/'approved_macro'
    world=ExecutionMacroWorld(scene,output,max_start_error_rad=options.get('max_start_error_rad',.02))
    scope={name:dict(options) for name in ('pick','insert','extract','table','knob','door')}
    planner=real_task_preview(world,options['planner_pool'],scope)
    planner.include_before_knob_transition=False
    if kind in {'insert','table'}:
        world.attachment=np.linalg.inv(world.tcp())@world.pose('bowl')
        world._scene=None
        held=world.hold_report('observed_macro_start')
        # Only the initial geometry is measured. Future preview states use an
        # explicit hold assumption, never a physical report bound to an older scene.
        # The original runner still receives and checks the original real report.
        planner.pick_report={**held,'grasp':held}
        if kind == "insert":
            for key in ("insert_lookahead", "insert_lookahead_ref"):
                if key in options.get("pick_report", {}):
                    planner.pick_report[key] = options["pick_report"][key]
        planner.grasp_report=held
    try:
        if kind=='before_knob':
            from .task_transitions import before_knob_targets
            from .strategy_planning import plan_stage
            for i,(pid,target,joint_target,speed) in enumerate(before_knob_targets(world.scene())[0]):
                result=plan_stage(world.scene(),pid,target,planner_pool=options['planner_pool'],
                    output=output/str(i),joint_target=joint_target,seed=options.get('seed',123))
                if not result['success']:raise RuntimeError(f'Macro planning failed: {pid}')
                world.motion(pid,result['stage'])
        else:
            with world.capture_snapshots():
                getattr(planner, 'plan_'+kind)(SimpleNamespace(name=kind), output/kind)
    finally:
        active.preview_samples=_preview_samples(world)
        world.save_replay()
    return active.preview_samples

def _preview_samples(world):
    return [{'qpos':row['qpos'],'group':row['robot_group'],'phase_id':stage['name']} for stage in world.stages
        for index,row in enumerate(stage.get('planned_replay_samples',()))
        # 与共享组合轨迹一致，只在相邻子段交界处去掉重复首帧。
        if not (index==0 and stage.get('details',{}).get('standalone_pick_preview',{}).get('segment_index',0)>0)]
