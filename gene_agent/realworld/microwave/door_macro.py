"""Plan a complete door macro once before Viser approval; FK prediction only."""
from dataclasses import replace
from pathlib import Path
from gene_agent.realworld.reporting import save_optional_json
import mujoco
import numpy as np
from .strategy_planning import frozen_geometry,predicted_scene
from .door_planning import (plan_observed_door_stage,load_planned_door_skill_stage,
    select_observed_door_phase_candidate)


def macro_name(phase):
    if phase.skill_id=='handle_pull':
        return 'retreat' if phase.name=='retreat' else 'pull'
    return 'push' if phase.skill_id=='push_open' else 'close'


def plan_door_macro(scene,targets,start_index,*,planner_pool,output_dir,seed=123,planner_mode=None):
    """从同一起态规划完整宏；只有原正式规划失败才使用几何备用目标。"""
    options=dict(planner_pool=planner_pool,seed=seed,planner_mode=planner_mode)
    result=_plan_door_candidate(scene,targets,start_index,output_dir=output_dir,**options)
    label=macro_name(targets['phases'][start_index])
    if result['success'] or label not in {'pull','close'}:
        return result
    from .door_planning import handle_pull_alternatives, close_push_alternatives
    primary_failure=result
    attempts=[{'candidate':'primary','success':False,
               'failure_phase':result.get('failure_phase'),
               'failure_category':result.get('failure_category')}]
    alternatives=(handle_pull_alternatives(scene,targets) if label=='pull' else
                  close_push_alternatives(scene,targets,failure=primary_failure))
    for index,alternative in enumerate(alternatives):
        folder=Path(output_dir)/'recovery'/f'{index:03d}'
        current=_plan_door_candidate(scene,alternative,start_index,output_dir=folder,**options)
        attempts.append({'candidate':alternative.get('route_candidate_id',str(index)),
            'success':current['success'],'failure_phase':current.get('failure_phase'),
            'failure_category':current.get('failure_category'),'report_dir':str(folder)})
        if current['success']:
            current.update(primary_failure=primary_failure,selection_attempts=attempts,
                recovery_policy='same_start_complete_macro_after_primary_native_failure')
            return current
    return {**primary_failure,'selection_attempts':attempts}


def _plan_door_candidate(scene,targets,start_index,*,planner_pool,output_dir,seed=123,planner_mode=None):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    label=macro_name(targets['phases'][start_index]);current=scene
    from .door_push_chain import push_checkpoint_phase
    checkpoint=push_checkpoint_phase(targets,start_index)
    frozen=frozen_geometry(scene);model,data=frozen.model,frozen.data
    group=scene['snapshot']['active_group'];samples=[{'qpos':data.qpos.tolist(),'group':group}]
    plans={};wrap=None;clearance=None;selection={}
    def failed(result):
        # 失败前缀直接交给 Viser，不增加异常路径上的文件写入依赖。
        return {**result,'macro':label,'samples':samples,'prediction_only':True,
                'physics_stepped':False}
    def advance(phase,planned=None):
        nonlocal current
        before=data.qpos.copy()
        if planned is None:
            from gene_agent.tasks.policies.microwave_task.operations.transfer_scene import _set_frozen_gripper_width
            _set_frozen_gripper_width(model,data,frozen.robot_metadata,group,phase.gripper_width_m)
            end=data.qpos.copy()
            for alpha in np.linspace(0,1,10):samples.append({'qpos':((1-alpha)*before+alpha*end).tolist(),'group':group,'phase_id':phase.phase_id})
        else:
            stage=load_planned_door_skill_stage(planned.get('skill_stage', planned.get('skill_stage_ref')))
            path=stage.result.trajectory
            moving=phase.name.startswith(('pull_','swing_','push_'))
            adr=int(model.joint('microwave_door_joint').qposadr[0])
            angle=float(before[adr])
            for i,q in enumerate(path.positions_rad):
                data.qpos[:]=before
                for name,value in zip(path.joint_names,q):data.qpos[model.joint(name).qposadr[0]]=value
                if moving:data.qpos[adr]=angle+(phase.door_angle_rad-angle)*i/max(1,len(path.positions_rad)-1)
                samples.append({'qpos':data.qpos.tolist(),'group':group,'phase_id':phase.phase_id})
        mujoco.mj_forward(model,data)
        current=predicted_scene(current,frozen,output/'states'/f'{len(samples):05d}')
        current['provenance']['door_angle_rad']=float(data.qpos[model.joint('microwave_door_joint').qposadr[0]])
    for index in range(start_index,len(targets['phases'])):
        from .door_reposition import refresh_profile_reposition
        targets=refresh_profile_reposition(current,targets,index)
        phase=targets['phases'][index]
        if macro_name(phase)!=label:break
        if phase.skill_id=='handle_pull' and phase.name=='retreat':
            from gene_agent.realworld.scene import observed_tcp_pose
            from .door_clearance import handle_pull_retreat_pose
            release=next(p for p in targets['phases'] if p.name=='release')
            delta=phase.tcp_pose_world[:3,3]-release.tcp_pose_world[:3,3]
            target,clearance=handle_pull_retreat_pose(current,observed_tcp_pose(current),
                nominal_lift_m=float(delta[2]),nominal_delta_world=delta,
                height_margin_m=float(targets.get('resolved_config',{}).get('handle_to_push_height_margin_m',.01)))
            phase=replace(phase,tcp_pose_world=target)
            phases=list(targets['phases']);phases[index]=phase
            targets={**targets,'phases':tuple(phases),'fixed_orientation_phase_ids':(phase.phase_id,)}
        targets={**targets,'collision_snapshot_sha256':current['snapshot']['snapshot_sha256']}
        if phase.motion_kind=='gripper':advance(phase);continue
        targets,choice=select_observed_door_phase_candidate(current,targets,phase_id=phase.phase_id,
            planner_pool=planner_pool,output_dir=output/f'{index:02d}'/'selection',seed=seed,planner_mode=planner_mode)
        if choice is not None:
            selection[phase.phase_id]=choice
            if not choice['success']:
                return failed({'success':False,'failure_phase':phase.phase_id,'failure_category':'goal_ik_no_solution','selection':choice})
        phase=targets['phases'][index]
        if phase.skill_id=='push_open' and phase.name=='pre_contact':
            from .door_wrap import plan_push_open_wrap
            wrap=plan_push_open_wrap(current,targets,planner_pool=planner_pool,
                output_dir=output/'wrap',seed=seed,planner_mode=planner_mode)
            if not wrap['success']:return failed({'success':False,'failure_phase':phase.phase_id,'failure_category':'door_wrap_failed','plan':wrap})
            for item in wrap['steps']:advance(item['phase'],item['plan'])
            planned=wrap['precontact_plan']
        else:
            planned=plan_observed_door_stage(current,targets,phase_id=phase.phase_id,
                planner_pool=planner_pool,output_dir=output/f'{index:02d}',seed=seed,planner_mode=planner_mode)
        if not planned['success']:
            return failed({'success':False,'failure_phase':phase.phase_id,'failure_category':planned.get('failure_category'),
                'message':planned.get('message'),'plan':planned})
        plans[phase.phase_id]=planned;advance(phase,planned)
        if checkpoint is not None and phase.phase_id==checkpoint.phase_id:
            break
    manifest={'macro':label,'success':True,'motion_phases':list(plans),'samples':samples,
        'prediction_only':True,'physics_stepped':False,'grasp_contact_not_predicted':True}
    save_optional_json(output/'macro_preview.json', manifest)
    return {**manifest,'plans':plans,'targets':targets,'wrap':wrap,'clearance':clearance,'selection':selection}
