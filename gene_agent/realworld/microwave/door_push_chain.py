"""推门宏一次规划、原路径拼接与单次执行；不生成未经规划的连接动作。"""
from dataclasses import replace
from pathlib import Path
import numpy as np
from gene_agent.motion.model import JointTrajectory, MotionOperation
from gene_agent.skills.runtime.planning import SkillStage
from gene_agent.realworld.reporting import save_optional_json
from .door_planning import load_planned_door_skill_stage


def combine_push_stages(stages, *, join_tolerance_rad=1e-5):
    if not stages:
        raise ValueError('没有可拼接的推门阶段')
    first,last=stages[0],stages[-1]
    points=[];times=[];segments=[];elapsed=0.
    for stage in stages:
        if (stage.status!='planned' or stage.request is None or stage.result is None
                or not stage.result.success or stage.result.trajectory is None):
            raise ValueError('整个推门链必须规划成功后才能执行')
        if stage.details.get('execution_forbidden'):
            raise ValueError('禁止把plan_only轨迹用于执行')
        request,result=stage.request,stage.result;path=result.trajectory
        if request.request_id!=result.request_id or request.operation!=result.operation:
            raise ValueError('阶段请求和规划结果不匹配')
        if (request.group!=first.request.group or path.joint_names!=first.result.trajectory.joint_names
                or path.joint_names!=request.start.joint_names or request.target.frame!=first.request.target.frame):
            raise ValueError('推门链活动臂、关节顺序或目标坐标系不同')
        if request.collision_policy!=first.request.collision_policy:
            raise ValueError('推门弧段碰撞策略不一致，不能合并')
        if result.backend!=first.result.backend:
            raise ValueError('推门链规划后端不同')
        q=np.asarray(path.positions_rad);t=np.asarray(path.times_s)
        if len(t)<2 or t[-1]<=t[0]:
            raise ValueError('推门轨迹必须具有正时长')
        if not np.allclose(q[0],request.start.positions_rad,atol=join_tolerance_rad,rtol=0):
            raise ValueError('阶段轨迹起点与请求不一致')
        if points and np.max(np.abs(np.asarray(points[-1])-q[0]))>join_tolerance_rad:
            raise ValueError('推门段边界不连续，拒绝插值补造连接')
        start=1 if points else 0
        segments.append({'phase_id':stage.name,'request_id':request.request_id,
            'snapshot_sha256':request.scene.snapshot_sha256,'start_time_s':elapsed,
            'end_time_s':elapsed+float(t[-1]-t[0]),'source_points':len(t)})
        points.extend(map(tuple,q[start:]));times.extend((elapsed+t[start:]-t[0]).tolist())
        elapsed=times[-1]
    trajectory=JointTrajectory(first.result.trajectory.joint_names,tuple(times),tuple(points))
    request=replace(first.request,request_id=first.request.request_id+'/continuous_push',
        operation=MotionOperation.PLAN,target=last.request.target,joint_target=None,
        pivot_limits=None,approximate_ik_budget=None)
    result=replace(first.result,request_id=request.request_id,operation=request.operation,
        duration_s=sum(stage.result.duration_s for stage in stages),
        goal_state=last.result.goal_state,trajectory=trajectory,
        metrics={**dict(first.result.metrics),'continuous_push_segments':segments,
            'planning_semantics':'all_segment_plans_completed_before_execution',
            'path_semantics':'saved_segmented_linear_tcp; no_new_connector'})
    return SkillStage('push_open/continuous_push','planned',target=last.target,
        request=request,result=result,details={'operation':'plan','continuous_push':True,
            'source_phase_ids':[s.name for s in stages],'segments':segments})


def push_checkpoint_phase(targets, start_index):
    """返回剩余路径中的固定中间点；检查点已执行则返回None。"""
    checkpoint = targets.get("resolved_config", {}).get("push_open_checkpoint_deg")
    if checkpoint is None:
        return None
    checkpoint = np.deg2rad(float(checkpoint))
    for phase in targets["phases"][start_index:]:
        if (phase.skill_id == "push_open" and phase.name.startswith("push_")
                and np.isclose(phase.door_angle_rad, checkpoint, atol=1e-9, rtol=0)):
            return phase
    # 起点在检查点之前时不能默默退化成一口气执行到终点。
    moving = [phase for phase in targets["phases"][start_index:]
              if phase.skill_id == "push_open" and phase.name.startswith("push_")]
    if moving and moving[0].door_angle_rad < checkpoint < moving[-1].door_angle_rad:
        raise ValueError("推门路径缺少固定检查角的精确边界")
    return None


def prepare_push_chain(scene, targets, start_index, *, planner_pool, output_dir,
                       seed=123, planner_mode=None, preplanned=None):
    """整条链规划完成或复用已审批结果；任何失败都不允许消费部分前缀。"""
    from .door_macro import plan_door_macro
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    macro=preplanned if preplanned is not None else plan_door_macro(scene,targets,start_index,
        planner_pool=planner_pool,output_dir=output/'macro',seed=seed,planner_mode=planner_mode)
    if not macro['success']:
        return macro,None
    targets=macro['targets'];phases=[];stages=[]
    checkpoint=push_checkpoint_phase(targets,start_index)
    for phase in targets['phases'][start_index:]:
        if phase.skill_id!='push_open' or not phase.name.startswith('push_'):
            break
        planned=macro['plans'].get(phase.phase_id)
        if planned is None or not planned.get('success'):
            raise ValueError('连续推门缺少成功规划：'+phase.phase_id)
        phases.append(phase);stages.append(load_planned_door_skill_stage(
            planned.get('skill_stage', planned.get('skill_stage_ref'))))
        if checkpoint is not None and phase.phase_id == checkpoint.phase_id:
            break
    combined=combine_push_stages(stages)
    if targets.get('resolved_config',{}).get('push_open_checkpoint_deg') is not None:
        combined=replace(combined,name=f"push_open/continuous_push_to_{np.rad2deg(phases[-1].door_angle_rad):g}")
    path=output/'continuous_push_stage.json'
    save_optional_json(path, combined.to_dict())
    return {**macro,'chain_phases':phases,'continuous_stage_ref':str(path)},combined
