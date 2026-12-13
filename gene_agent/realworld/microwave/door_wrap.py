"""拉门后的真实换边路径：先法向脱离，再绕自由边，越顶仅作备用。"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from gene_agent.realworld.reporting import save_optional_json
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .door_clearance import opened_door_geometry
from .door_planning import plan_observed_door_stage, load_planned_door_skill_stage
from .strategy_planning import frozen_geometry, predicted_scene
from gene_agent.realworld.planning import trajectory_end_state
from gene_agent.realworld.scene import observed_tcp_pose


def tool_envelope_tcp(scene):
    """夹爪、安装座和末端腕部碰撞几何的TCP包络；只用于生成净空目标。"""
    frozen = frozen_geometry(scene)
    model, data = frozen.model, frozen.data
    group = scene['snapshot']['active_group']
    site = data.site(frozen.robot_metadata['tcp_sites'][group])
    rotation = site.xmat.reshape(3, 3)
    points, names = [], []
    corners = np.asarray(list(product((-1., 1.), repeat=3)))
    for i in range(model.ngeom):
        body, name = model.body(int(model.geom_bodyid[i])).name, model.geom(i).name
        if not body.startswith(group + '_') or 'visual' in name:
            continue
        if not any(key in body for key in ('link_6', 'gripper', 'jaw', 'wrist_camera')):
            continue
        kind = int(model.geom_type[i])
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[i]); adr, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            vertices = model.mesh_vert[adr:adr+count]
            low, high = vertices.min(axis=0), vertices.max(axis=0)
            local = (low + high)/2 + corners * (high-low)/2
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            local = corners * model.geom_size[i]
        else:
            local = corners * model.geom_rbound[i]
        world = local @ data.geom(i).xmat.reshape(3, 3).T + data.geom(i).xpos
        points.extend((world-site.xpos) @ rotation)
        names.append(name)
    if not points:
        raise ValueError('缺少夹爪及腕部几何，不能生成换边净空目标')
    return np.asarray(points), names


def wrap_phase_routes(scene, targets, *, clearance_m=.015, departure_tilt_deg=0.):
    """按实际门法向和整工具投影生成目标；不进行独立碰撞判定。"""
    pre = next(p for p in targets['phases'] if p.name == 'pre_contact')
    tcp, goal = observed_tcp_pose(scene), pre.tcp_pose_world
    geometry = opened_door_geometry(scene)
    n = np.asarray(geometry['outward_world'])
    tangent = np.r_[geometry['toward_free_edge_xy'], 0.]
    tangent -= np.dot(tangent, n)*n; tangent /= np.linalg.norm(tangent)
    edge = np.r_[geometry['free_edge_xy'], 0.]
    points, names = tool_envelope_tcp(scene)
    departure_rotation = Rotation.from_rotvec(np.cross(n,[0.,0.,1.]) * np.deg2rad(departure_tilt_deg)).as_matrix() @ tcp[:3,:3]
    rotations = Slerp([0., 1.], Rotation.from_matrix(np.stack([departure_rotation,goal[:3,:3]])))(np.linspace(0.,1.,13)).as_matrix()
    swept_all = np.concatenate([points @ r.T for r in rotations])
    initial = points @ departure_rotation.T
    final = points @ goal[:3,:3].T
    # 当前门板外表面坐标含柜体实际倾斜；不把SDK-Z当门板法向。
    frozen = frozen_geometry(scene)
    panel = frozen.model.geom('microwave_door_panel_collision')
    center = frozen.data.geom(panel.id).xpos
    thickness = float(np.min(panel.size))
    # 腕部已高于门顶时不必为了它横向再退一次；逐几何判断高度投影，
    # 仍保留整只工具参与换边/越顶包络，不能只看TCP。
    half_height = float(np.abs(frozen.data.geom(panel.id).xmat.reshape(3,3)[2]) @ panel.size)
    bottom, top = center[2]-half_height-clearance_m, center[2]+half_height+clearance_m
    def near_panel(rotated, height):
        groups = rotated.reshape(-1,8,3)
        mask = (groups[:,:,2].min(axis=1)+height <= top) & (groups[:,:,2].max(axis=1)+height >= bottom)
        return groups[mask].reshape(-1,3) if np.any(mask) else rotated
    initial = near_panel(initial,tcp[2,3])
    final = near_panel(final,goal[2,3])
    swept = np.concatenate([near_panel(points@r.T,min(tcp[2,3],goal[2,3])) for r in rotations])
    outer = thickness + clearance_m - float(np.min(initial @ n))
    escape = tcp.copy()
    escape[:3,:3] = departure_rotation
    distance = max(.03, outer-float(np.dot(tcp[:3,3]-center,n)))
    escape[:3,3] += distance*n
    edge_coordinate = float(np.dot(edge,tangent)) + clearance_m - float(np.min(swept @ tangent))
    outside = escape.copy()
    outside[:3,3] += max(0.,edge_coordinate-float(outside[:3,3]@tangent))*tangent
    # 在外侧同时为整段姿态变化保留法向净空。
    outside[:3,3] += max(0.,thickness+clearance_m-float(np.min(swept@n))-
                              float(np.dot(outside[:3,3]-center,n)))*n
    turn = outside.copy();turn[:3,:3] = goal[:3,:3]
    inside = turn.copy()
    inside_distance = thickness+clearance_m+float(np.max(final@n))
    inside[:3,3] -= (float(np.dot(inside[:3,3]-center,n))+inside_distance)*n
    def phase(name, pose, contact=False, linear=False):
        return replace(pre,phase_id='push_open/wrap_'+name,name='wrap_'+name,
            tcp_pose_world=pose,motion_kind='linear_tcp' if linear else 'plan',
            contact_policy='door_contact' if contact else 'avoid_door')
    free = (phase('disengage',escape,True,True),phase('outside_edge',outside),
            phase('turn_outside',turn),phase('inside_edge',inside))
    # 备用越顶也先脱离。高度根据工具最下点生成，不用固定TCP抬高量。
    high = outside.copy()
    high[2,3] = max(high[2,3],geometry['top_world_z_m']+clearance_m-float(np.min(swept_all[:,2])))
    high_turn = high.copy();high_turn[:3,:3] = goal[:3,:3]
    high_inside = inside.copy();high_inside[2,3] = high[2,3]
    over = (free[0],phase('above_outer',high),phase('turn_above',high_turn),
            phase('above_inner',high_inside),phase('inside_edge',inside))
    evidence = {'outward_normal_world':n.tolist(),'escape_distance_m':distance,
        'tool_geoms':names,'clearance_m':clearance_m,'physics_stepped':False,
        'departure_tilt_deg':departure_tilt_deg,
        'precontact_goal_world':goal.tolist(),'collision_checks':'curobo_only'}
    return (('free_edge',free),('over_top',over)), evidence


def _targets_for(targets, scene, phase):
    return {**targets,'phases':(phase,),
        'collision_snapshot_sha256':scene['snapshot']['snapshot_sha256'],
        'fixed_orientation_phase_ids':(phase.phase_id,),'planning_role':'branch_probe'}


def plan_push_open_wrap(scene, targets, *, planner_pool, output_dir, seed=123, planner_mode=None):
    """完整换边链和同一个pre_contact均求解成功才采纳，不用名义目标探路。"""
    output = Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    # 小幅倾斜释放腕部约束，不移动TCP法向目标到门板内侧。
    candidates=[]
    for tilt in (0.,5.,10.,20.):
        routes,evidence=wrap_phase_routes(scene,targets,departure_tilt_deg=tilt)
        candidates.append((routes,evidence))
    from gene_agent.tasks.policies.microwave_task.planning.door_scene import export_observed_door_stage_scene
    from gene_agent.realworld.planning import prepare_plan_only_context
    first=candidates[0][0][0][1][0]
    selection_scene=export_observed_door_stage_scene(scene,first,output_dir=output/'departure_selection')
    context=prepare_plan_only_context(selection_scene,group=scene['snapshot']['active_group'],
        planner_pool=planner_pool,seed=seed,planner_mode=planner_mode or 'cuda_graph_benchmark')
    start=context['start']
    checks=context['planner'].planner.solve_ik_batch(start.joint_names,start.positions_rad,
        [routes[0][1][0].tcp_pose_world for routes,_ in candidates],diagnose_failures=False)
    departures=[{'tilt_deg':e['departure_tilt_deg'],'success':bool(r['success'])}
        for (_,e),r in zip(candidates,checks)]
    routes_to_try=[(label,phases,e) for route_index in (0,1)
        for (routes,e),check in zip(candidates,checks) if check['success']
        for label,phases in (routes[route_index],)]
    pre = next(p for p in targets['phases'] if p.name=='pre_contact')
    attempts=[]
    report={'success':False,'selected':None,'attempts':attempts,'departure_candidates':departures}
    for label,phases,evidence in routes_to_try:
        label=label+'_tilt_'+str(int(evidence['departure_tilt_deg']))
        current=scene;steps=[];rows=[]
        for index,phase in enumerate((*phases,pre)):
            folder=output/label/f'{index:02d}_{phase.name}'
            planned=plan_observed_door_stage(current,_targets_for(targets,current,phase),
                phase_id=phase.phase_id,planner_pool=planner_pool,output_dir=folder,
                seed=seed,planner_mode=planner_mode)
            rows.append(planned)
            if not planned['success']:
                break
            stage=load_planned_door_skill_stage(planned.get('skill_stage', planned.get('skill_stage_ref')))
            steps.append({'phase':phase,'plan':planned,'stage':stage})
            frozen=frozen_geometry(current)
            endpoint = trajectory_end_state(stage)
            for name,value in zip(endpoint.joint_names, endpoint.positions_rad):
                frozen.data.qpos[frozen.model.joint(name).qposadr[0]]=value
            mujoco.mj_forward(frozen.model,frozen.data)
            current=predicted_scene(current,frozen,folder/'predicted_scene')
        success=len(steps)==len(phases)+1
        attempts.append({'route':label,'success':success,'stages':rows})
        report={'success':success,'selected':label if success else None,'evidence':evidence,
            'attempts':attempts,'departure_candidates':departures}
        save_optional_json(output/'wrap_strategy.json', report)
        if success:
            return {**report,'steps':steps[:-1],'precontact_plan':steps[-1]['plan']}
    save_optional_json(output/'wrap_strategy.json', report)
    return {**report,'steps':[]}


def execute_push_open_wrap(scene, targets, *, observe, make_runtime, planner_pool, output_dir,
                          seed=123, planner_mode=None, preplanned=None):
    """正式执行逐段消费SDK实测起点；中途不调用物体重新感知。"""
    output=Path(output_dir)
    # 预规划分支不会调用规划器建目录；在任何真实动作前准备记录路径。
    output.mkdir(parents=True, exist_ok=True)
    selected=preplanned if preplanned is not None else plan_push_open_wrap(
        scene,targets,planner_pool=planner_pool,output_dir=output/'probe',seed=seed,planner_mode=planner_mode)
    report={k:v for k,v in selected.items() if k!='steps'};report['executions']=[]
    if not selected['success']:
        return scene,report
    for index,step in enumerate(selected['steps']):
        phase=step['phase']
        # Reuse the exact selected path; runtime still reads actual SDK start.
        planned=step['plan']
        row={'phase_id':phase.phase_id,'plan':planned,'trajectory_source':'selected_once_plan'};report['executions'].append(row)
        if not planned['success']:
            report.update(success=False,failure_stage=phase.phase_id);break
        runtime=make_runtime(planned['stage_collision_snapshot_sha256'])
        stage=step.get('stage') or load_planned_door_skill_stage(
            planned.get('skill_stage', planned.get('skill_stage_ref')))
        row['execution']=runtime.run_motion_stage(stage,execute=True)
        if not row['execution'].get('success'):
            report.update(success=False,failure_stage=phase.phase_id);break
        scene=observe()
    save_optional_json(output/'wrap_execution.json', report)
    return scene,report
