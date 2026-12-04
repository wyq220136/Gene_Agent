"""仅为cuRobo生成实际门板和工具坐标系中的关门备用目标。"""
from dataclasses import replace
import numpy as np
from gene_agent.realworld.scene import observed_tcp_pose
from gene_agent.tasks.policies.microwave_task.operations.door import apply_selected_push_candidate
from .strategy_planning import frozen_geometry
from .door_wrap import tool_envelope_tcp


def close_route_targets(scene, targets, phase_index, route):
    phase = targets["phases"][phase_index]
    knowledge = targets["knowledge"]
    frozen = frozen_geometry(scene)
    model, data = frozen.model, frozen.data
    panel = model.geom("microwave_door_panel_collision")
    actual = data.geom(panel.id)
    axes = actual.xmat.reshape(3, 3)
    normal_axis = int(np.argmin(panel.size))
    normal = axes[:, normal_axis].copy()
    if phase.name == "retreat":
        nominal = knowledge.door_candidate_sets[-1].candidates[0].surface_normal_world
        if normal @ nominal < 0:
            normal *= -1
        last = knowledge.door_path.waypoints[-1].tcp_pose_world
        length = np.linalg.norm(phase.tcp_pose_world[:3, 3] - last[:3, 3])
        tcp = observed_tcp_pose(scene).copy()
        tcp[:3, 3] += length * normal
        phases = list(targets["phases"])
        phases[phase_index] = replace(phase, tcp_pose_world=tcp)
        return tuple(phases)
    arc_index = 0 if phase.name == "pre_contact" else int(phase.name.removeprefix("push_"))
    candidate = knowledge.door_candidate_sets[arc_index].candidates[route["index"]]
    if phase.name != "pre_contact":
        return apply_selected_push_candidate(targets["phases"], knowledge, phase_index, candidate)
    normal = candidate.surface_normal_world
    top = actual.xpos[2] + np.abs(axes[2]) @ panel.size
    target = candidate.tcp_pose_world.copy()
    group = scene["snapshot"]["active_group"]
    site = data.site(frozen.robot_metadata["tcp_sites"][group])
    rotation = target[:3, :3] @ site.xmat.reshape(3, 3).T
    if route["kind"] == "pad_top":
        face = normal @ actual.xpos + np.abs(normal @ axes) @ panel.size
        lower, upper = np.inf, -np.inf
        for name in frozen.robot_metadata["grippers"][group]["pad_geom_names"]:
            center = target[:3, 3] + rotation @ (data.geom(name).xpos - site.xpos)
            orient = rotation @ data.geom(name).xmat.reshape(3, 3)
            lower = min(lower, normal @ center - np.abs(normal @ orient) @ model.geom(name).size)
            upper = max(upper, center[2] + np.abs(orient[2]) @ model.geom(name).size)
        target[:3, 3] += normal * (face - lower)
        target[2, 3] += top - upper
        candidate = replace(candidate, tcp_pose_world=target.copy())
    phases = list(apply_selected_push_candidate(targets["phases"], knowledge, phase_index, candidate))
    target[:3, 3] += .01 * normal
    clouds = (tool_envelope_tcp(scene)[0] @ target[:3, :3].T + target[:3, 3]).reshape(-1, 8, 3)
    if route["kind"] == "finite_top":
        for axis in range(3):
            if axis == normal_axis:
                continue
            coords = (clouds - actual.xpos) @ axes[:, axis]
            bound = panel.size[axis] + .01
            clouds = clouds[(coords.min(axis=1) <= bound) & (coords.max(axis=1) >= -bound)]
    if len(clouds):
        target[2, 3] += max(0., top + .01 - clouds[:, :, 2].min())
    phases[phase_index] = replace(phase, tcp_pose_world=target)
    return tuple(phases)
