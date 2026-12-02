"""逐角推门的可选换点操作，复用仿真门session的目标公式。"""
from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from gene_agent.tasks.policies.microwave_task.planning.door_session import DoorDebugSession
from gene_agent.realworld.scene import observed_tcp_pose
from .strategy_planning import frozen_geometry


def _geometry_session(case, profile):
    adapter = SimpleNamespace(case=case, _load_push_open_profile=lambda: profile)
    adapter.push_open_recontact_poses = lambda angle: DoorDebugSession.push_open_recontact_poses(adapter, angle)
    return adapter


def insert_profile_reposition(case, phases, profile):
    if profile is None or "reposition_after_40" not in profile:
        return phases
    return DoorDebugSession._insert_push_open_reposition(_geometry_session(case, profile), phases)


def refresh_profile_reposition(scene, targets, index):
    profile = targets.get("push_open_profile")
    phase = targets["phases"][index]
    if profile is None or "reposition_after_40" not in profile or phase.name not in {
            "retract_up", "new_precontact", "new_contact"}:
        return targets
    actual = float(scene["provenance"]["door_angle_rad"])
    if phase.name == "retract_up":
        target = observed_tcp_pose(scene).copy()
        target[2, 3] += float(profile["reposition_after_40"]["retreat_world_z_m"])
    else:
        frozen = frozen_geometry(scene)
        case = SimpleNamespace(model=frozen.model, data=frozen.data)
        pre, contact = _geometry_session(case, profile).push_open_recontact_poses(actual)
        target = pre if phase.name == "new_precontact" else contact
    phases = list(targets["phases"])
    phases[index] = replace(phase, tcp_pose_world=target, door_angle_rad=actual)
    return {**targets, "phases": tuple(phases)}
