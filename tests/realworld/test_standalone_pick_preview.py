"""独立 Pick 预览的真实组合生产者、审批缓存和作用域回归；无硬件。"""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gene_agent.motion.model import (
    JointState, JointTrajectory, MotionOperation, MotionResult, PlanningSceneRef)
from gene_agent.realworld.microwave import macro_planning as m
from gene_agent.realworld.microwave.pick_preview_compat import prepare_approach_preview
from gene_agent.realworld.microwave.plan_only_world import PlanOnlyWorld
from gene_agent.skills.library.pick.approach import plan_aligned_approach
from gene_agent.skills.runtime.planning import SkillStage
from test_microwave_plan_only import observed_scene, stage_for


def composite_for(world, *, pivot=False):
    """只替换求解器返回；组合由正式 plan_aligned_approach 产生。"""
    from gene_agent.motion.curobo.scene import export_self_collision_only_snapshot
    seed = stage_for(world)
    base = world.tcp().copy()
    q0 = np.asarray(seed.request.start.positions_rad)
    target = base.copy()
    target[0, 3] += .001
    if pivot:
        target[:3, :3] = base[:3, :3] @ Rotation.from_euler('z', .02).as_matrix()
    request = replace(seed.request, request_id='selected:approach',
        operation=MotionOperation.LINEAR_TCP,
        target=replace(seed.request.target, matrix=target))
    strict = request.scene
    if pivot:
        layer = export_self_collision_only_snapshot(world.scene()['snapshot'],
                                                    world.output/'strict_layer')
        strict = PlanningSceneRef(world.revision, layer['snapshot_sha256'], layer['scope'])

    class SolverBoundary:
        linear_path_limits = None

        def fk(self, state):
            q = np.asarray(state.positions_rad)
            pose = base.copy()
            pose[0, 3] += q[0]-q0[0]
            pose[:3, :3] = base[:3, :3] @ Rotation.from_euler('z', q[-1]-q0[-1]).as_matrix()
            return pose

        def plan(self, child):
            end = np.asarray(child.start.positions_rad).copy()
            end[0] = q0[0]+child.target.matrix[0, 3]-base[0, 3]
            end[-1] = q0[-1]+Rotation.from_matrix(
                base[:3, :3].T @ child.target.matrix[:3, :3]).as_rotvec()[2]
            start = np.asarray(child.start.positions_rad)
            trajectory = JointTrajectory(world.names, (0., .1, .2),
                tuple(tuple(q) for q in np.linspace(start, end, 3)))
            return MotionResult(child.request_id, child.operation, True, 'curobo',
                child.planner_mode, .1, goal_state=JointState(world.names, tuple(end)),
                trajectory=trajectory)

    result, details, _ = plan_aligned_approach(SolverBoundary(), SolverBoundary(), request, strict)
    assert result.success
    return SkillStage('approach', 'planned', request.target, request, result,
                      {'approach_composition': details})


@pytest.mark.parametrize('pivot', [False, True])
def test_shared_producer_is_compatible_without_changing_trajectory(observed_scene, tmp_path, pivot):
    world = PlanOnlyWorld(observed_scene, tmp_path/'preview', max_start_error_rad=.02)
    original = composite_for(world, pivot=pivot)
    raw = deepcopy(original.to_dict())
    assert original.result.request_id == original.request.request_id
    parent, leaves = prepare_approach_preview(original)
    assert original.to_dict() == raw
    assert parent.name == 'approach'
    assert parent.result.backend == 'composite'
    assert parent.result.request_id == parent.request.request_id
    assert parent.result.trajectory is original.result.trajectory
    assert len(leaves) == (2 if pivot else 1)
    displayed = []
    for index, leaf in enumerate(leaves):
        world.motion('pick/'+leaf.name, leaf)
        row = world.stages[-1]
        assert json.loads(open(row['collision_snapshot_ref']).read())['snapshot_sha256'] == leaf.request.scene.snapshot_sha256
        displayed.extend(leaf.result.trajectory.positions_rad[index > 0:])
    np.testing.assert_array_equal(displayed, parent.result.trajectory.positions_rad)
    np.testing.assert_array_equal(world.state()['qpos'], world.stages[-1]['planned_replay_samples'][-1]['qpos'])
    assert prepare_approach_preview(parent)[0].to_dict() == parent.to_dict()


@pytest.mark.parametrize('pivot', [False, True])
def test_reused_composite_keeps_preview_and_collision_references(observed_scene, tmp_path, pivot):
    import os
    from gene_agent.realworld.microwave.planning_reuse import reuse_selected_motion
    world = PlanOnlyWorld(observed_scene, tmp_path/'preview', max_start_error_rad=.02)
    original = composite_for(world, pivot=pivot)
    source = deepcopy(original.to_dict())
    composition = original.details['approach_composition']
    strict_hash = composition['segments'][0]['request']['scene']['snapshot_sha256']
    selection = {'reuse_process_id': os.getpid(), 'planning_reuse_identity': 'same',
        'stage_collision_snapshot_sha256': {'pregrasp': strict_hash},
        'stage_collision_geometry_sha256': {'pregrasp': 'strict', 'approach': 'contact'},
        'plan': {'stages': [{**original.to_dict(), 'request': None, 'details': composition}]}}
    request = replace(original.request, request_id='current:approach',
                      scene=replace(original.request.scene, revision=31))
    result, details, reason = reuse_selected_motion(selection, 'approach', request,
        identity='same', strict_snapshot_sha256=strict_hash,
        geometry_identities=selection['stage_collision_geometry_sha256'])
    assert reason == 'exact_request_reused'
    stage = replace(original, request=request, result=result,
                    details={'approach_composition': details})
    _, leaves = prepare_approach_preview(stage)
    assert all(leaf.result.metrics['request_reuse']['backend_evaluated'] is False for leaf in leaves)
    assert result.trajectory == original.result.trajectory
    assert original.to_dict() == source
    world.motion('pick/approach', stage)
    assert len(world.stages) == len(leaves)


@pytest.mark.parametrize('damage', ['backend', 'child_id', 'parent_id', 'operation',
                                  'phase_order', 'missing_segments', 'positions', 'times', 'scene',
                                  'junction_start', 'junction_first_point'])
def test_unrelated_or_inconsistent_results_remain_rejected(observed_scene, tmp_path, damage):
    world = PlanOnlyWorld(observed_scene, tmp_path/'preview', max_start_error_rad=.02)
    original = composite_for(world, pivot=True)
    details = deepcopy(original.details)
    rows = details['approach_composition']['segments']
    result = original.result
    if damage == 'backend': rows[-1]['result']['backend'] = 'diagnostic'
    elif damage == 'child_id': rows[-1]['result']['request_id'] = 'another-request'
    elif damage == 'parent_id': result = replace(result, request_id='another-parent')
    elif damage == 'operation': rows[0]['result']['operation'] = 'plan'
    elif damage == 'phase_order': rows.reverse()
    elif damage == 'missing_segments': details['approach_composition']['segments'] = []
    elif damage == 'scene': rows[-1]['request']['scene']['snapshot_sha256'] = 'other-scene'
    elif damage == 'junction_start': rows[-1]['request']['start']['positions_rad'][0] += .1
    elif damage == 'junction_first_point': rows[-1]['result']['trajectory']['positions_rad'][0][0] += .1
    elif damage == 'positions':
        q = np.asarray(result.trajectory.positions_rad).copy(); q[1, 0] += .01
        result = replace(result, trajectory=replace(result.trajectory, positions_rad=tuple(map(tuple, q))))
    elif damage == 'times':
        ts = np.asarray(result.trajectory.times_s).copy(); ts[1] += .001
        result = replace(result, trajectory=replace(result.trajectory, times_s=tuple(ts)))
    with pytest.raises(ValueError):
        prepare_approach_preview(replace(original, result=result, details=details))
    assert not world.stages


@pytest.mark.parametrize('pivot', [False, True])
@pytest.mark.parametrize('approve', [False, True])
@pytest.mark.parametrize('standalone', [False, True])
def test_macro_shows_and_reuses_exact_parent_with_no_replanning(
        observed_scene, tmp_path, monkeypatch, pivot, approve, standalone):
    from gene_agent.realworld.microwave.plan_only import TaskPreview
    from gene_agent.realworld.runtime import RealWorldRuntime
    from test_runtime import FakeRobot
    calls = []; captured = {}; shown = []; events = []

    @m.approved_plan
    def planning(*, stage_name):
        calls.append(stage_name)
        world = captured['world']
        stage = composite_for(world, pivot=pivot) if stage_name == 'approach' else replace(
            stage_for(world), name=stage_name)
        captured[stage_name] = stage
        return {'success': True, 'stage': stage}

    def preview(self, spec, folder):
        captured['world'] = self.world
        self.world.event('pick/open', width=.04)
        for name in ['pregrasp', 'approach']:
            self.motion('pick/'+name, planning(stage_name=name))
        self.world.event('pick/close', width=.007)
        self.world.event('pick/attach', attach=True, assumption='test prediction only')
        self.motion('pick/lift', planning(stage_name='lift'))
        self.world.event('pick/hold', duration_s=.1)
    monkeypatch.setattr(TaskPreview, 'plan_pick', preview)

    def observe(): return observed_scene
    def approval(scene, kind, samples):
        assert kind == 'pick'
        shown.extend(samples)
        events.append('approve')
        return approve
    observe.approve_macro = approval

    @m.approved_skill('pick')
    def skill(*, observe_collision_scene, output_dir, execute, planner_pool):
        count = len(calls)
        parent = planning(stage_name='approach')['stage']
        assert parent.result.request_id == parent.request.request_id
        assert parent.result.backend == 'composite'
        assert m._ACTIVE.get().stages['approach'].result.trajectory == parent.result.trajectory
        robot = FakeRobot(); robot.state = parent.request.start
        seen = []
        robot.preflight_trajectory = lambda trajectory, **kw: seen.append(trajectory)
        runtime = RealWorldRuntime(robot, scene_snapshot_sha256=parent.request.scene.snapshot_sha256,
            max_start_error_rad=.02, tcp_height_fn=lambda q:.2, min_tcp_z_m=.08)
        checked = runtime.run_motion_stage(parent, execute=False)
        assert checked['success'] and checked['status'] == 'validated'
        assert robot.calls == 0 and seen[0] is parent.result.trajectory
        dispatched = runtime.run_motion_stage(parent, execute=True)
        assert dispatched['success'] and dispatched['status'] == 'executed'
        assert robot.calls == 1 and seen[-1] is parent.result.trajectory
        assert len(calls) == count
        events.append('consume')
        return {'success': True}

    with m.standalone_pick_preview() if standalone else nullcontext():
        report = skill(observe_collision_scene=observe, output_dir=tmp_path,
                       execute=True, planner_pool=object())
    assert calls == ['pregrasp', 'approach', 'lift']
    assert events == (['approve', 'consume'] if approve else ['approve'])
    qshown = [row['qpos'] for row in shown if row['phase_id'].startswith('pick/approach/')]
    names = captured['world'].names
    model = captured['world'].model
    indices = [model.jnt_qposadr[model.joint(n).id] for n in names]
    np.testing.assert_array_equal(np.asarray(qshown)[:, indices], captured['approach'].result.trajectory.positions_rad)
    assert m._STANDALONE_PICK.get() is False and m._ACTIVE.get() is None
    if approve: assert report['macro_approval']['approved']
    else: assert report['status'] == 'cancelled'


@pytest.mark.parametrize('failure', [False, True])
def test_only_standalone_dispatch_enables_compatibility_and_resets(monkeypatch, tmp_path, failure):
    from gene_agent.realworld.microwave import task
    seen = []
    def runner(**kwargs):
        seen.append(m._STANDALONE_PICK.get())
        if failure: raise RuntimeError('test error')
        return {'success': True}
    monkeypatch.setattr(task, 'run_observed_bowl_pick', runner)
    options = dict(name='pick_bowl', observe_collision_scene=lambda:{}, make_runtime=object(),
                   planner_pool=object(), output_dir=tmp_path, options={}, execute=True)
    if failure:
        with pytest.raises(RuntimeError, match='test error'):
            task.run_observed_microwave_subtask(**options)
    else:
        task.run_observed_microwave_subtask(**options)
    assert seen == [True]
    assert m._STANDALONE_PICK.get() is False
    # 完整任务/直接调用不启用独立入口作用域。
    assert m.MacroPlans().standalone_pick_preview is False


@pytest.mark.parametrize('pivot', [False, True])
def test_full_task_macro_and_plan_only_accept_composite_without_standalone_scope(
        observed_scene, tmp_path, monkeypatch, pivot):
    from gene_agent.realworld.microwave.plan_only import TaskPreview
    captured = {}
    def preview(self, spec, folder):
        stage = composite_for(self.world, pivot=pivot)
        captured['stage'] = stage
        self.motion('pick/approach', {'success': True, 'stage': stage})
    monkeypatch.setattr(TaskPreview, 'plan_pick', preview)
    active = m.MacroPlans()
    samples = m._plan_skill('pick', observed_scene,
        {'output_dir': tmp_path/'macro', 'planner_pool': object()}, active)
    assert samples and active.stages['approach'].result.backend == 'composite'
    assert active.stages['approach'].result.trajectory is captured['stage'].result.trajectory
    world = PlanOnlyWorld(observed_scene, tmp_path/'plain', max_start_error_rad=.02)
    stage = composite_for(world, pivot=pivot)
    world.motion('all/pick/approach', stage)
    assert len(world.stages) == (2 if pivot else 1)
    assert all(row['result']['backend'] == 'curobo' for row in world.stages)
    assert all(row['execution_forbidden'] for row in world.stages)
    np.testing.assert_array_equal([world.joint(n) for n in world.names],
                                  stage.result.trajectory.positions_rad[-1])


@pytest.mark.parametrize('pivot', [False, True])
def test_legacy_composite_id_is_mapped_without_altering_source(observed_scene, tmp_path, pivot):
    world = PlanOnlyWorld(observed_scene, tmp_path/'legacy', max_start_error_rad=.02)
    stage = composite_for(world, pivot=pivot)
    legacy = replace(stage, result=replace(stage.result,
        request_id=stage.request.request_id+':composite'))
    raw = deepcopy(legacy.to_dict())
    parent, _ = prepare_approach_preview(legacy)
    assert parent.result.request_id == parent.request.request_id
    assert parent.details['standalone_pick_preview']['original_result_request_id'].endswith(':composite')
    assert legacy.to_dict() == raw
    assert prepare_approach_preview(parent)[0].to_dict() == parent.to_dict()
    world.motion('legacy/approach', legacy)
    assert world.stages


def test_shared_producer_failure_also_preserves_parent_request_identity(observed_scene, tmp_path):
    from gene_agent.motion.model import MotionFailure, MotionFailureKind
    world = PlanOnlyWorld(observed_scene, tmp_path/'failure', max_start_error_rad=.02)
    seed = composite_for(world)
    class FailedSolver:
        def fk(self, state): return seed.request.target.matrix
        def plan(self, request):
            return MotionResult(request.request_id, request.operation, False, 'curobo',
                request.planner_mode, 0., failure=MotionFailure(
                    MotionFailureKind.CONSTRAINT_VIOLATION, 'injected planner failure'))
    result, details, _ = plan_aligned_approach(
        FailedSolver(), FailedSolver(), seed.request, seed.request.scene)
    assert not result.success and result.request_id == seed.request.request_id
    assert details['segments'][0]['result']['failure']
