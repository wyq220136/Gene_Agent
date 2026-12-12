"""关闭公共运动记录时仍保存失败诊断，且不触发额外规划调用。"""
import json
from types import SimpleNamespace

import numpy as np

from gene_agent.motion import JointState, PlannerMode, PlanningSceneRef
from gene_agent.motion.curobo.adapter import CuroboPlannerAdapter
from gene_agent.realworld.microwave import strategy_planning as planning
from gene_agent.realworld.microwave.plan_only_world import preview_progress_scope
from gene_agent.visualization.realworld_failed_plans import viewer_failures
from gene_agent.visualization.failure_log import failure_log_lines


def test_failed_stage_archives_backend_points_and_emits_live_failure(monkeypatch, tmp_path):
    calls = []
    raw = dict(success=False, status='failed', failure_category='path_collision',
        failure_origin=dict(kind='solver_result', module='gene_agent.motion.curobo.core',
                            function='SynchronousPlanner._solve'),
        positions_rad=[[0.], [.1], [.2]], interpolation_dt_s=.025,
        collision_verification=dict(first_invalid_index=2, collision_diagnostic=dict(
            scene_collision=True, colliding_obstacles=['microwave_door'])))
    def plan(*args, **kwargs):
        calls.append((args, kwargs))
        return dict(raw)
    backend = SimpleNamespace(plan=plan, joint_names=['q'], scene_scope='table+bowl',
        scene_snapshot_sha256='snapshot', planner_mode=PlannerMode.DEVELOPMENT,
        random_seed=123)
    adapter = CuroboPlannerAdapter(backend, group='right', scene_revision=0)
    monkeypatch.setattr(planning, 'prepare_plan_only_context', lambda *args, **kwargs: dict(
        start=JointState(('q',), (0.,)), planner=adapter,
        scene=PlanningSceneRef(0, 'snapshot', 'table+bowl'), planner_cache_hit=True))
    progress = []
    scene = dict(provenance=dict(source_frame_number=4), snapshot=dict(snapshot_sha256='snapshot'))
    with preview_progress_scope(lambda **fields: progress.append(fields)):
        report = planning.plan_stage(scene, 'insert', np.eye(4), planner_pool=None, output=tmp_path)
    assert not report['success'] and len(calls) == 1
    saved = json.loads((tmp_path/'stage.json').read_text())
    details = saved['stage']['result']['failure']['details']
    assert details['positions_rad'] == raw['positions_rad']
    assert details['failure_origin'] == raw['failure_origin']
    assert progress[0]['failure'] is None and progress[-1]['failure']['result']['success'] is False
    rows = viewer_failures(tmp_path, [])
    text = '\n'.join(failure_log_lines(rows[0]))
    assert 'index=2（第3点' in text and 't=0.050000' in text
    assert 'microwave_door' in text and 'curobo.core' in text


def test_insert_sequence_uses_free_plan_and_does_not_run_geometry_rejection(monkeypatch, tmp_path):
    calls = []
    def plan(*args, **kwargs):
        calls.append("plan")
        return dict(success=True, positions_rad=[[0.], [.1]], interpolation_dt_s=.025)
    def forbidden(*args, **kwargs):
        raise AssertionError("普通 insert 不应触发直线规划或 MuJoCo 接触后检")
    backend = SimpleNamespace(plan=plan, plan_linear_tcp=forbidden, joint_names=['q'],
        scene_scope='table+bowl', scene_snapshot_sha256='snapshot',
        planner_mode=PlannerMode.DEVELOPMENT, random_seed=123)
    adapter = CuroboPlannerAdapter(backend, group='right', scene_revision=0)
    monkeypatch.setattr(planning, 'prepare_plan_only_context', lambda *a, **kw: dict(
        start=JointState(('q',), (0.,)), planner=adapter,
        scene=PlanningSceneRef(0, 'snapshot', 'table+bowl'), planner_cache_hit=True))
    scene = dict(provenance=dict(source_frame_number=4), snapshot=dict(snapshot_sha256='snapshot'))
    result = planning.plan_sequence(scene, [('insert', np.eye(4))], planner_pool=None,
        output=tmp_path, held=True, geometry_check=forbidden)
    assert result['success'] and calls == ['plan']
    stage = result['stages']['insert']
    assert stage.request.operation.value == 'plan'
    assert stage.details['failure_domain'] is None
