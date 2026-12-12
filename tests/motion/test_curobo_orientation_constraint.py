"""姿态约束子类与当前 solver 接口的接线回归；不初始化 CUDA。"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gene_agent.motion.curobo.core import SynchronousPlanner
from gene_agent.motion.curobo.orientation_constraint import (
    FRAME, OrientationConstrainedPlanner, normalize_orientation_constraint)
from tests.motion.test_cuda_mode_cache import engine


class Criteria:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.is_disabled = False

    @classmethod
    def disabled(cls):
        value = cls()
        value.is_disabled = True
        return value


@pytest.fixture
def planner(monkeypatch):
    base, created = engine(monkeypatch)
    solver_class = sys.modules['curobo.motion_planner'].MotionPlanner

    def update(self, criteria):
        if not hasattr(self, 'criteria'):
            self.criteria = {}
        self.criteria.update(criteria)

    monkeypatch.setattr(solver_class, 'update_tool_pose_criteria', update, raising=False)
    monkeypatch.setitem(sys.modules, 'curobo._src.cost.tool_pose_criteria',
                        SimpleNamespace(ToolPoseCriteria=Criteria))
    result = object.__new__(OrientationConstrainedPlanner)
    result.__dict__.update(base.__dict__)
    result.tool_frame, result.tcp_frame = 'tool', 'tcp'
    result._orientation_active, result._orientation_target = False, None
    result.path_orientation_constraint = normalize_orientation_constraint({
        'T_tcp_frame': np.eye(4).tolist(), 'up_world': [0., 0., 1.],
        'non_terminal_weight': 2.})
    return result, created


@pytest.mark.parametrize('outcome', ['success', 'failure', 'exception'])
def test_orientation_configures_selected_pose_solver_and_restores_criteria(
        planner, monkeypatch, outcome):
    instance, created = planner
    pose = instance._select_motion_planner('pose')
    assert pose.criteria[FRAME].is_disabled
    cspace = instance._select_motion_planner('cspace')
    assert cspace.criteria[FRAME].is_disabled
    target = np.eye(4)
    target[0, 3] = .25
    calls = []

    def solve(self, operation, names, positions, requested_target, frame, **kwargs):
        # 基类实际 _solve 在求解前调用同一 hook，可能由 cspace 切回缓存 pose。
        solver = self._select_motion_planner('pose')
        assert solver is pose
        assert operation == 'plan' and frame == 'world_tcp'
        np.testing.assert_array_equal(requested_target, target)
        assert kwargs['max_attempts'] == 1
        assert self._orientation_active
        criteria = solver.criteria[FRAME]
        assert criteria.terminal_pose_axes_weight_factor == [0.] * 6
        assert criteria.non_terminal_pose_axes_weight_factor == [0., 0., 0., 2., 2., 0.]
        assert cspace.criteria[FRAME].is_disabled
        calls.append(solver)
        if outcome == 'exception':
            raise RuntimeError('solver error')
        return {'success': outcome == 'success'}

    monkeypatch.setattr(SynchronousPlanner, '_solve', solve)
    if outcome == 'exception':
        with pytest.raises(RuntimeError, match='solver error'):
            instance.plan_with_orientation(('j',), (0.,), target)
    else:
        report = instance.plan_with_orientation(('j',), (0.,), target)
        assert report['success'] is (outcome == 'success')
        assert report['path_orientation_constraint']['yaw_free']
    assert calls == [pose]
    assert len(created) == 2
    assert not instance._orientation_active and instance._orientation_target is None
    assert pose.criteria[FRAME].is_disabled
    assert instance._select_motion_planner('pose') is pose
    assert pose.criteria[FRAME].is_disabled


def test_orientation_failure_before_solver_selection_preserves_original_error(planner, monkeypatch):
    instance, created = planner

    def solve(*args, **kwargs):
        raise ValueError('invalid target')

    monkeypatch.setattr(SynchronousPlanner, '_solve', solve)
    with pytest.raises(ValueError, match='invalid target'):
        instance.plan_with_orientation(('j',), (0.,), np.eye(4))
    assert not created and instance._planner is None
    assert not instance._orientation_active and instance._orientation_target is None


def test_linear_criteria_forwards_hold_orientation_and_disables_auxiliary_frame(planner):
    instance, _ = planner
    solver = instance._select_motion_planner('pose')
    with instance._linear_criteria(5., hold_orientation=True):
        assert solver.criteria[FRAME].is_disabled
        assert solver.criteria['tool'].non_terminal_pose_axes_weight_factor == [
            0., 0., 0., 5., 5., 5.]
        assert solver.criteria['tcp'].non_terminal_pose_axes_weight_factor == [
            5., 5., 0., 0., 0., 0.]
    assert solver.criteria[FRAME].is_disabled
    assert not hasattr(solver.criteria['tool'], 'non_terminal_pose_axes_weight_factor')


@pytest.mark.parametrize('active', [False, True])
def test_world_diagnostic_forwards_flag_and_uses_physical_goal(planner, monkeypatch, active):
    instance, _ = planner
    instance._orientation_active = active
    instance._orientation_target = np.eye(4)
    virtual, physical, start = object(), object(), object()
    monkeypatch.setattr(instance, '_physical_goal', lambda *args: physical)

    def diagnose(self, requested_start, goal, *, diagnostic_only=False):
        assert requested_start is start
        assert goal is (physical if active else virtual)
        assert diagnostic_only is True
        return {'diagnostic_only': diagnostic_only}

    monkeypatch.setattr(SynchronousPlanner, '_diagnose_world_obstruction', diagnose)
    assert instance._diagnose_world_obstruction(start, virtual, diagnostic_only=True) == {
        'diagnostic_only': True}
