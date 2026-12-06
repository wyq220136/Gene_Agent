"""离线验证模式隔离、生命周期和原首错传播，不提供真机成功证据。"""
from types import SimpleNamespace
import sys
import pytest
from gene_agent.motion.model import PlannerMode
from gene_agent.motion.curobo.core import SynchronousPlanner
from gene_agent.motion.curobo.gpu_failure import CuroboGpuStateError


def engine(monkeypatch):
    created=[]
    class Solver:
        def __init__(self,config):
            self.config=config;self.resets=0;self.destroyed=0
            self.kinematics=object();created.append(self)
        def reset_seed(self):self.resets+=1
        def destroy(self):self.destroyed+=1
    def config(**kw):
        assert kw['use_cuda_graph'] is True
        return SimpleNamespace(trajopt_solver_config=SimpleNamespace(),options=kw)
    monkeypatch.setitem(sys.modules,'curobo.motion_planner',SimpleNamespace(
        MotionPlanner=Solver,MotionPlannerCfg=SimpleNamespace(create=config)))
    result=SynchronousPlanner.__new__(SynchronousPlanner)
    result._planner=None;result._motion_planners={};result._gpu_failure=None
    result._ik=None;result._ik_batches={};result._collision_checker=None;result._validator=None
    result._start_validation_cache={};result.robot_config={};result.scene_model={};result.collision_cache={}
    result.optimizer_collision_activation_distance=.01;result.diagnostic_output_dir=None
    result.planner_mode=PlannerMode.CUDA_GRAPH_BENCHMARK
    result.runtime_options={'use_cuda_graph':True};result.gripper_metadata={}
    return result,created


def test_pose_joint_pose_uses_two_stable_solvers_without_graph_reset(monkeypatch):
    planner,created=engine(monkeypatch)
    pose=planner._select_motion_planner('pose')
    joint=planner._select_motion_planner('cspace')
    assert pose is not joint and len(created)==2
    assert planner._select_motion_planner('pose') is pose
    assert planner._select_motion_planner('cspace') is joint
    assert planner.gripper_metadata['motion_solver_cache_hit'] is True
    assert set(map(id,planner._motion_solver_instances()))=={id(pose),id(joint)}
    planner.reset_seed();assert [x.resets for x in created]==[1,1]
    planner.close();assert [x.destroyed for x in created]==[1,1]
    assert planner._motion_planners=={} and planner._planner is None
    planner.close();assert [x.destroyed for x in created]==[1,1]


@pytest.mark.parametrize('message,requires_process',[
    ('CUDA graph reset is not available.',False),
    ('CUDAGraph reset failed after buffer replacement',False),
    ('CUDA error: an illegal memory access was encountered',True)])
def test_graph_failure_preserves_first_error_and_blocks_later_gpu_access(monkeypatch,message,requires_process):
    planner,created=engine(monkeypatch);planner._select_motion_planner('pose')
    with pytest.raises(CuroboGpuStateError,match='GPU状态失效') as first:
        planner._raise_gpu_failure(ValueError(message))
    assert first.value.requires_new_process is requires_process
    with pytest.raises(CuroboGpuStateError) as second:planner._select_motion_planner('cspace')
    assert first.value is second.value and len(created)==1
    with pytest.raises(CuroboGpuStateError):planner.reset_seed()


def test_ordinary_candidate_value_error_does_not_poison_graph_cache(monkeypatch):
    planner,created=engine(monkeypatch)
    assert planner._raise_gpu_failure(ValueError('invalid target frame')) is None
    planner._select_motion_planner('pose');assert len(created)==1


@pytest.mark.parametrize('returned',[True,False])
def test_scope_does_not_continue_after_graph_reset_error(monkeypatch,returned):
    from gene_agent.motion.curobo.optimization import optimization_scope,create_planner
    calls=[]
    class Engine:
        def __init__(self,settings):pass
        def reset_seed(self):pass
        def close(self):calls.append('close')
        def plan(self):
            calls.append('plan')
            if returned:return {'success':False,'message':'CUDA graph reset is not available.'}
            raise ValueError('CUDA graph reset is not available.')
    with optimization_scope('single_reuse') as owner:
        monkeypatch.setattr(owner,'_engine_factory',Engine)
        handle=create_planner()
        with pytest.raises(CuroboGpuStateError,match='CUDA graph reset'):handle.plan()
        assert owner.poisoned and 'CUDA graph reset' in owner.first_gpu_error
        with pytest.raises(RuntimeError,match='禁止'):handle.plan()
        assert calls==['plan']
    assert calls==['plan','close']


def test_inactive_mode_receives_scene_update_and_is_listed_in_reusable_models(monkeypatch):
    from gene_agent.motion.configuration import CollisionMode
    from gene_agent.motion.curobo.reusable import ReusablePlanner
    from gene_agent.motion.curobo import batch_world
    planner,created=engine(monkeypatch)
    pose=planner._select_motion_planner('pose');joint=planner._select_motion_planner('cspace')
    a,b=object(),object();pose.scene_collision_checker=a;joint.scene_collision_checker=b
    root=object();planner.kinematics=root
    assert set(map(id,ReusablePlanner.models(planner)))=={id(root),id(pose.kinematics),id(joint.kinematics)}
    planner.scene_model={'cuboid':{'a':{'dims':[1,1,1],'pose':[0,0,0,1,0,0,0]}},'mesh':{}}
    planner.collision_cache={'cuboid':1,'mesh':1};planner.mounting_contact_policy={}
    planner._scene_mesh_hashes={};planner.collision_mode=CollisionMode.FULL
    seen=[];monkeypatch.setattr(batch_world,'apply_batch',lambda worlds,updates:seen.extend(worlds))
    planner.update_scene(scene_model={'cuboid':{'a':{'dims':[1,1,1],'pose':[.1,0,0,1,0,0,0]}},'mesh':{}},
        scene_scope='test',scene_snapshot_sha256='next')
    assert {id(w) for w,names in seen}=={id(a),id(b)}


def test_real_solve_promotes_graph_error_instead_of_returning_candidate_failure(monkeypatch):
    import numpy as np
    planner,created=engine(monkeypatch)
    def failed_state(*args):raise ValueError('CUDA graph reset is not available.')
    planner._state=failed_state
    with pytest.raises(CuroboGpuStateError,match='CUDA graph reset'):
        planner._solve('plan',('q',),(0.,),np.eye(4),'world_tcp')


def test_pool_does_not_rebuild_after_fatal_cuda_world_update():
    from gene_agent.motion.curobo.session import CuroboPlannerPool
    from tests.motion.test_curobo_gripper_reuse import UpdatingPlanner,_dynamic_settings,_snapshot
    created=[]
    class Broken(UpdatingPlanner):
        def __init__(self,**kw):super().__init__(**kw);created.append(self)
        def update_gripper_geometry(self,**kw):raise RuntimeError('CUDA error: an illegal memory access was encountered')
    pool=CuroboPlannerPool(planner_factory=Broken)
    pool.acquire(_dynamic_settings(),_snapshot())
    with pytest.raises(CuroboGpuStateError):pool.acquire(_dynamic_settings(.001),_snapshot())
    with pytest.raises(CuroboGpuStateError):pool.acquire(_dynamic_settings(.002),_snapshot())
    assert len(created)==1
    pool.clear()
