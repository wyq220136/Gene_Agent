"""离线替身验证反馈、发令停止与终态声明；不连接任何设备。"""
import json
import math
import time
from threading import Event, get_ident
from types import SimpleNamespace
import pytest
from gene_agent.realworld.microwave.push_feedback import PushAngleFeedback, run_push_with_feedback
from gene_agent.realworld.motion_feedback import MotionFeedbackStop


def sample(angle, frame=1, stamp=100., **extra):
    return dict(angle_rad=math.radians(angle), frame_number=frame,
                observed_at_unix_ms=stamp*1000, predicted=False, **extra)


def controller(tmp_path, read=None, **kw):
    return PushAngleFeedback(read or (lambda: sample(40)), target_rad=math.radians(80),
        stop_margin_rad=math.radians(3), tolerance_rad=math.radians(5),
        output_dir=tmp_path, clock=lambda:100., **kw)


def test_angle_threshold_stops_before_target_without_endpoint_claim(tmp_path):
    feedback=controller(tmp_path, lambda:sample(77))
    feedback._sample()
    with pytest.raises(MotionFeedbackStop) as caught:feedback.guard()
    assert caught.value.evidence['target_rad']==pytest.approx(math.radians(80))
    assert not caught.value.robot_stopped
    assert feedback.summary()['stop_evidence']['decision']=='visual_angle_stop'


def test_below_threshold_keeps_streaming_and_over_target_also_stops(tmp_path):
    feedback=controller(tmp_path);feedback._sample();feedback.guard()
    feedback.read_angle=lambda:sample(85,2,100.01)
    feedback.clock=lambda:100.01;feedback._sample()
    with pytest.raises(MotionFeedbackStop):feedback.guard()


def test_age_and_braking_project_recent_angular_velocity(tmp_path):
    now=[100.]
    feedback=controller(tmp_path,braking_time_s=.15)
    feedback.clock=lambda:now[0]
    feedback.read_angle=lambda:sample(70);feedback._sample()
    now[0]=100.5;feedback.read_angle=lambda:sample(75,2,100.5);feedback._sample()
    now[0]=100.6
    with pytest.raises(MotionFeedbackStop) as caught:feedback.guard()
    assert math.degrees(caught.value.evidence['projected_angle_rad'])==pytest.approx(77.5)


@pytest.mark.parametrize('reading',[sample(78,predicted_value=True),sample(float('nan')),
    {**sample(78),'predicted':True},sample(78,stamp=98.),sample(78,stamp=101.)])
def test_bad_or_predicted_reading_never_starts_motion(tmp_path,reading):
    if 'predicted_value' in reading:reading.pop('predicted',None)
    with pytest.raises((ValueError,RuntimeError)):
        with controller(tmp_path,lambda:reading):pytest.fail('invalid reading was accepted')


def test_repeated_camera_frame_does_not_refresh_freshness(tmp_path):
    feedback=controller(tmp_path);feedback._sample()
    feedback.clock=lambda:100.6;feedback.read_angle=lambda:sample(40,1,100.6);feedback._sample()
    feedback.clock=lambda:101.1
    with pytest.raises(RuntimeError,match='过期'):feedback.guard()
    assert feedback.count==1


def test_background_failure_stops_guard_and_joins_before_final_observation(tmp_path):
    done=Event();main_thread=get_ident();calls=[]
    def read():
        calls.append(get_ident())
        if len(calls)>1:done.set();raise RuntimeError('tracking lost')
        return sample(40)
    feedback=controller(tmp_path,read,poll_interval_s=.001)
    with feedback:
        assert done.wait(1)
        # worker records error after the reader raised; join makes this deterministic.
        feedback.thread.join(1)
        with pytest.raises(RuntimeError,match='tracking lost'):feedback.guard()
    assert calls[0]==main_thread and calls[1]!=main_thread
    assert not feedback.thread.is_alive()
    assert json.loads((tmp_path/'feedback_summary.json').read_text())['error']


def test_missing_live_hook_refuses_enabled_execution_but_preview_is_read_only(tmp_path):
    calls=[]
    runtime=SimpleNamespace(run_motion_stage=lambda s,execute:calls.append(execute) or {'success':True})
    with pytest.raises(RuntimeError,match='接口'):
        run_push_with_feedback(runtime,object(),observer=lambda:None,target_rad=1.,tolerance_rad=.1,
            settings={'enabled':True},output_dir=tmp_path,execute=True)
    assert calls==[]
    run_push_with_feedback(runtime,object(),observer=lambda:None,target_rad=1.,tolerance_rad=.1,
        settings={'enabled':True},output_dir=tmp_path,execute=False)
    assert calls==[False]


def test_wrapper_restores_original_guard_on_failure(tmp_path):
    calls=[]
    original=lambda:calls.append('original_guard')
    def motion(stage,execute):
        runtime.execution_guard();raise RuntimeError('sdk fails')
    runtime=SimpleNamespace(execution_guard=original,run_motion_stage=motion)
    observer=SimpleNamespace(make_push_angle_reader=lambda _:lambda:sample(40,stamp=time.time()))
    with pytest.raises(RuntimeError,match='sdk fails'):
        run_push_with_feedback(runtime,object(),observer=observer,target_rad=math.radians(80),
            tolerance_rad=math.radians(5),settings={'enabled':True},output_dir=tmp_path,execute=True)
    assert calls==['original_guard'] and runtime.execution_guard is original
    assert (tmp_path/'feedback_summary.json').exists()


@pytest.mark.parametrize("tracking_fails", [False, True])
def test_live_reader_survives_actual_diagnostics_and_task_wrappers_during_stream(
        tmp_path, monkeypatch, tracking_fails):
    """真实包装器/Runtime/RealMan适配器，只有相机读数与SDK使用替身。"""
    from gene_agent.feedback.realworld_diagnostics import RealworldRunDiagnostics
    from gene_agent.realworld.scene_drift import bind_live_scene_guard, SceneDriftLimits
    from gene_agent.realworld.runtime import RealWorldRuntime
    from tests.realworld.test_robot import FakeSdk, _adapter
    from tests.realworld.test_runtime import _stage

    sdk = FakeSdk()
    adapter = _adapter(sdk)
    clear_calls, observations, events = [], [], []
    sdk.rm_set_arm_delete_trajectory = lambda: clear_calls.append("clear") or 0
    monkeypatch.setattr(adapter, "prepare_trajectory_for_execution", lambda trajectory, **kw: trajectory)
    reads = [0]
    def reader():
        reads[0] += 1
        if sdk.commands and tracking_fails:
            raise RuntimeError("tracking lost")
        return dict(angle_rad=math.radians(78 if sdk.commands else 26),
            frame_number=reads[0], observed_at_unix_ms=time.time()*1000, predicted=False)
    def observe():
        observations.append("observe")
        return {"snapshot": {"snapshot_sha256": "current"}}
    observe.make_push_angle_reader = lambda _: reader
    observe.before_interaction = lambda *args: events.append("before")
    observe.after_interaction = lambda *args: events.append("after")
    diagnostics = SimpleNamespace(capture_initial=lambda scene:None,
        progress=lambda *args, **kwargs:None, record_error=lambda *args:None)
    recorded = RealworldRunDiagnostics.wrap_observer(diagnostics, observe)
    recorded.approve_macro = approval = lambda *args:True
    wrapped, make_runtime = bind_live_scene_guard(recorded,
        lambda h:RealWorldRuntime(adapter, scene_snapshot_sha256=h, max_start_error_rad=.02,
            tcp_height_fn=lambda q:.3, min_tcp_z_m=.1),
        limits=SceneDriftLimits(.01,.05,.02,.005,.03))
    wrapped()
    runtime = make_runtime("current")
    # 第一点发送后给后台读取下一帧；若接口被丢失，会在发令之前复现原报错。
    original_send = sdk.rm_movej_canfd
    def send(*args):
        result = original_send(*args)
        time.sleep(.03)
        return result
    sdk.rm_movej_canfd = send
    execution, feedback = run_push_with_feedback(runtime, _stage(), observer=wrapped,
        target_rad=math.radians(80), tolerance_rad=math.radians(5),
        settings={"enabled":True,"poll_interval_s":.001}, output_dir=tmp_path, execute=True)
    assert wrapped.approve_macro is approval
    assert observations == ["observe"]  # 发令期间不调用全量关键帧观察器。
    assert len(sdk.commands)==1 and sdk.stops==1 and clear_calls==["clear"]
    if tracking_fails:
        assert not execution["success"] and "tracking lost" in execution["failure"]["message"]
        assert events==["before"] and feedback["error"]
    else:
        assert execution["success"] and execution["status"]=="feedback_stopped"
        assert execution["planned_endpoint_reached"] is False
        assert events==["before","after"] and feedback["stop_evidence"]
