import json

import pytest

from gene_agent.realworld.perception import elapsed_seconds, recorded_timestamp, timestamps_conflict
from gene_agent.realworld.microwave.attachment import same_observation_as_hold_report


@pytest.mark.parametrize(("raw", "stored"), [
    (float("nan"), "nan"), (float("inf"), "inf"),
    (float("-inf"), "-inf"), (-3., -3.), (None, None),
])
def test_anomalous_time_survives_strict_json_without_fabricating_age(raw, stored):
    assert json.loads(json.dumps(recorded_timestamp(raw), allow_nan=False)) == stored
    assert elapsed_seconds(raw, 100.) is None
    assert not timestamps_conflict(raw, 100.)


def test_valid_timestamps_still_identify_different_inputs():
    assert timestamps_conflict(50., 90.)


def test_missing_time_cannot_identify_historical_grasp_evidence():
    scene = {"snapshot": {"snapshot_sha256": "same"},
             "provenance": {"source_frame_number": 8, "source_timestamp_ms": None}}
    assert not same_observation_as_hold_report(
        scene, snapshot_sha256="same", frame_number=8, timestamp_ms=None)


@pytest.mark.parametrize("sensor, host, expected_sensor, expected_host", [
    (float("inf"), float("nan"), "inf", "nan"),
    (-1., -2., -1., -2.),
])
def test_tracking_and_reload_keep_abnormal_clocks_and_frozen_frame(
        tmp_path, sensor, host, expected_sensor, expected_host):
    from test_pose_tracking import _settings, _pose
    from gene_agent.realworld.pose_tracking import track_observed_scene_from_capture
    from gene_agent.realworld.perception import load_observed_scene

    class Model:
        def track_frame(self, session_id, **kwargs):
            return dict(ok=True, session_id=session_id, camera_id="0", frame_number=42,
                        timestamp_ms=sensor, T_camera_object=_pose(.2))

    options = _settings(tmp_path, Model())
    camera = options["capture_dir"] / "camera.json"
    payload = json.loads(camera.read_text())
    payload.update(timestamp_ms=sensor, captured_at_unix_ms=host)
    camera.write_text(json.dumps(payload))
    scene = track_observed_scene_from_capture(**options)
    assert scene.frame_number == 42 and scene.timestamp_ms == expected_host
    trace = json.loads((options["output_dir"] / "capture_provenance.json").read_text())
    assert trace["sensor_timestamp_ms"] == expected_sensor
    assert trace["processing_age_s"] is None
    loaded = load_observed_scene(options["output_dir"], side="right",
                                 object_ids=list(options["sessions"]), require_matched_frame=True)
    assert loaded.pose_frame_verified and loaded.timestamp_ms == expected_host

def test_initial_sdk_only_observation_captures_once_then_reuses_until_visual_event(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    from gene_agent.realworld.microwave import scene as module
    from gene_agent.realworld.perception import ObservedScene

    frames = []
    sdk_samples = []
    sessions = {"Bowl/Bowl_0": "bowl"}
    policy = Mock()
    policy.selected_sessions.side_effect = [{}, {}, sessions]
    policy.pending_reasons = {}
    policy.consume.side_effect = lambda observed, **kw: (observed, {"door": {}}, None)

    def capture(output_dir, **kwargs):
        frame = len(frames) + 8
        frames.append(frame)
        output_dir.mkdir(parents=True)
        (output_dir / "camera.json").write_text(json.dumps({
            "frame_number": frame, "captured_at_unix_ms": frame * 100.,
        }))
        return output_dir

    def track(capture_dir, **kwargs):
        path = capture_dir / "camera.json"
        record = json.loads(path.read_text())
        return ObservedScene("right", "0", record["frame_number"], record["captured_at_unix_ms"],
                             np.eye(4), {"Bowl/Bowl_0": np.eye(4)}, {"camera": str(path)}, True)

    @contextmanager
    def sample_widths(overrides):
        sdk_samples.append(len(sdk_samples) + 1)
        rows = {"right": {"tcp_pose_sdk": np.eye(4), "sample": sdk_samples[-1]}}
        yield SimpleNamespace(result=lambda: rows)

    track_call = Mock(side_effect=track)
    monkeypatch.setattr(module, "capture_frozen_scene_frame", capture)
    monkeypatch.setattr(module, "track_observed_scene_from_capture", track_call)
    monkeypatch.setattr(module, "build_live_microwave_collision_scene", lambda **kw: kw)
    observe = module.make_live_microwave_observer(
        output_dir=tmp_path, camera_endpoint="unused", expected_serial="unused", pose_client=None,
        sessions=sessions, side="right", camera_id="0", T_sdk_camera=np.eye(4), robots={},
        grippers={}, angle_reader=None, scene_parameters={"active_group": "right"},
        max_age_s=5., microwave_pose_mesh_path="handle.obj", operation_perception=policy,
        state_sampler=SimpleNamespace(sample=sample_widths))
    results = [observe() for _ in range(3)]
    assert frames == [8, 9]
    assert [r["robot_samples"]["right"]["sample"] for r in results] == [1, 2, 3]
    assert [r["observed"].frame_number for r in results] == [8, 8, 9]
    assert [r["observed"].timestamp_ms for r in results] == [800., 800., 900.]
    assert results[0]["observed"].sources == results[1]["observed"].sources
    track_call.assert_called_once()


def test_manual_hold_uses_the_single_observation_export_if_clock_is_missing():
    import numpy as np
    from gene_agent.realworld.microwave.attachment import (
        make_manual_held_bowl_report, validate_manual_held_bowl_report)
    from gene_agent.tasks.checks import CheckResult

    scene = {"scene_xml_path": "/run/observations/0000/scene.xml",
             "snapshot": {"active_group": "right", "snapshot_sha256": "geometry"},
             "provenance": {"physics_stepped": False, "pose_frame_verified": True,
                 "collision_snapshot_sha256": "geometry", "source_timestamp_ms": None,
                 "source_frame_number": 8,
                 "aligned_object_poses_world": {"Bowl/Bowl_0": np.eye(4).tolist()}}}
    report = make_manual_held_bowl_report(scene, CheckResult("pass", "manual_terminal", {}))
    assert validate_manual_held_bowl_report(scene, report)["status"] == "pass"
    later_sdk_sample = {**scene, "scene_xml_path": "/run/observations/0001/scene.xml"}
    with pytest.raises(ValueError, match="重新确认"):
        validate_manual_held_bowl_report(later_sdk_sample, report)
