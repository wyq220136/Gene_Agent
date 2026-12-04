"""多物体 FoundationPose 必须来自同一冻结 RGB-D 帧。"""

import json
from pathlib import Path

import numpy as np
import pytest

from gene_agent.realworld.pose_tracking import (
    capture_frozen_scene_frame, track_observed_scene_from_capture,
)


def _capture(tmp_path):
    capture = tmp_path / "capture"
    capture.mkdir()
    (capture / "rgb.png").write_bytes(b"frozen-rgb")
    (capture / "depth.png").write_bytes(b"frozen-depth")
    (capture / "camera.json").write_text(json.dumps({
        "serial": "camera-1", "frame_number": 42,
        "timestamp_ms": 42000., "captured_at_unix_ms": 1000000.,
        "intrinsic_matrix": np.eye(3).tolist(),
    }), encoding="utf-8")
    return capture


def _pose(x):
    transform = np.eye(4)
    transform[0, 3] = x
    return transform.tolist()


def _settings(tmp_path, client):
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    extrinsic[:3, 3] = [.3, .1, .5]
    return dict(
        capture_dir=_capture(tmp_path), pose_client=client,
        sessions={"Bowl/Bowl_0": "bowl-session",
                  "Microwave/Microwave_0": "microwave-session"},
        side="right", camera_id="0", T_sdk_camera=extrinsic,
        expected_serial="camera-1", max_age_s=1., now_ms=1000500.,
        output_dir=tmp_path / "tracked",
    )


def test_multiobject_tracking_reads_one_frozen_frame_and_composes_frames(tmp_path):
    called = []

    class PoseClient:
        def track_frame(self, session_id, *, rgb_path, depth_path, camera_path):
            called.append((session_id, rgb_path, depth_path, camera_path))
            return {"ok": True, "session_id": session_id, "camera_id": "0",
                    "T_camera_object": _pose(.2 if session_id == "bowl-session" else .4)}

    settings = _settings(tmp_path, PoseClient())
    scene = track_observed_scene_from_capture(**settings)
    assert [row[0] for row in called] == ["bowl-session", "microwave-session"]
    assert called[0][1:] == called[1][1:]
    assert scene.pose_frame_verified is True
    assert scene.frame_number == 42 and scene.timestamp_ms == 1000000.
    np.testing.assert_allclose(scene.object_poses_sdk["Bowl/Bowl_0"][:3, 3],
                               [.3, .3, .5])
    np.testing.assert_allclose(scene.object_poses_sdk["Microwave/Microwave_0"][:3, 3],
                               [.3, .5, .5])
    for object_id in settings["sessions"]:
        source = scene.sources[object_id]
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
        assert payload["_capture"]["frame_number"] == 42
        assert payload["object_id"] == object_id
    camera = json.loads((settings["output_dir"] / "camera/camera_parameters_0.json")
                        .read_text(encoding="utf-8"))
    assert camera["sensor_timestamp_ms"] == 42000.
    assert camera["timestamp_ms"] == 1000000.


@pytest.mark.parametrize('age_at_input_s,age_at_result_s',[(2.,2.),(.5,6.)])
def test_tracking_records_frame_age_without_rejecting_before_or_after_inference(
        tmp_path,monkeypatch,age_at_input_s,age_at_result_s):
    from gene_agent.realworld import pose_tracking as module
    calls=[]
    class PoseClient:
        def track_frame(self,session_id,**kwargs):
            calls.append(session_id)
            return {'ok':True,'session_id':session_id,'camera_id':'0','T_camera_object':_pose(.2)}
    settings=_settings(tmp_path,PoseClient());settings.pop('now_ms')
    stamps=iter([1000.+age_at_input_s,1000.+age_at_result_s])
    monkeypatch.setattr(module.time,'time',lambda:next(stamps))
    observed=track_observed_scene_from_capture(**settings)
    assert len(calls)==2 and observed.timestamp_ms==1000000.
    record=json.loads((settings['output_dir']/'capture_provenance.json').read_text())
    assert record['processing_age_s']==age_at_result_s
    assert record['frame_age_policy']=='record_only'
    assert record['execution_frame_usable'] is None


def test_multiobject_tracking_rejects_files_modified_between_objects(tmp_path):
    class PoseClient:
        def track_frame(self, session_id, *, rgb_path, **_kwargs):
            if session_id == "microwave-session":
                rgb_path.write_bytes(b"another-camera-frame")
            return {"ok": True, "session_id": session_id, "camera_id": "0",
                    "T_camera_object": _pose(.2)}

    with pytest.raises(ValueError, match="采集文件已变化"):
        track_observed_scene_from_capture(**_settings(tmp_path, PoseClient()))


def test_multiobject_tracking_rejects_wrong_camera_response(tmp_path):
    class PoseClient:
        def track_frame(self, session_id, **_kwargs):
            return {"ok": True, "session_id": session_id, "camera_id": "1",
                    "T_camera_object": _pose(.2)}

    with pytest.raises(ValueError, match="相机"):
        track_observed_scene_from_capture(**_settings(tmp_path, PoseClient()))


def test_multiobject_tracking_records_slow_pose_request_age_without_rejection(tmp_path, monkeypatch):
    from gene_agent.realworld import pose_tracking as module

    class PoseClient:
        def track_frame(self, session_id, **_kwargs):
            return {"ok": True, "session_id": session_id, "camera_id": "0",
                    "T_camera_object": _pose(.2)}

    settings = _settings(tmp_path, PoseClient())
    settings.pop("now_ms")
    clock = iter((1000.5, 1002.0))
    monkeypatch.setattr(module.time, "time", lambda: next(clock))
    result=track_observed_scene_from_capture(**settings)
    assert result.timestamp_ms==1000000.
    provenance=json.loads((settings['output_dir']/'capture_provenance.json').read_text())
    assert provenance['processing_age_s']==2.
    assert provenance['frame_age_policy']=='record_only'


def test_tracking_preserves_missing_host_time(tmp_path):
    class PoseClient:
        def track_frame(self, session_id, **_kwargs):
            return dict(ok=True, camera_id="0", session_id=session_id, T_camera_object=_pose(.2))

    settings = _settings(tmp_path, PoseClient())
    camera_path = settings["capture_dir"] / "camera.json"
    payload = json.loads(camera_path.read_text(encoding="utf-8"))
    del payload["captured_at_unix_ms"]
    camera_path.write_text(json.dumps(payload), encoding="utf-8")
    scene = track_observed_scene_from_capture(**settings)
    assert scene.timestamp_ms is None
    record = json.loads((settings["output_dir"] / "capture_provenance.json").read_text())
    assert record["processing_age_s"] is None and record["sensor_timestamp_ms"] == 42000.


def test_capture_once_preserves_device_time_and_records_wall_time(tmp_path, monkeypatch):
    from gene_agent.realworld import pose_tracking as module
    from gene_agent.perception_modules.camera.live_rgbd_protocol import FramePacket

    packet = FramePacket(
        rgb=np.zeros((2, 2, 3), dtype=np.uint8),
        depth=np.ones((2, 2), dtype=np.float32),
        frame_number=42, timestamp_ms=42000., serial="camera-1",
        intrinsic_matrix=np.eye(3),
    )
    closed = []
    reads = []

    class Camera:
        def __init__(self, endpoint):
            assert endpoint == "test-camera"

        def info(self):
            return {"serial": "camera-1"}

        def get_frame(self):
            reads.append(True)
            return packet

        def close(self):
            closed.append(True)

    monkeypatch.setattr(module, "CameraClient", Camera)
    capture = capture_frozen_scene_frame(
        output_dir=tmp_path / "capture", endpoint="test-camera",
        expected_serial="camera-1", now_ms=1000000.,
    )
    saved = json.loads((capture / "camera.json").read_text(encoding="utf-8"))
    assert saved["timestamp_ms"] == 42000.
    assert saved["captured_at_unix_ms"] == 1000000.
    assert reads == [True]
    assert closed == [True]


def test_capture_preserves_repeated_packet_identity_and_original_time(tmp_path, monkeypatch):
    from gene_agent.realworld import pose_tracking as module
    from gene_agent.perception_modules.camera.live_rgbd_protocol import FramePacket

    packet = FramePacket(
        rgb=np.zeros((2, 2, 3), dtype=np.uint8),
        depth=np.ones((2, 2), dtype=np.float32), frame_number=41,
        timestamp_ms=41900., serial="camera-1", intrinsic_matrix=np.eye(3),
    )

    class Camera:
        def __init__(self, _endpoint):
            pass

        def info(self):
            return {"serial": "camera-1"}

        def get_frame(self):
            return packet

        def close(self):
            pass

    monkeypatch.setattr(module, "CameraClient", Camera)
    session = module.FrozenCaptureSession("test-camera", "camera-1")
    for index in range(2):
        folder = capture_frozen_scene_frame(
            output_dir=tmp_path / str(index), endpoint="test-camera",
            expected_serial="camera-1", now_ms=1000000. + index, capture_session=session,
        )
        record = json.loads((folder / "camera.json").read_text())
        assert record["frame_number"] == 41 and record["timestamp_ms"] == 41900.
        assert record["packet_repeated"] == bool(index)
        assert record["captured_at_unix_ms"] == 1000000.
        assert record["read_at_unix_ms"] == 1000000. + index
    session.close()


def test_tracked_scene_enters_existing_collision_export_without_simulation_step(tmp_path):
    from gene_agent.realworld.microwave.scene import build_observed_collision_scene
    from gene_agent.realworld import pose_tracking as module

    root = Path(module.__file__).resolve().parents[2]
    config = json.loads((root / "config/scenes/task_1.json").read_text(encoding="utf-8"))
    poses = {
        "Bowl/Bowl_0": config["objects"]["bowl"]["simulation_nominal_pose"],
        "Microwave/Microwave_0": config["objects"]["microwave"]["simulation_nominal_pose"],
    }

    class PoseClient:
        def track_frame(self, session_id, **_kwargs):
            object_id = next(name for name in poses if name.startswith(session_id))
            return {"ok": True, "session_id": session_id, "camera_id": "0",
                    "T_camera_object": poses[object_id]}

    settings = _settings(tmp_path, PoseClient())
    settings["sessions"] = {name: name.split("/")[0] for name in poses}
    settings["T_sdk_camera"] = np.eye(4)
    scene = track_observed_scene_from_capture(**settings)
    table = np.eye(4)
    table[:3, 3] = [*config["table"]["center_xy_m"],
                    config["table"]["top_z_m"] - config["table"]["thickness_m"] / 2]
    joints = {group: json.loads(
        (root / f"config/robots/realman_{group}_default_pose.json").read_text(
            encoding="utf-8"))["joints_rad"] for group in ("left", "right")}
    support = config["microwave_support"]
    collision = build_observed_collision_scene(
        scene, T_world_sdk=np.eye(4),
        T_perception_object_scene_asset={name: np.eye(4) for name in poses},
        table_pose_world=table, table_size_xy_m=config["table"]["size_xy_m"],
        accepted_support_size_xyz_m=(*support["size_xy_m"], support["height_m"]),
        accepted_support_center_xy_local_m=support["center_xy_local_m"],
        accepted_table_thickness_m=config["table"]["thickness_m"],
        joint_positions_by_group=joints,
        gripper_widths_m={"left": .08, "right": .04},
        door_angle_rad=.3, knob_angle_rad=.1,
        turntable_height_offset_m=0., microwave_floor_height_offset_m=0.,
        active_group="right", output_dir=tmp_path / "collision",
    )
    assert collision["provenance"]["source_frame_number"] == 42
    assert collision["provenance"]["physics_stepped"] is False
    assert collision["snapshot"]["active_group"] == "right"

def test_missing_session_recovers_only_that_object_from_same_capture(tmp_path):
    from gene_agent.perception_modules.pose_est.pose_client import PoseSessionMissing
    calls=[]
    class Client:
        def track_frame(self, sid, **kw):
            calls.append(("track",sid))
            if sid=="bowl-session":raise PoseSessionMissing("missing")
            return {"ok":True,"session_id":sid,"camera_id":"0","T_camera_object":_pose(.4)}
    settings=_settings(tmp_path,Client())
    def recover(object_id,session_id,**kw):
        calls.append(("recover",object_id))
        assert kw["capture_dir"] == settings["capture_dir"]
        return {"ok":True,"session_id":session_id,"camera_id":"0","T_camera_object":_pose(.2)}
    value=track_observed_scene_from_capture(**settings,recover_session=recover)
    assert value.frame_number == 42
    assert calls==[("track","bowl-session"),("recover","Bowl/Bowl_0"),("track","microwave-session")]
    record=json.loads((settings["output_dir"]/"capture_provenance.json").read_text())
    assert record["recovered_session_objects"]==["Bowl/Bowl_0"]


def test_network_or_other_runtime_error_never_recreates_session(tmp_path):
    class Client:
        def track_frame(self,*a,**k):raise RuntimeError("connection timeout")
    with pytest.raises(RuntimeError,match="timeout"):
        track_observed_scene_from_capture(**_settings(tmp_path,Client()),
            recover_session=lambda *a,**k:pytest.fail("network failure triggered recovery"))


def test_recovered_response_still_checks_session_identity(tmp_path):
    from gene_agent.perception_modules.pose_est.pose_client import PoseSessionMissing
    class Client:
        def track_frame(self,*a,**k):raise PoseSessionMissing("missing")
    with pytest.raises(ValueError,match="session"):
        track_observed_scene_from_capture(**_settings(tmp_path,Client()),recover_session=lambda *a,**k:
            {"ok":True,"session_id":"another-session","camera_id":"0","T_camera_object":_pose(.2)})


@pytest.mark.parametrize("status,message,missing",[
    (400,"'tracking session 不存在: Bowl/Bowl_0-42afd6f84627'",True),
    (400,"tracking RGB-D 尺寸与 register 不一致",False),
    (500,"tracking session 不存在: x",False),
])
def test_pose_client_distinguishes_missing_session_http_error(monkeypatch,status,message,missing):
    import io,urllib.error,urllib.request
    from gene_agent.perception_modules.pose_est.pose_client import PoseClient,PoseSessionMissing
    def fail(*a,**k):
        raise urllib.error.HTTPError("http://pose",status,"error",{},
            io.BytesIO(json.dumps({"ok":False,"error":message}).encode()))
    monkeypatch.setattr(urllib.request,"urlopen",fail)
    with pytest.raises(PoseSessionMissing if missing else RuntimeError) as error:
        PoseClient("http://pose").track_frame("x",rgb_path="r",depth_path="d",camera_path="c")
    if not missing:assert not isinstance(error.value,PoseSessionMissing)


def test_legacy_setup_missing_recovery_parameters_has_actionable_error(tmp_path):
    from gene_agent.realworld.microwave.session_recovery import make_session_recovery
    with pytest.raises(RuntimeError,match="重新运行 prepare_microwave_realworld"):
        make_session_recovery({})("Bowl/Bowl_0","old-session",capture_dir=tmp_path,
                                 pose_client=object(),camera_id="0")


def test_session_registration_uses_current_mask_and_existing_mesh(tmp_path,monkeypatch):
    from PIL import Image
    from gene_agent.realworld.microwave import session_recovery as module
    capture=tmp_path/"current";capture.mkdir()
    Image.fromarray(np.zeros((4,5,3),dtype=np.uint8)).save(capture/"rgb.png")
    Image.fromarray(np.full((4,5),1000,dtype=np.uint16)).save(capture/"depth.png")
    (capture/"camera.json").write_text("{}")
    mesh=tmp_path/"known.obj";mesh.write_text("v 0 0 0")
    setup={"sessions":{"Bowl/Bowl_0":"session"},"meshes":{"Bowl/Bowl_0":str(mesh)},
           "session_recovery":{"Bowl/Bowl_0":{"seg_server":"http://sam","prompt":"red bowl","category":"bowl"}}}
    calls=[]
    def segment(server,image,items):
        assert image==capture/"rgb.png" and items[0]["prompt"]=="red bowl"
        Image.fromarray(np.full((4,5),255,dtype=np.uint8)).save(items[0]["mask_path"])
        calls.append("segment")
        return 200,{"ok":True}
    monkeypatch.setattr(module,"segment_image",segment)
    monkeypatch.setattr(module,"unload_model",lambda _:calls.append("unload"))
    class Client:
        def register(self,**kw):
            calls.append("register")
            assert kw["rgb_path"]==capture/"rgb.png"
            assert kw["mesh_path"]==mesh
            assert kw["mask_path"].is_relative_to(capture)
            return {"ok":True,"session_id":kw["session_id"],"camera_id":"0","T_camera_object":_pose(.2)}
    result=module.make_session_recovery(setup)("Bowl/Bowl_0","session",capture_dir=capture,
                                              pose_client=Client(),camera_id="0")
    assert result["ok"] is True and calls==["segment","unload","register"]
    assert (capture/"session_recovery/Bowl/Bowl_0/registration.json").is_file()


def test_reused_camera_connection_reads_one_packet_and_checks_serial(tmp_path, monkeypatch):
    from gene_agent.realworld import pose_tracking as module
    from gene_agent.perception_modules.camera.live_rgbd_protocol import FramePacket
    opened, infos, closed = [], [], []
    class Camera:
        def __init__(self, endpoint):
            opened.append(endpoint); self.frame = 0; self.serial = "camera-1"
        def info(self): infos.append(True); return {"serial": self.serial}
        def get_frame(self):
            self.frame += 1
            return FramePacket(rgb=np.zeros((2,2,3), dtype=np.uint8), depth=np.ones((2,2), dtype=np.float32),
                               frame_number=self.frame, timestamp_ms=float(self.frame), serial=self.serial,
                               intrinsic_matrix=np.eye(3))
        def close(self): closed.append(True)
    monkeypatch.setattr(module, "CameraClient", Camera)
    session=module.FrozenCaptureSession("camera", "camera-1")
    for index in range(2):
        module.capture_frozen_scene_frame(output_dir=tmp_path/str(index), endpoint="camera",
            expected_serial="camera-1", capture_session=session)
    assert opened == ["camera"] and len(infos) == 1 and closed == []
    assert json.loads((tmp_path/"1/camera.json").read_text())["frame_number"] == 2
    session.client.serial = "different-camera"
    with pytest.raises(ValueError, match="序列号"):
        module.capture_frozen_scene_frame(output_dir=tmp_path/"bad", endpoint="camera",
            expected_serial="camera-1", capture_session=session)
    assert closed == [True] and session.client is None
    session.close()
