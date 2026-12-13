"""相机录像的真实 MP4、并行取帧与异常收尾；不连接 RealSense 或机器人。"""
from functools import partial
import json
import threading
import time
import uuid

import cv2
import numpy as np
import pytest
import zmq

from gene_agent.perception_modules.camera.camera_client import CameraClient
from gene_agent.perception_modules.camera.camera_server import CameraServer
from gene_agent.perception_modules.camera.live_rgbd_protocol import FramePacket
from gene_agent.perception_modules.camera.video_recording import CameraVideoRecorder
from gene_agent.realworld.camera_video import RealCameraVideo


def packet(index, color=(220, 30, 10)):
    return FramePacket(np.full((48, 64, 3), color, dtype=np.uint8),
        np.ones((48, 64), dtype=np.float32), index, index*10., "test-camera", np.eye(3))


def decode(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                return frames
            frames.append(image)
    finally:
        capture.release()


def test_mp4_is_decodable_and_gaps_keep_wall_time_with_explicit_repeated_frames(tmp_path):
    recorder = CameraVideoRecorder(tmp_path, recording_id="unit", serial="test-camera",
                                   shape=(48, 64), fps=10.)
    assert recorder.start()["status"] == "recording"
    for index, stamp in enumerate((100., 100.1, 100.4)):
        recorder.frames.put((packet(index).rgb, stamp, dict(camera_frame_number=index,
            camera_timestamp_ms=index*10., captured_at_unix_ms=100000.+(stamp-100)*1000.)))
    report = recorder.stop()
    assert report["status"] == "saved" and report["encoded_frames"] == 5
    assert report["repeated_frames"] == 2 and report["video_duration_s"] == .5
    assert len(decode(recorder.video)) == 5
    # 原图是 RGB，视频解码是 BGR；红色通道不能被交换为蓝色。
    image = decode(recorder.video)[0]
    assert image[..., 2].mean() > image[..., 0].mean()+100
    rows = [json.loads(line) for line in recorder.timestamps.read_text().splitlines()]
    assert [r["video_time_s"] for r in rows] == [0., .1, .2, .3, .4]
    assert [r["repeated"] for r in rows] == [False, False, True, True, False]
    with pytest.raises(FileExistsError):
        CameraVideoRecorder(tmp_path, recording_id="other", serial="test-camera", shape=(48, 64))


def test_full_queue_does_not_block_capture_and_encoder_error_is_reported(tmp_path, monkeypatch):
    recorder = CameraVideoRecorder(tmp_path, recording_id="queue", serial="test-camera", shape=(48, 64))
    for index in range(100):
        recorder.offer(packet(index))
    assert recorder.frames.qsize() == 8 and recorder.dropped_frames == 92
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: type("Broken", (), {
        "isOpened": lambda _: False, "release": lambda _: None})())
    with pytest.raises(RuntimeError, match="MP4"):
        recorder.start()
    assert recorder.stop()["status"] == "failed"
    assert json.loads(recorder.manifest.read_text())["status"] == "failed"


@pytest.fixture
def service(monkeypatch):
    class Stream:
        serial = "test-camera"
        closed = False
        count = 0
        failure = False
        def read(self):
            time.sleep(.01)
            if self.failure:
                raise RuntimeError("injected_camera_failure")
            self.count += 1
            return packet(self.count)
        def close(self):
            self.closed = True
    stream = Stream()
    context = zmq.Context()
    endpoint = "inproc://video-"+uuid.uuid4().hex
    server = CameraServer(stream, endpoint=endpoint, max_fps=10., context=context)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = CameraClient(endpoint, timeout_ms=2000, context=context)
    monkeypatch.setattr("gene_agent.realworld.camera_video.CameraClient",
                        partial(CameraClient, context=context))
    assert client.info()["rgb_video_recording"]
    try:
        yield server, client, stream
    finally:
        server.stop_event.set()
        thread.join(timeout=5.)
        client.close()
        context.term()
        assert not thread.is_alive() and stream.closed


@pytest.mark.parametrize("outcome", [None, RuntimeError, KeyboardInterrupt])
def test_camera_service_records_while_perception_reads_and_finalizes_all_exits(service, tmp_path, outcome):
    server, client, stream = service
    video = RealCameraVideo(server.endpoint, stream.serial, tmp_path, fps=20.)
    def run():
        with video:
            assert video.report["status"] == "recording"
            numbers = [client.get_frame().frame_number for _ in range(4)]
            assert numbers == sorted(set(numbers))
            if outcome:
                raise outcome("task_stopped")
    if outcome:
        with pytest.raises(outcome):
            run()
    else:
        run()
    video.close()  # 重复退出不会停止其他运行或破坏文件。
    assert video.report["status"] == "saved"
    assert video.report["source"] == "real_camera_rgb"
    assert video.report["encoded_frames"] > 2
    assert len(decode(tmp_path/"execution_rgb.mp4")) == video.report["encoded_frames"]
    assert client.get_frame().serial == stream.serial
    assert server.recorder is None


def test_recording_ownership_and_camera_failure_keep_saved_prefix(service, tmp_path):
    server, client, stream = service
    first = client.start_recording(tmp_path, recording_id="owner", expected_serial=stream.serial)
    assert client.start_recording(tmp_path, recording_id="owner", expected_serial=stream.serial)["recording_id"] == first["recording_id"]
    with pytest.raises(RuntimeError, match="另一运行"):
        client.start_recording(tmp_path/"other", recording_id="other", expected_serial=stream.serial)
    with pytest.raises(RuntimeError, match="编号不匹配"):
        client.stop_recording("other")
    for _ in range(3):
        client.get_frame()
    stream.failure = True
    deadline = time.monotonic()+2.
    while server.capture_error is None and time.monotonic() < deadline:
        time.sleep(.01)
    result = client.stop_recording("owner")
    assert result["status"] == "failed" and "injected_camera_failure" in result["error"]
    assert len(decode(tmp_path/"execution_rgb.mp4")) > 0
    assert client.stop_recording("owner") == result  # 网络重发是幂等操作。


def test_recording_client_failure_does_not_mask_original_task_exception(monkeypatch, tmp_path):
    class Unavailable:
        def __init__(self, *args, **kwargs): pass
        def start_recording(self, *args, **kwargs): raise RuntimeError("未知命令")
        def stop_recording(self, *args, **kwargs): raise RuntimeError("未知命令")
        def close(self): raise RuntimeError("close_error")
    monkeypatch.setattr("gene_agent.realworld.camera_video.CameraClient", Unavailable)
    with pytest.raises(ValueError, match="original_task_failure"):
        with RealCameraVideo("offline", "camera", tmp_path):
            raise ValueError("original_task_failure")
    report = json.loads((tmp_path/"recording_client.json").read_text())
    assert report["status"] == "start_failed" and report["stop_error"] and report["client_close_error"]


def test_interrupt_during_start_stops_same_recording_and_preserves_interrupt(monkeypatch, tmp_path):
    events = []
    class Interrupted:
        def __init__(self, *args, **kwargs): pass
        def start_recording(self, *args, **kwargs):
            events.append(("start", kwargs["recording_id"]))
            raise KeyboardInterrupt()
        def stop_recording(self, recording_id):
            events.append(("stop", recording_id))
            return {"status": "saved"}
        def close(self): events.append(("close",))
    monkeypatch.setattr("gene_agent.realworld.camera_video.CameraClient", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        with RealCameraVideo("offline", "camera", tmp_path):
            pytest.fail("启动中断后不能进入任务")
    assert [e[0] for e in events] == ["start", "stop", "close"]
    assert events[0][1] == events[1][1]


def test_camera_server_shutdown_finalizes_active_video(service, tmp_path):
    server, client, stream = service
    client.start_recording(tmp_path, recording_id="shutdown", expected_serial=stream.serial)
    for _ in range(3):
        client.get_frame()
    server.stop_event.set()
    deadline = time.monotonic()+3.
    while not stream.closed and time.monotonic() < deadline:
        time.sleep(.01)
    assert stream.closed and server.recorder is None
    assert json.loads((tmp_path/"recording.json").read_text())["status"] == "saved"
    assert len(decode(tmp_path/"execution_rgb.mp4")) > 0
