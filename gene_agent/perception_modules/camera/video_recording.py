"""复用相机采集帧的后台 RGB 录像；编码与磁盘写入不占用采集线程。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import queue
import threading
import time

import numpy as np


class CameraVideoRecorder:
    def __init__(self, output_dir, *, recording_id, serial, shape, fps=15.):
        self.output = Path(output_dir).expanduser().resolve()
        self.recording_id, self.serial = str(recording_id), str(serial)
        self.height, self.width = map(int, shape)
        self.fps = float(fps)
        if not math.isfinite(self.fps) or not 0 < self.fps <= 60:
            raise ValueError("录像 fps 必须在 (0, 60] 内")
        self.output.mkdir(parents=True, exist_ok=True)
        self.video = self.output / "execution_rgb.mp4"
        self.timestamps = self.output / "frames.jsonl"
        self.manifest = self.output / "recording.json"
        for path in (self.video, self.timestamps, self.manifest):
            if path.exists():
                raise FileExistsError(f"不能覆盖已有录像：{path}")
        self.frames = queue.Queue(maxsize=8)
        self.stopping = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.frame_count = self.dropped_frames = self.repeated_frames = 0
        self.started_at_unix_ms = time.time()*1000.
        self.first_frame_at_unix_ms = self.last_frame_at_unix_ms = None
        self.status = "starting"
        self.thread = threading.Thread(target=self._encode, name="camera-video", daemon=True)

    def start(self):
        self.thread.start()
        if not self.ready.wait(10.):
            self.stopping.set()
            raise TimeoutError("录像编码器启动超时")
        if self.error:
            raise RuntimeError(self.error)
        return self.report()

    def offer(self, packet):
        """只投递现成 RGB 引用；队列满时丢录像帧，不阻塞 RGB-D 采集。"""
        if self.stopping.is_set() or self.error:
            return
        item = (packet.rgb, time.monotonic(), {
            "camera_frame_number": int(packet.frame_number),
            "camera_timestamp_ms": float(packet.timestamp_ms),
            "captured_at_unix_ms": time.time()*1000.})
        try:
            self.frames.put_nowait(item)
        except queue.Full:
            self.dropped_frames += 1

    def report(self):
        return dict(recording_id=self.recording_id, status=self.status,
            source="real_camera_rgb", camera_serial=self.serial,
            video_path=str(self.video), timestamps_path=str(self.timestamps),
            fps=self.fps, codec="mp4v", width=self.width, height=self.height,
            started_at_unix_ms=self.started_at_unix_ms,
            first_frame_at_unix_ms=self.first_frame_at_unix_ms,
            last_frame_at_unix_ms=self.last_frame_at_unix_ms,
            encoded_frames=self.frame_count, dropped_queue_frames=self.dropped_frames,
            repeated_frames=self.repeated_frames, video_duration_s=self.frame_count/self.fps,
            error=self.error)

    def _save(self):
        self.manifest.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2)+"\n",
                                 encoding="utf-8")

    def _encode(self):
        writer = None
        try:
            import cv2
            writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     self.fps, (self.width, self.height))
            if not writer.isOpened():
                raise RuntimeError("OpenCV 无法创建 MP4 编码器，请检查相机环境及输出目录")
            self.status = "recording"
            self._save()
            self.ready.set()
            origin = previous = None
            with self.timestamps.open("x", encoding="utf-8") as timestamps:
                def write(rgb, metadata, *, repeated=False):
                    writer.write(rgb)
                    timestamps.write(json.dumps(dict(metadata, video_frame_index=self.frame_count,
                        video_time_s=self.frame_count/self.fps, repeated=repeated))+"\n")
                    self.frame_count += 1
                    self.repeated_frames += int(repeated)
                    if self.frame_count % max(1, round(self.fps)) == 0:
                        timestamps.flush()

                while not self.stopping.is_set() or not self.frames.empty():
                    try:
                        rgb, stamp, metadata = self.frames.get(timeout=.1)
                    except queue.Empty:
                        continue
                    if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
                        raise ValueError("录制过程中 RGB 尺寸或格式改变")
                    if origin is None:
                        origin = stamp
                        self.first_frame_at_unix_ms = metadata["captured_at_unix_ms"]
                    index = int((stamp-origin)*self.fps+1e-6)
                    if index < self.frame_count:
                        continue  # 相机流高于录像帧率时按时间采样。
                    # 编码丢帧/采集暂停时保持原墙钟时间；重复画面在索引中明确记录。
                    while previous is not None and self.frame_count < index:
                        write(*previous, repeated=True)
                    bgr = np.ascontiguousarray(rgb[..., ::-1])
                    write(bgr, metadata)
                    previous = (bgr, metadata)
                    self.last_frame_at_unix_ms = metadata["captured_at_unix_ms"]
                if not self.frame_count:
                    raise RuntimeError("录像期间没有收到相机帧")
            self.status = "saved"
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.status = "failed"
            print(f"[camera-video] 录像失败：{self.error}", flush=True)
        finally:
            try:
                if writer is not None:
                    writer.release()
                self._save()
            except Exception as error:
                self.error = f"{type(error).__name__}: {error}"
                self.status = "failed"
            self.ready.set()

    def stop(self, *, capture_error=None):
        self.stopping.set()
        self.thread.join(timeout=15.)
        if self.thread.is_alive():
            raise TimeoutError("录像编码器尚未完成收尾")
        if capture_error is not None:
            self.error = f"相机采集中断：{type(capture_error).__name__}: {capture_error}"
            self.status = "failed"
            self._save()
        return self.report()
