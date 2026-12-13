"""真机运行的相机录像生命周期；记录失败不覆盖原始任务结果。"""
import json
from pathlib import Path
import uuid

from gene_agent.perception_modules.camera.camera_client import CameraClient


class RealCameraVideo:
    def __init__(self, endpoint, serial, output_dir, *, fps=15.):
        self.endpoint, self.serial = endpoint, serial
        self.output = Path(output_dir).expanduser().resolve()
        self.fps = fps
        self.recording_id = uuid.uuid4().hex
        self.client = None
        self.closed = False
        self.report = {"source": "real_camera_rgb", "recording_id": self.recording_id}

    def _save(self):
        try:
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output/"recording_client.json").write_text(
                json.dumps(self.report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        except Exception as error:
            print(f"[video] 录像状态保存失败：{error}", flush=True)

    def __enter__(self):
        try:
            self.client = CameraClient(self.endpoint, timeout_ms=20000)
            self.report.update(self.client.start_recording(self.output,
                recording_id=self.recording_id, expected_serial=self.serial, fps=self.fps))
            if self.report.get("status") != "recording":
                raise RuntimeError(self.report.get("error") or "相机未进入录像状态")
            print(f"[video] 真实相机录像已开始：{self.report['video_path']}", flush=True)
        except Exception as error:
            self.report.update(status="start_failed", error=f"{type(error).__name__}: {error}")
            print(f"[video] 未启动录像：{error}；请检查 camera server 是否已重启到新版。", flush=True)
        except BaseException:
            # 启动请求已送达但尚未收到响应时 Ctrl+C，也要停止同一编号的录像。
            self.close()
            raise
        self._save()
        return self

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.client is not None:
                self.report.update(self.client.stop_recording(self.recording_id))
                print(f"[video] 录像结束：{self.report.get('status')}；"
                      f"{self.report.get('video_path')}", flush=True)
        except Exception as error:
            self.report["stop_error"] = f"{type(error).__name__}: {error}"
            print(f"[video] 录像收尾失败：{error}", flush=True)
        finally:
            if self.client is not None:
                try:
                    self.client.close()
                except Exception as error:
                    self.report["client_close_error"] = f"{type(error).__name__}: {error}"
            self._save()

    def __exit__(self, *args):
        self.close()
