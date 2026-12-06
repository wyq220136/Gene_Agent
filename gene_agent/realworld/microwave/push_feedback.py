"""后台视觉测角，轨迹线程只查缓存；不在发令周期中拍照或访问网络。"""
from pathlib import Path
from threading import Event, Lock, Thread
import json
import math
import time

from gene_agent.realworld.motion_feedback import MotionFeedbackStop


class PushAngleFeedback:
    def __init__(self, read_angle, *, target_rad, stop_margin_rad, tolerance_rad,
                 output_dir, poll_interval_s=.2, max_sample_age_s=1., braking_time_s=.15,
                 join_timeout_s=10., clock=time.time):
        values = (target_rad, stop_margin_rad, tolerance_rad, poll_interval_s,
                  max_sample_age_s, braking_time_s, join_timeout_s)
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("视觉反馈参数必须有限")
        if (not 0 <= stop_margin_rad <= tolerance_rad
                or min(poll_interval_s, max_sample_age_s, join_timeout_s) <= 0
                or braking_time_s < 0):
            raise ValueError("提前量须在终态容差内，采样时限须为正")
        self.read_angle = read_angle
        self.target, self.margin = target_rad, stop_margin_rad
        self.poll, self.max_age = poll_interval_s, max_sample_age_s
        self.braking, self.join_timeout = braking_time_s, join_timeout_s
        self.clock = clock
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock, self.done = Lock(), Event()
        self.latest = self.error = self.stop_evidence = self.thread = None
        self.count = 0

    def _sample(self):
        sample = dict(self.read_angle())
        angle = float(sample["angle_rad"])
        stamp = float(sample["observed_at_unix_ms"]) / 1000
        frame = int(sample["frame_number"])
        if (not math.isfinite(angle) or not math.isfinite(stamp)
                or sample.get("predicted") is not False):
            raise ValueError("反馈门角必须是有限的新视觉测量，不能使用命令预测")
        age = self.clock() - stamp
        if age < -.05 or age > self.max_age:
            raise RuntimeError(f"视觉反馈帧过期或时间异常：age={age:.3f}s")
        with self.lock:
            previous = self.latest
            if previous and (frame <= previous["frame_number"]
                    or stamp <= previous["observed_at_unix_ms"] / 1000):
                # 重复帧不刷新采样时间；发令线程仍按最后有效帧检查时限。
                return
            rate = 0. if previous is None else max(0.,
                (angle - previous["angle_rad"]) / (stamp - previous["observed_at_unix_ms"] / 1000))
            sample.update(angle_rad=angle, angular_rate_rad_s=rate, frame_number=frame,
                          age_at_receive_s=age)
            self.latest = sample
            self.count += 1
        with (self.output / "samples.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")

    def _worker(self):
        while not self.done.wait(self.poll):
            try:
                self._sample()
            except Exception as error:
                with self.lock:
                    self.error = f"{type(error).__name__}: {error}"
                return

    def __enter__(self):
        # 首个有效读数必须在发任何轨迹点之前取得；启动时不接受盲推。
        try:
            self._sample()
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self._save_summary()
            raise
        self.thread = Thread(target=self._worker, name="push-door-angle", daemon=True)
        self.thread.start()
        return self

    def guard(self):
        with self.lock:
            sample = None if self.latest is None else dict(self.latest)
            error = self.error
        if error:
            raise RuntimeError("推门视觉反馈失败，停止后续轨迹：" + error)
        if sample is None:
            raise RuntimeError("没有有效推门视觉反馈")
        age = self.clock() - sample["observed_at_unix_ms"] / 1000
        if age < -.05 or age > self.max_age:
            raise RuntimeError(f"推门视觉反馈过期，停止后续轨迹：age={age:.3f}s")
        projected = sample["angle_rad"] + sample["angular_rate_rad_s"] * (max(0., age) + self.braking)
        if projected >= self.target - self.margin:
            evidence = {**sample, "sample_age_s": age, "target_rad": self.target,
                "stop_margin_rad": self.margin, "projected_angle_rad": projected,
                "decision": "visual_angle_stop",
                "claim": "中途跟踪反馈触发停止；最终物理开度须独立重新观测"}
            with self.lock:
                self.stop_evidence = evidence
            raise MotionFeedbackStop("门角已接近目标，停止发送剩余推门轨迹点", evidence)

    def summary(self):
        with self.lock:
            return {"sample_count": self.count, "latest": self.latest, "error": self.error,
                "stop_evidence": self.stop_evidence, "max_sample_age_s": self.max_age,
                "target_rad": self.target, "stop_margin_rad": self.margin,
                "poll_interval_s": self.poll, "braking_time_s": self.braking}

    def _save_summary(self):
        (self.output / "feedback_summary.json").write_text(json.dumps(self.summary(),
            ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def __exit__(self, exc_type, exc, tb):
        self.done.set()
        if self.thread is not None:
            self.thread.join(self.join_timeout)
            if self.thread.is_alive():
                with self.lock:
                    self.error = "视觉反馈线程未及时结束；禁止与最终观测并发使用跟踪会话"
                self._save_summary()
                raise RuntimeError(self.error)
        self._save_summary()
        return False


def run_push_with_feedback(runtime, stage, *, observer, target_rad, tolerance_rad,
                           settings, output_dir, execute):
    """保留原发令保护；只在实际连续推门时启动测角，退出后恢复保护。"""
    if not execute or not settings.get("enabled", False):
        return runtime.run_motion_stage(stage, execute=execute), None
    factory = getattr(observer, "make_push_angle_reader", None)
    if factory is None:
        raise RuntimeError("已启用推门视觉反馈，但观察器没有提供实时门角接口；未执行")
    feedback = PushAngleFeedback(factory(output_dir), target_rad=target_rad,
        tolerance_rad=tolerance_rad, stop_margin_rad=math.radians(settings.get("stop_margin_deg", 3.)),
        output_dir=output_dir, poll_interval_s=settings.get("poll_interval_s", .2),
        max_sample_age_s=settings.get("max_sample_age_s", 1.),
        braking_time_s=settings.get("braking_time_s", .15))
    previous_guard = runtime.execution_guard
    def guard():
        if previous_guard is not None:
            previous_guard()
        feedback.guard()
    with feedback:
        runtime.execution_guard = guard
        try:
            execution = runtime.run_motion_stage(stage, execute=True)
        finally:
            runtime.execution_guard = previous_guard
    return execution, feedback.summary()
