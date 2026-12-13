"""真机大阶段的 Viser 审批：仅显示已规划状态，绝不调用规划器或 SDK。

独立显示进程通过本地 Pipe 接收内存中的场景和轨迹；不等待规划 JSON 落盘。
真机进程退出后显示进程继续保留预览，供分析成功/失败的阶段。
"""
from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from gene_agent.realworld.reporting import save_optional_json


def command_samples(scene, group, stage, payload):
    """独立交接动作使用即将下发的同一轨迹；夹爪/单关节仅做运动学插值。"""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(scene["scene_xml_path"]))
    base = np.asarray(scene["snapshot"]["qpos_snapshot"], dtype=float)
    trajectory = payload.get("trajectory")
    if trajectory is not None:
        samples = []
        for stamp, row in zip(trajectory.times_s, trajectory.positions_rad):
            q = base.copy()
            for name, value in zip(trajectory.joint_names, row):
                q[model.joint(name).qposadr[0]] = value
            samples.append(dict(qpos=q.tolist(), group=group, phase_id=stage, time_s=float(stamp)))
        return samples
    end = base.copy()
    target = payload.get("target_joint_state")
    if target is not None:
        for name, value in zip(target["joint_names"], target["positions_rad"]):
            end[model.joint(name).qposadr[0]] = value
    else:
        grip = scene["robot_metadata"]["grippers"][group]
        width = payload["target_width_m"]
        for name in grip["joint_names"]:
            end[model.joint(name).qposadr[0]] = width / len(grip["joint_names"])
    return [dict(qpos=((1-a)*base+a*end).tolist(), group=group, phase_id=stage,
                 time_s=float(a)) for a in np.linspace(0, 1, 21)]


class ViserMacroApproval:
    """每个完整宏一次明确批准；关闭页面/断线不会自动批准。"""

    def __init__(self, output_dir, *, host="127.0.0.1", port=8120):
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.sequence = 0
        self.approved_stages = set()
        self.connection, child = multiprocessing.Pipe(duplex=True)
        self.process = subprocess.Popen(
            [sys.executable, "-m", __name__, "--connection-fd", str(child.fileno()),
             "--host", host, "--port", str(int(port))],
            pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, start_new_session=True)
        child.close()
        try:
            ready = self._receive("ready", timeout=45.)
        except BaseException:
            self.connection.close()
            if self.process.poll() is None:
                self.process.terminate()
            self.process.wait(timeout=10.)
            raise
        self.port = int(ready["port"])
        self.url = f"http://{host}:{self.port}"
        save_optional_json(self.output/"viser_server.json", {
            "pid": self.process.pid, "host": host, "port": self.port,
            "requested_port": int(port), "url": self.url,
            "transport": "local_pipe", "planner_called_by_viewer": False,
            "retained_after_execution": True})
        print(f"[viser] 真机分段规划/审批：{self.url}；显示进程 PID={self.process.pid}；"
              "本轮所有阶段共用此页面，只需打开一次。", flush=True)

    def _send(self, kind, **payload):
        if self.process.poll() is not None:
            raise RuntimeError("Viser 预览进程已停止；当前阶段未获批准")
        self.connection.send(dict(kind=kind, **payload))

    def _receive(self, expected, *, timeout=None):
        started = time.monotonic()
        while True:
            if self.connection.poll(.1):
                reply = self.connection.recv()
                if reply["kind"] == "error":
                    raise RuntimeError("Viser 预览失败："+reply["message"])
                if reply["kind"] == expected:
                    return reply
            if self.process.poll() is not None:
                raise RuntimeError("Viser 预览进程已退出；未发送本阶段命令")
            if timeout is not None and time.monotonic()-started > timeout:
                self.process.terminate()
                raise RuntimeError("Viser 服务启动超时；未批准真机执行")

    def begin(self, scene, macro):
        self.approved_stages.clear()
        self._send("begin", scene=scene, macro=macro)

    def update_preview(self, scene, macro, samples):
        self._send("progress", scene=scene, macro=macro, samples=samples)

    def failed(self, scene, macro, failure, samples=()):
        self.approved_stages.clear()
        self._send("failed", scene=scene, macro=macro, failure=failure, samples=list(samples))

    def __call__(self, scene, macro, samples):
        from gene_agent.feedback.runtime_timing import measure_runtime
        self.sequence += 1
        self.approved_stages.clear()
        self._send("approve", scene=scene, macro=macro, samples=samples, sequence=self.sequence)
        print(f"[approval] {macro}：阻塞等待人工批准或取消，不设审批超时；"
              "请在已打开的同一 Viser 页面操作。", flush=True)
        started = time.monotonic()
        with measure_runtime("manual_wait", "viser_macro_approval", metadata={"macro": macro}):
            while True:
                reply = self._receive("decision")
                # 旧阶段点击或不完整消息不是取消；未收到本阶段的明确决定就继续等待。
                if (type(reply.get("sequence")) is int and reply["sequence"] == self.sequence
                        and type(reply.get("approved")) is bool):
                    approved = reply["approved"]
                    break
        if approved:
            self.approved_stages = {s["phase_id"] for s in samples if "phase_id" in s}
        save_optional_json(self.output/f"{self.sequence:03d}_{macro.replace('/', '_')}.json", {
            "macro": macro, "approved": approved, "preview_samples": len(samples),
            "wait_s": time.monotonic()-started, "planner_called_by_viewer": False,
            "source_snapshot": scene["snapshot"]["snapshot_sha256"],
            "viewer": "viser", "trajectory_source": "selected_macro_plan"})
        return approved

    def approve_command(self, runtime, stage, payload):
        from gene_agent.realworld.microwave.macro_planning import macro_execution_active
        sources = payload.get("source_phase_ids") or ()
        if (macro_execution_active() or stage in self.approved_stages
                or (sources and set(sources).issubset(self.approved_stages))):
            self._send("executing", phase=stage)
            return True
        scene = getattr(runtime, "preview_scene", None)
        if scene is None:
            raise RuntimeError("Viser 审批缺少当前冻结场景；未执行该命令")
        self.begin(scene, stage)
        return self(scene, stage, command_samples(scene, runtime.robot.group, stage, payload))

    def finish(self, report):
        # 任务结果已产生，显示进程故障不能覆盖原始执行异常/报告。
        try:
            self._send("finished", report=report)
        except (OSError, RuntimeError) as error:
            print(f"[viser] 运行结果已保存；页面通知失败：{error}", flush=True)

    def close(self):
        # 只断开控制端；独立显示进程不含设备，可保留直到用户关闭。
        self.connection.close()


def load_cloud(scene, *, max_points=80000):
    """从该帧采集来源读取 RGB-D，不读取任何规划结果文件。"""
    from PIL import Image
    source = scene["provenance"]
    camera_path = Path(source["source_paths"]["camera"])
    tracked = json.loads(camera_path.read_text(encoding="utf-8"))
    origin = json.loads((camera_path.parent.parent/"capture_provenance.json").read_text(encoding="utf-8"))
    files = origin["source_files"]
    camera = json.loads(Path(files["camera.json"]).read_text(encoding="utf-8"))
    if camera["frame_number"] != source["source_frame_number"]:
        raise ValueError("点云采集帧与当前规划输入帧不一致")
    rgb = np.asarray(Image.open(files["rgb.png"]).convert("RGB"))
    scale = {"millimeter": .001, "millimeters": .001, "mm": .001,
             "meter": 1., "meters": 1., "m": 1.}[camera["depth_unit"]]
    depth = np.asarray(Image.open(files["depth.png"]), dtype=float)*scale
    k = np.asarray(camera["intrinsic_matrix"], dtype=float)
    v, u = np.indices(depth.shape)
    points = np.stack(((u-k[0, 2])*depth/k[0, 0], (v-k[1, 2])*depth/k[1, 1], depth), axis=-1)
    valid = np.isfinite(depth) & (depth > .1) & (depth < 3.)
    indices = np.flatnonzero(valid)
    indices = indices[np.linspace(0, len(indices)-1, min(max_points, len(indices)), dtype=int)]
    side = source.get("source_side", source["active_group"])
    pose = np.asarray(source["T_world_sdk"]) @ np.asarray(tracked[f"{side}_extrinsic_matrix"])
    return points.reshape(-1, 3)[indices]@pose[:3, :3].T+pose[:3, 3], rgb.reshape(-1, 3)[indices]


class MacroPreviewApp:
    """复用现有 URDF/mesh 显示适配；完整 qpos 同时驱动门、碗和夹爪。"""

    def __init__(self, server, connection):
        self.server, self.connection = server, connection
        self.geometry = self.model = self.data = None
        self.entries = []
        self.samples = []
        self.times = None
        self.pending = None
        self.playing = False
        self.cursor = 0.
        self.last_tick = time.monotonic()
        self.last_render = 0.
        self.loading = False
        self.plan_failure_handles = []
        server.scene.set_up_direction("+z")
        server.gui.add_markdown("## 真机执行前 · Viser 规划预览\n\n"
            "批准后执行同一份已选轨迹；未来门/碗随动为理想交互预测，点云保留为感知参照。")
        self.status = server.gui.add_markdown("等待真机阶段规划。")
        self.select = server.gui.add_dropdown("阶段记录", options=("等待规划",))
        self.frame = server.gui.add_slider("完整阶段采样帧", min=0, max=1, step=1, initial_value=0)
        self.speed = server.gui.add_slider("播放速度（倍）", min=.1, max=4., step=.1, initial_value=1.)
        self.fps = server.gui.add_slider("显示帧率（FPS）", min=1, max=60, step=1, initial_value=25)
        self.play = server.gui.add_button("播放 / 暂停")
        self.restart = server.gui.add_button("回到本阶段起点")
        self.approve = server.gui.add_button("批准执行当前完整阶段", disabled=True)
        self.reject = server.gui.add_button("取消当前阶段", disabled=True)
        self.error = server.gui.add_markdown("")
        self.cloud = server.gui.add_checkbox("显示感知点云", initial_value=True)
        self.cloud_handle = None
        self.select.on_update(lambda _: self._select())
        self.frame.on_update(lambda _: self._seek())
        self.play.on_click(lambda _: setattr(self, "playing", not self.playing))
        self.restart.on_click(lambda _: self._restart())
        self.approve.on_click(lambda _: self._decide(True))
        self.reject.on_click(lambda _: self._decide(False))
        self.cloud.on_update(lambda _: self._cloud_visibility())

    def _cloud_visibility(self):
        if self.cloud_handle is not None:
            self.cloud_handle.visible = self.cloud.value
        if self.geometry is not None:
            for gid, handle in self.geometry.visual_handles.items():
                if self.model.geom(gid).name == "observed_rgbd_surface":
                    handle.visible = self.cloud.value

    def _restart(self):
        self.cursor = 0.
        self.frame.value = 0
        self._render(0)

    def _seek(self):
        if not self.loading:
            self.cursor = float(self.frame.value)
            self._render(int(self.cursor))

    def _select(self):
        if self.loading:
            return
        entry = next((e for e in self.entries if e["label"] == self.select.value), None)
        if entry is not None:
            self.show(entry)

    def _decide(self, approved, sequence=None):
        # 历史阶段只能回放，不能用历史按钮批准新的命令。
        if self.pending is None or self.select.value != self.entries[-1]["label"]:
            return
        if sequence is not None and sequence != self.pending:
            return
        self.connection.send(dict(kind="decision", sequence=self.pending, approved=approved))
        self.pending = None
        self.approve.disabled = self.reject.disabled = True
        self.status.content = "已批准；真机执行所展示的轨迹。" if approved else "已取消；当前阶段不执行。"

    def show(self, entry):
        import mujoco
        from .pick_bowl.scene import PickBowlScene
        scene = entry["scene"]
        self.scene = scene
        self.base_qpos = np.asarray(scene["snapshot"]["qpos_snapshot"])
        self.loading = True
        try:
            self.error.content = ""
            for handle in self.plan_failure_handles:
                handle.remove()
            self.plan_failure_handles = []
            # 每个宏从新的实测场景显示；同一宏回放只更新 qpos，不重新规划。
            if getattr(self, "scene_identity", None) != scene["scene_xml_path"]:
                if self.geometry is not None:
                    for handle in [*self.geometry.visual_handles.values(), *self.geometry.collision_handles.values()]:
                        handle.remove()
                self.model = mujoco.MjModel.from_xml_path(str(scene["scene_xml_path"]))
                self.data = mujoco.MjData(self.model)
                self.data.qpos[:] = scene["snapshot"]["qpos_snapshot"]
                mujoco.mj_forward(self.model, self.data)
                self.geometry = PickBowlScene(self.server, self.model, self.data,
                                              scene["robot_metadata"], scene["snapshot"])
                self.scene_identity = scene["scene_xml_path"]
                if self.cloud_handle is not None:
                    self.cloud_handle.remove(); self.cloud_handle = None
                if not any(self.model.geom(g).name == "observed_rgbd_surface" for g in self.geometry.visual_handles):
                    try:
                        points, colors = load_cloud(scene)
                        self.cloud_handle = self.server.scene.add_point_cloud("/macro/observed_rgbd",
                            points=points, colors=colors, point_size=.003)
                        self._cloud_visibility()
                    except (OSError, ValueError, KeyError) as error:
                        self.error.content = f"点云显示失败：{type(error).__name__}: {error}"
                focus = self.data.body("microwave").xpos
                self.server.initial_camera.look_at = tuple(focus)
                self.server.initial_camera.position = tuple(focus+np.array([-.9, .85, .65]))
                self.server.initial_camera.up = (0., 0., 1.)
            self.samples = entry.get("samples") or [dict(qpos=scene["snapshot"]["qpos_snapshot"])]
            times = [s.get("time_s") for s in self.samples]
            self.times = (np.asarray(times) if all(t is not None for t in times)
                          and len(times) > 1 and np.all(np.diff(times) > 0) else None)
            self.frame.max = max(1, len(self.samples)-1)
            self.frame.value = 0
            self.cursor = 0.
            self.playing = len(self.samples) > 1
            self.last_tick = time.monotonic()
            self.approve.disabled = self.reject.disabled = not (
                self.pending is not None and entry is self.entries[-1])
            self._render(0)
            if entry.get("failure"):
                self._show_failure(entry["failure"])
            if entry.get("execution_report"):
                self._show_execution_report(entry["execution_report"])
        finally:
            self.loading = False

    def _show_execution_report(self, report):
        self.error.content += "\n\n### 执行结果\n\n```json\n"+json.dumps(
            report, ensure_ascii=False, indent=2, default=str)+"\n```"

    def _show_failure(self, failure):
        """沿用独立 Viser 的错误/音叉/碰撞球显示，只消费内存中的原始证据。"""
        from gene_agent.feedback.failure_location import failed_motion_stage
        from gene_agent.feedback.failure_contract import raw_motion_result
        from .realworld_failed_plans import (failed_plan_entries, detailed_failure_markdown,
            failure_waypoint_poses, show_failure_annotations)

        def find_stage(value):
            if hasattr(value, "to_dict"):
                value = value.to_dict()
            if not isinstance(value, dict):
                return None
            stage = failed_motion_stage(value)
            if stage and (stage.get("result") or {}).get("success") is False:
                return stage
            for key in ("details", "plan", "stage", "result", "failure"):
                found = find_stage(value.get(key))
                if found is not None:
                    return found
            return None

        stage = find_stage(failure)
        self.error.content = "### 规划错误\n\n```json\n"+json.dumps(
            failure, ensure_ascii=False, indent=2, default=str)+"\n```"
        if stage is None:
            return
        request = stage.get("request") or {}
        target = (request.get("target") or {}).get("matrix")
        raw = raw_motion_result(stage)
        from gene_agent.feedback.motion_diagnostics import summarize_motion_failure
        source = dict(phase_id=failure.get("phase_id") or failure.get("failure_phase") or stage.get("name"),
            result_ref="in_memory", raw_motion_result=raw,
            summary=summarize_motion_failure(raw).to_dict(), target_tcp_pose_world=target,
            start_joint_names=(request.get("start") or {}).get("joint_names"),
            start_joint_positions_rad=(request.get("start") or {}).get("positions_rad"))
        entries = failed_plan_entries(None, [source])
        annotations = []
        for row in entries:
            points = row.get("failure_annotations", [])
            poses = failure_waypoint_poses(self, row, points)
            annotations.extend({**point, **({"tcp_pose_world": poses[point["sample_index"]]}
                if point.get("sample_index") in poses and point.get("tcp_pose_world") is None else {})}
                for point in points)
        show_failure_annotations(self, {"failure_annotations": annotations}, prefix="/macro/planning_failure")
        self.error.content = detailed_failure_markdown(source)+"\n\n"+self.error.content

    def _render(self, index):
        if not self.samples or self.data is None:
            return
        import mujoco
        row = self.samples[min(index, len(self.samples)-1)]
        self.data.qpos[:] = row["qpos"]
        mujoco.mj_forward(self.model, self.data)
        self.geometry.update_visuals(self.data)

    def handle(self, message):
        kind = message["kind"]
        if kind in {"begin", "progress", "approve", "failed"}:
            macro = message["macro"]
            self.pending = message.get("sequence") if kind == "approve" else None
            if kind == "approve":
                # 每段使用新的按钮 ID；浏览器延迟到达的旧点击不能批准下一段。
                self.approve.remove(); self.reject.remove()
                self.approve = self.server.gui.add_button("批准执行当前完整阶段", disabled=True)
                self.reject = self.server.gui.add_button("取消当前阶段", disabled=True)
                sequence = self.pending
                self.approve.on_click(lambda _, seq=sequence: self._decide(True, seq))
                self.reject.on_click(lambda _, seq=sequence: self._decide(False, seq))
            self.error.content = ""
            if kind == "begin":
                entry = dict(scene=message["scene"], macro=macro, samples=[],
                             label=f"{len(self.entries)+1:03d} · {macro}")
                self.entries.append(entry)
            else:
                entry = self.entries[-1]
                entry.update(samples=message.get("samples", []))
            if kind == "failed":
                entry["failure"] = message["failure"]
            self.loading = True
            self.select.options = tuple(e["label"] for e in self.entries)
            self.select.value = entry["label"]
            self.loading = False
            self.show(entry)
            self.status.content = {"begin": f"正在规划：**{macro}**；未发送本阶段命令。",
                "progress": f"正在规划：**{macro}**；显示已完成的规划前缀。",
                "approve": f"**{macro}** 规划完成，阻塞等待批准或取消；未操作将持续等待。",
                "failed": f"**{macro}** 规划失败；本阶段未执行，后续阶段停止。"}[kind]
        elif kind == "executing":
            self.status.content = f"真机执行：`{message['phase']}`；复用已批准轨迹。"
        elif kind == "finished":
            report = message["report"]
            self.pending = None
            self.approve.disabled = self.reject.disabled = True
            self.status.content = f"本次运行结束：**{report.get('status', 'finished')}**；可选择阶段记录回放。"
            if report.get("first_failure") or report.get("failure"):
                if self.entries:
                    self.entries[-1]["execution_report"] = report
                if not self.entries or self.select.value == self.entries[-1]["label"]:
                    self._show_execution_report(report)
        elif kind == "disconnected":
            self.pending = None
            self.approve.disabled = self.reject.disabled = True
            self.status.content += "\n\n真机控制进程已断开；仅保留回放。"

    def tick(self):
        now = time.monotonic()
        elapsed = now-self.last_tick
        self.last_tick = now
        if not self.playing or not self.samples:
            return
        # 宏旧样本没有统一时间戳时沿用原预览的 25 Hz 名义采样率。
        if self.times is not None:
            indices = np.arange(len(self.times))
            position = np.interp(self.cursor, indices, self.times)
            self.cursor = float(np.interp(position+elapsed*self.speed.value, self.times, indices))
        else:
            self.cursor = min(len(self.samples)-1, self.cursor+elapsed*25*self.speed.value)
        if now-self.last_render >= 1./self.fps.value:
            self.loading = True
            self.frame.value = int(self.cursor)
            self.loading = False
            self._render(int(self.cursor))
            self.last_render = now
        if self.cursor >= len(self.samples)-1:
            self.playing = False
            self._render(len(self.samples)-1)


def serve(connection, *, host, port):
    import traceback
    from .afford_scene import create_scene_server
    server = None
    connected = True
    try:
        server = create_scene_server(host=host, port=port)
        app = MacroPreviewApp(server, connection)
        # 沿用纯视觉端的自动避让；主进程必须使用实际绑定端口发布审批地址。
        connection.send(dict(kind="ready", port=server.get_port()))
        while True:
            if connected and connection.poll():
                try:
                    app.handle(connection.recv())
                except EOFError:
                    connected = False
                    app.handle(dict(kind="disconnected"))
            app.tick()
            time.sleep(.005)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if connected:
            try:
                connection.send(dict(kind="error", message=f"{type(error).__name__}: {error}",
                                     traceback=traceback.format_exc()))
            except (OSError, EOFError):
                pass
        raise
    finally:
        connection.close()
        if server is not None:
            server.stop()


if __name__ == "__main__":
    import argparse
    from multiprocessing.connection import Connection
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection-fd", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8120)
    args = parser.parse_args()
    serve(Connection(args.connection_fd), host=args.host, port=args.port)
