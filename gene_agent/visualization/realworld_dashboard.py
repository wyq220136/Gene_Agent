"""一个 Viser 内的七视图：对齐、回放与未执行的失败目标/FK证据。"""
from types import SimpleNamespace
from pathlib import Path
import json
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from gene_agent.visualization.afford_scene import _wxyz
from gene_agent.visualization.pick_bowl.scene import PickBowlScene
from gene_agent.visualization.realworld_scene import RealworldSceneApp
from gene_agent.visualization.realworld_pick_debug import _add_line_segments_compat, apply_trajectory_frame
from gene_agent.visualization.realworld_timeline import apply_observed_robot, bbox_segments
from gene_agent.visualization.realworld_failed_plans import failed_plan_entries, viewer_failures, show_failure_annotations, failure_info, detailed_failure_markdown, failure_reason_label, primary_failure_index
from gene_agent.visualization.failure_log import failure_log_lines
from gene_agent.visualization.realworld_failed_plans import resolved_task_failure, selected_failure_entries, failure_waypoint_poses

PANELS = ("1 · 初始标定 / 点云对齐", "2 · 规划轨迹", "3 · 感知点云逐帧",
          "4 · 点云 + 夹爪状态", "5 · 点云 + 物体 axis / bbox", "6 · 点云 + 夹爪 + 物体",
          "7 · 过程回放 / 失败目标 / IK 证据")


class ScopedScene:
    """复用既有显示器，用独立父节点控制整组可见性。"""
    def __init__(self, scene, prefix):
        self.scene, self.prefix = scene, prefix

    def __getattr__(self, name):
        method = getattr(self.scene, name)
        if name.startswith("add_"):
            return lambda path, *args, **kwargs: method(self.prefix + path, *args, **kwargs)
        return method


def scoped_server(server, prefix):
    return SimpleNamespace(scene=ScopedScene(server.scene, prefix), gui=server.gui,
                           initial_camera=server.initial_camera)


class RealworldDashboard:
    def __init__(self, server, scene, model, data, rgbd, warning, timeline, *, follow=False, capture_output=None,
                 auto_capture_failures=False, comparison_placement=None):
        self.server, self.scene, self.model, self.data = server, scene, model, data
        self.timeline, self.follow = timeline, follow
        self.capture_output = (Path(capture_output).resolve() if capture_output else
            Path(timeline.root)/'visualizations/viser')
        self.auto_capture_failures = auto_capture_failures
        self._auto_capture_started = False
        from threading import RLock
        self._view_lock = RLock()
        self._capture_camera_override = None
        self.base_qpos = data.qpos.copy()
        self.panel, self.dirty, self.playing = 0, True, False
        self.last_tick = self.last_refresh = time.monotonic()
        self.dynamic_handles, self.path_handle = [], None
        self.previous_path = None
        self.plan_target_handles = []
        self.plan_failure_handles = []
        self._log_lines, self._log_keys = [], set()
        with server.gui.add_folder("运行日志（只读）", expand_by_default=True):
            self.runtime_log = server.gui.add_markdown("等待保存的运行记录。")
        from gene_agent.feedback.realworld_progress import stage_failure_evidence
        self.failures = viewer_failures(timeline.root, stage_failure_evidence(timeline.root))
        server.gui.add_markdown("## 真机统一回放\n\n七个视图共用保存的 world 坐标系，单位米。"
            "plan-only 的视图3～7连续回放完整过程，以初始点云为参照；真机记录播放已采集的 RGB-D。"
            "不重新感知、配准、规划或控制硬件。")
        with server.gui.add_folder("视图选择（七个按钮）"):
            self.panel_buttons = []
            for index, label in enumerate(PANELS):
                button = server.gui.add_button(label)
                button.on_click(lambda _, i=index: self.select_panel(i))
                self.panel_buttons.append(button)
        self.title = server.gui.add_markdown("")
        self.pose_overlay = None
        if comparison_placement is not None:
            from gene_agent.visualization.realworld_pose_overlay import add_pose_overlay
            self.pose_overlay, self.pose_comparison = add_pose_overlay(server, scene, model, data, comparison_placement)
        primary = primary_failure_index(timeline.root, self.failures)
        self.stop_info = server.gui.add_markdown(detailed_failure_markdown(self.failures[primary])
            if self.failures else "")
        self.stop_info.visible = bool(self.failures)
        self.static_root = server.scene.add_frame("/unified/static", show_axes=False)
        with server.gui.add_folder("初始现场与对齐图层") as self.static_folder:
            self.static = RealworldSceneApp(scoped_server(server, "/unified/static"),
                                            scene, model, data, rgbd, warning)
            self.alignment_info = server.gui.add_markdown("")
            self._sdk_alignment()
        self.plan_target_root = server.scene.add_frame("/unified/planning_target", show_axes=False)
        self.plan_evidence_root = server.scene.add_frame("/unified/planning_evidence", show_axes=False)
        self.dynamic_root = server.scene.add_frame("/unified/perception", show_axes=False)
        self.robot_root = server.scene.add_frame("/unified/robot", show_axes=False)
        self.dynamic_data = mujoco.MjData(model)
        self.dynamic_data.qpos[:] = self.base_qpos
        mujoco.mj_forward(model, self.dynamic_data)
        self.robot = PickBowlScene(scoped_server(server, "/unified/robot"), model,
                                   self.dynamic_data, scene.get("robot_metadata", {}), {})
        self.process_root = server.scene.add_frame("/unified/process", show_axes=False)
        self.process_cloud = None
        if rgbd is not None:
            ids = np.flatnonzero(rgbd["valid"])
            ids = ids[np.linspace(0, max(0, len(ids)-1), min(timeline.max_points, len(ids)), dtype=int)]
            pose = np.asarray(scene["provenance"]["T_world_sdk"]) @ rgbd["T_sdk_camera"]
            self.process_cloud = server.scene.add_point_cloud("/unified/process/initial_cloud",
                points=rgbd["cloud"].reshape(-1, 3)[ids], colors=rgbd["rgb"].reshape(-1, 3)[ids],
                position=pose[:3, 3], wxyz=_wxyz(pose), point_size=.0025)
        self.process_rgb = None if rgbd is None else rgbd["rgb"]
        for geom_id, handle in self.robot.visual_handles.items():
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                    int(model.geom_bodyid[geom_id])) or "").lower()
            # 动态背景只有本帧点云；旧静态物体 mesh 不遮住新的感知结果。
            handle.visible = any(name.startswith(group + "_") or name == group
                                 for group in ("left", "right"))
        with server.gui.add_folder("完整过程回放（plan-only，视图3～7共用）") as self.process_folder:
            process = getattr(timeline, "process", None)
            self.process_frame = server.gui.add_slider("完整过程采样帧", min=0,
                max=max(1, 0 if process is None else len(process["times_s"])-1),
                step=1, initial_value=0, disabled=process is None)
            self.process_play = server.gui.add_button("播放 / 暂停完整过程", disabled=process is None)
            server.gui.add_button("上一过程帧").on_click(lambda _: self.step(-1))
            server.gui.add_button("下一过程帧").on_click(lambda _: self.step(1))
            self.process_speed = server.gui.add_slider("过程播放速度（倍）", min=.1, max=4., step=.1, initial_value=1.)
            self.process_fps = server.gui.add_slider("过程显示帧率（FPS）", min=1, max=60, step=1, initial_value=20)
            server.gui.add_button("回到完整过程起点").on_click(lambda _: self.rewind_process())
            self.process_info = server.gui.add_markdown("尚无已保存的完整过程状态。")
            if self.process_rgb is not None:
                server.gui.add_image(self.process_rgb, label="初始感知 RGB（固定参照）")
            self.process_frame.on_update(lambda _: self.invalidate())
            self.process_play.on_click(lambda _: self.toggle_play())
        with server.gui.add_folder("感知时间轴（视图3～6共用）") as self.dynamic_folder:
            self.frame = server.gui.add_slider("观测序号", min=0,
                max=max(1, len(timeline.frames)-1), step=1, initial_value=0,
                disabled=not timeline.frames)
            self.sample_mode = server.gui.add_checkbox("播放夹爪原始检测样本（需要带时间戳的新日志）", initial_value=False,
                                                       disabled=not timeline.feedback)
            self.feedback_frame = server.gui.add_slider("夹爪检测样本", min=0,
                max=max(1, len(timeline.feedback)-1), step=1, initial_value=0, disabled=not timeline.feedback)
            self.sample_mode.on_update(lambda _: self.invalidate())
            self.feedback_frame.on_update(lambda _: self.invalidate())
            self.previous = server.gui.add_button("上一帧")
            self.next = server.gui.add_button("下一帧")
            self.play = server.gui.add_button("播放 / 暂停感知")
            self.fps = server.gui.add_slider("感知播放帧率", min=1, max=15, step=1, initial_value=2)
            self.baseline = server.gui.add_checkbox("叠加第一帧点云（青色，固定参照）", initial_value=False)
            self.frame_info = server.gui.add_markdown("")
            self.rgb_image = server.gui.add_image(np.zeros((2, 2, 3), dtype=np.uint8), label="所选帧 RGB / 当帧 SAM3 mask")
            self.state_info = server.gui.add_markdown("")
            self.frame.on_update(lambda _: self.invalidate())
            self.baseline.on_update(lambda _: self.invalidate())
            self.previous.on_click(lambda _: self.step(-1))
            self.next.on_click(lambda _: self.step(1))
            self.play.on_click(lambda _: self.toggle_play())
        with server.gui.add_folder("规划时间轴（保存轨迹，非实测执行）") as self.plan_folder:
            self.plan_diagnostics = server.gui.add_checkbox("列出未执行的后端诊断路径（plan-only请在视图7查看）",
                initial_value=False, disabled=timeline.process is not None)
            self.plan_diagnostics.on_update(lambda _: self._refresh_plan_options())
            entries = self._plan_entries()
            options = tuple(f"{i:03d} · {row['label']}" for i, row in enumerate(entries)) or ("无保存规划",)
            self.plan = server.gui.add_dropdown("规划阶段（轨迹 / 失败目标）", options=options, initial_value=options[0],
                                                disabled=not entries)
            self.plan_frame = server.gui.add_slider("轨迹采样帧", min=0, max=1, step=1, initial_value=0,
                                                   disabled=not timeline.trajectories)
            self.plan_play = server.gui.add_button("播放 / 暂停轨迹", disabled=not timeline.trajectories)
            self.plan_speed = server.gui.add_slider("轨迹播放速度（倍）", min=.1, max=4., step=.1, initial_value=1.)
            self.plan_fps = server.gui.add_slider("轨迹显示帧率（FPS）", min=1, max=60, step=1, initial_value=20)
            server.gui.add_button("回到轨迹起点").on_click(lambda _: self.rewind_plan())
            self.plan_info = server.gui.add_markdown("选择阶段查看规划轨迹与失败位置。")
            self.plan_target_visible = server.gui.add_checkbox("显示普通规划目标（粉色球 + 坐标轴）", initial_value=True)
            self.plan_target_visible.on_update(lambda _: self.invalidate())
            self.plan_target_info = server.gui.add_markdown("目标随所选规划阶段显示；失败目标也可选，单位米。")
            self.plan.on_update(lambda _: self.change_plan())
            self.plan_frame.on_update(lambda _: self.invalidate())
            self.plan_play.on_click(lambda _: self.toggle_play())
        self.notice = server.gui.add_markdown("\n\n".join(timeline.warnings))
        with server.gui.add_folder('采集可视化日志'):
            self.capture_button = server.gui.add_button('保存当前 Viser 视图截图')
            self.capture_notice = server.gui.add_markdown('截图来源为保存状态的 Viser 重绘；与真实相机观测分开标记。')
            self.capture_button.on_click(self.capture_view)
            self.failure_capture_button = server.gui.add_button('补充当前失败的全景 / 目标 / 夹爪侧视图')
            self.failure_capture_button.on_click(self.capture_failure_views)
        with server.gui.add_folder('失败阶段证据') as self.failure_folder:
            options = tuple(f'{i:03d} · {r["phase_id"]}' for i,r in enumerate(self.failures)) or ('无失败规划',)
            self.failure_select = server.gui.add_dropdown('失败阶段', options=options, initial_value=options[primary], disabled=not self.failures)
            self.failure_candidate = server.gui.add_checkbox('显示选中失败 IK 候选（未执行）', initial_value=False)
            self.failure_paths = server.gui.add_checkbox('显示所选失败请求的后端诊断路径（未执行）', initial_value=False)
            self.failure_paths.on_update(lambda _: self.invalidate())
            self.failure_info = server.gui.add_markdown('音叉夹爪标注失败TCP；碰撞球使用保存的真实球心和半径。诊断路径默认隐藏。')
            self.failure_select.on_update(lambda _: self.invalidate())
            self.failure_candidate.on_update(lambda _: self.invalidate())
        self._refresh_runtime_log()
        self.select_panel(0)
        self.tick()

    def capture_view(self, event):
        """由连接的浏览器渲染并返回图像；不访问机器人或相机设备。"""
        from PIL import Image, ImageDraw
        from uuid import uuid4
        try:
            if event.client is None:
                raise ValueError('需要一个已连接且完成场景加载的浏览器客户端')
            self.tick()
            client = event.client
            camera = getattr(self, '_capture_camera_override', None) or dict(position=np.asarray(client.camera.position).tolist(),
                          wxyz=np.asarray(client.camera.wxyz).tolist(), fov=float(client.camera.fov))
            pixels = client.get_render(height=480, width=640, position=camera['position'],
                wxyz=camera['wxyz'], fov=camera['fov'], transport_format='jpeg', timeout=12.)
            if float(np.asarray(pixels).std()) < .5:
                raise ValueError('渲染图为空白；不登记为有效可视化证据')
            self.capture_output.mkdir(parents=True, exist_ok=True)
            stem = time.strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]
            image_path = self.capture_output/(stem+'.png')
            image = Image.fromarray(np.asarray(pixels,dtype=np.uint8))
            frame = (self.timeline.frames[min(int(self.frame.value),len(self.timeline.frames)-1)]
                     if self.timeline.frames and self.panel >= 2 else None)
            record = dict(source='viser_reconstruction', recorded_at_unix_ms=time.time()*1000.,
                image=image_path.name, active_panel=PANELS[self.panel], camera=camera,
                source_run=str(self.timeline.root), source_frame_number=(frame['frame_number'] if frame is not None else
                    self.scene.get('provenance',{}).get('source_frame_number') if self.panel == 0 else None),
                base_scene_snapshot_sha256=self.scene.get('snapshot',{}).get('snapshot_sha256'),
                claim='保存状态的浏览器渲染；不是现场相机照片或连续真实执行视频')
            record['camera_view'] = getattr(self, '_capture_camera_view', 'current_view')
            process = getattr(self.timeline, 'process', None) if self.panel >= 2 else None
            if process is not None:
                sample = min(int(self.process_frame.value), len(process['times_s'])-1)
                record.update(planned_process_sample=sample,
                    planned_process_time_s=float(process['times_s'][sample]),
                    planned_process_phase=process['phase_names'][sample],
                    source_frame_number=self.scene.get('provenance', {}).get('source_frame_number'))
                frame = None
            if self.panel == 6 and self.failures:
                row=self.failures[int(self.failure_select.value.split(' · ')[0])]
                record.update(failure_phase=row['phase_id'],result_ref=row['result_ref'],
                              error_id=row.get('error_id'),
                              candidate_displayed=bool(process is None and self.failure_candidate.value),
                              failure_snapshot_sha256=row.get('stage_snapshot_sha256'))
                record['rendered_qpos_snapshot_sha256'] = (row.get('stage_snapshot_sha256')
                    if getattr(self, '_failure_qpos_snapshot_used', False) else None)
                if process is None:
                    frame=next((f for f in self.timeline.frames if f['frame_number']==row.get('source_frame_number')),None)
                    record['source_frame_number']=None if frame is None else frame['frame_number']
            elif self.panel == 1:
                record.update(planned_trajectory=self.plan.value, planned_sample=int(self.plan_frame.value))
                record['error_id'] = (self._selected_plan() or {}).get('error_id')
            if frame is not None:
                record['source_frame_snapshot_sha256']=frame.get('provenance',{}).get('collision_snapshot_sha256')
            title = 'VISER SAVED-STATE RECONSTRUCTION | NOT A PHYSICAL CAMERA'
            detail = record.get('failure_phase') or record.get('camera_view', 'current_view')
            if self.panel == 6 and self.failures:
                facts = row.get('summary') or {}
                position_error = facts.get('best_position_error_m')
                detail += ' | '+('PLANNED PROCESS STATE' if process is not None else 'IK CANDIDATE NOT EXECUTED')
                if position_error is not None:detail += f' | FK error {position_error*1000:.1f} mm'
            if getattr(self, '_capture_camera_override', None) is not None:
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, image.width, 36), fill=(248, 250, 252))
                draw.text((7, 4), title, fill=(30, 45, 60))
                draw.text((7, 20), detail, fill=(30, 45, 60))
                record['overlay'] = [title, detail]
            image.save(image_path)
            image_path.with_suffix('.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            with (self.capture_output/'index.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
            from gene_agent.visualization.error_visualization import link_viser_capture
            link_viser_capture(self.timeline.root, record, image_path)
            self.capture_notice.content = f'已保存：`{image_path}`；来源 `viser_reconstruction`。'
            print(f'[visual] source=viser_reconstruction image={image_path} metadata={image_path.with_suffix(".json")}',flush=True)
            return image_path
        except Exception as error:
            self.capture_notice.content = f'截图未完成：{type(error).__name__}: {error}；原始运行和图像不变。'
            print('[visual] '+self.capture_notice.content,flush=True)
            return None

    def capture_failure_views(self, event):
        with self._view_lock:
            return self._capture_failure_views(event)

    def _capture_failure_views(self, event):
        """只用浏览器重绘保存状态；缺少客户端时明确缺证据，不访问相机。"""
        if event.client is None or not self.failures:
            self.capture_notice.content = '缺少已连接浏览器或失败记录；Viser补充视图尚未产生。'
            return []
        from scipy.spatial.transform import Rotation
        client = event.client
        row = self.failures[int(self.failure_select.value.split(' · ')[0])]
        target = row.get('target_tcp_pose_world')
        if target is None:
            self.capture_notice.content = '失败请求没有保存目标位姿，不能补造几何视图。'
            return []
        center = np.asarray(target, dtype=float)[:3, 3]
        old = (self.panel, tuple(client.camera.position), tuple(client.camera.wxyz), float(client.camera.fov))
        process = getattr(self.timeline, 'process', None)
        old_process_frame = None if process is None else self.process_frame.value
        if process is not None:
            self.process_frame.value = len(process['times_s'])-1
        self.select_panel(6)
        images = []
        try:
            for label, offset in [('overview', [.65, -.65, .45]),
                                  ('target_and_tcp', [-.28, -.26, .20]),
                                  ('gripper_side', [.30, -.12, .12])]:
                eye = center + offset
                # Viser get_render 使用 OpenCV 相机：+Z朝前、+Y朝下。
                z = center-eye; z /= np.linalg.norm(z)
                x = np.cross(z, [0., 0., 1.]); x /= np.linalg.norm(x)
                y = np.cross(z, x)
                xyzw = Rotation.from_matrix(np.column_stack((x, y, z))).as_quat()
                self._capture_camera_override = dict(position=eye.tolist(),
                    wxyz=xyzw[[3, 0, 1, 2]].tolist(), fov=.85)
                self._capture_camera_view = label
                self.dirty = True
                self.server.flush()
                path = self.capture_view(event)
                if path is not None:images.append(path)
            return images
        finally:
            self.panel = old[0]
            if old_process_frame is not None:
                self.process_frame.value = old_process_frame
            self._capture_camera_override = None
            self._capture_camera_view = 'current_view'
            self.dirty = True

    def invalidate(self):
        self.dirty = True

    def select_panel(self, index):
        self.panel, self.playing, self.dirty = index, False, True
        self.previous_path = None  # 失败视图共用标注层，返回轨迹视图时重新绘制。

    def step(self, delta):
        self.playing = False
        process = getattr(self.timeline, 'process', None)
        if self.panel >= 2 and process is not None:
            self.process_frame.value = min(max(0, int(self.process_frame.value)+delta), len(process['times_s'])-1)
        elif self.sample_mode.value and self.panel in (3, 5) and self.timeline.feedback:
            self.feedback_frame.value = min(max(0, int(self.feedback_frame.value)+delta), len(self.timeline.feedback)-1)
        elif self.timeline.frames:
            self.frame.value = min(max(0, int(self.frame.value)+delta), len(self.timeline.frames)-1)
        self.dirty = True

    def toggle_play(self):
        if self.panel == 1:
            row = self._selected_plan() or {}
            if row.get('entry_kind') not in {'trajectory', 'failed_trajectory'} or not len(row.get('positions_rad', ())):
                self.playing = False
                return
        self.playing = not self.playing
        self.last_tick = time.monotonic()
        if self.panel == 1:
            row = self._selected_plan()
            self._playback_position_s = self._playback_times(row)[int(self.plan_frame.value)]
            self._playback_frame = int(self.plan_frame.value)
        elif self.panel >= 2 and getattr(self.timeline, 'process', None) is not None:
            self._playback_frame = int(self.process_frame.value)
            self._playback_position_s = self.timeline.process['times_s'][self._playback_frame]

    def rewind_process(self):
        self.playing = False
        self.process_frame.value = 0
        self.dirty = True

    def rewind_plan(self):
        self.playing = False
        self.plan_frame.value = 0
        self.dirty = True

    @staticmethod
    def _playback_times(row):
        # 旧记录没有时间戳时仅按原查看器的名义采样率播放，不声称真实时长。
        if row.get('time_source') == 'sample_index':
            return np.arange(len(row['positions_rad']), dtype=float) * .08
        return np.asarray(row['times_s'], dtype=float)

    def _advance_plan_playback(self, now):
        row = self._selected_plan()
        if row is None or row['entry_kind'] not in {'trajectory', 'failed_trajectory'}:
            self.playing = False
            return
        self._advance_playback(now, row, self.plan_frame, self.plan_speed, self.plan_fps)

    def _advance_playback(self, now, row, control, speed, fps):
        """整过程与单段共用保存的时间；帧率只影响刷新，不改变速度。"""
        elapsed = now-self.last_tick
        if elapsed < 1./fps.value:
            return
        times = self._playback_times(row)
        index = min(int(control.value), len(times)-1)
        position = (self._playback_position_s if getattr(self, '_playback_frame', None) == index
                    else times[index])
        position = min(float(times[-1]), position+elapsed*speed.value)
        frame = min(len(times)-1, max(0, int(np.searchsorted(times, position, side='right'))-1))
        self._playback_position_s, self._playback_frame = position, frame
        control.value, self.last_tick = frame, now
        self.dirty = True
        if position >= times[-1]:
            self.playing = False
            self._append_log('INFO', f"[{row['label']}] 播放结束，停留在末帧。",
                             key=('playback_end', row['source'], row['label']))

    def _append_log(self, level, message, *, key=None):
        if key is not None and key in self._log_keys:
            return
        if key is not None:
            self._log_keys.add(key)
        self._log_lines.extend(f'[{level}] {line}' for line in str(message).splitlines())
        self._log_lines = self._log_lines[-200:]
        # 用纯文本代码块保留异常原文，不把日志中的 Markdown 当成界面组件。
        self.runtime_log.content = '````text\n'+'\n'.join(self._log_lines)+'\n````'

    def _refresh_runtime_log(self):
        from gene_agent.feedback.failure_archive import read_json
        path = self.timeline.root/'task_result.json'
        report = read_json(path)
        progress = read_json(self.timeline.root/'planning_progress.json')
        if report.get('mode') == 'plan_only':
            if report.get('planning_success'):
                message = f"完整任务规划完成：{report.get('completed_steps')}/{len(report.get('step_order', []))}；交互为理想假设，未验证物理成功。"
                self._append_log('INFO', message, key=('planning_complete', message))
            elif progress.get('status') == 'planning' and not report.get('first_failure'):
                step = progress.get('step_id', 'initial')
                stage = progress.get('stage')
                candidate = progress.get('candidate_index')
                message = f"[{step}] 规划中；交互采用理想运动学假设，自动继续完整任务。"
                if candidate is not None:
                    message += f" 候选 {candidate+1}/{progress.get('candidate_count', '?')}。"
                if stage:
                    state = progress.get('stage_status', 'planning')
                    state = '候选未采用，继续筛选' if state == 'failed' else state
                    message += f" 当前 {stage}: {state}。"
                message += " 候选筛选结束前保留上一条已提交轨迹，尚未显示新轨迹不表示规划结束。"
                self._append_log('INFO', message, key=('planning_progress', message))
        failure = resolved_task_failure(self.timeline.root, report.get('first_failure') or {})
        for row in self.failures:
            if report.get('mode') == 'plan_only' and not failure:
                continue
            if row.get('failure_state') and failure:
                continue  # 同一任务异常已在上方连同原始堆栈输出。
            message = f"[{row['phase_id']}] {failure_reason_label(row)}"
            message += '\n'+'\n'.join(failure_log_lines(row))
            level = 'WARN' if row.get('terminal') is False or '失败筛选分支' in row['phase_id'] else 'ERROR'
            self._append_log(level, message, key=('saved_failure', row.get('result_ref'), message))
        # 终止异常放在候选诊断之后，避免初次加载大量失败分支时被日志尾部截掉。
        if failure:
            phase = failure.get('phase_id') or failure.get('step_id') or 'unknown'
            message = f"[{phase}] {failure.get('code', 'failure')}: {failure.get('message', '')}"
            message += '\n'+'\n'.join(failure_log_lines({'raw_motion_result': failure}))
            self._append_log('ERROR', message, key=('task_failure', message))

    def change_plan(self):
        self.plan_frame.value = 0
        self.previous_path = None
        self.playing, self.dirty = False, True

    def _sdk_alignment(self):
        source = self.scene["provenance"]
        details = []
        for group, pose in source.get("tcp_poses_world", {}).items():
            sdk = np.asarray(pose)
            self.server.scene.add_frame(f"/unified/static/sdk_tcp/{group}", position=sdk[:3, 3],
                                        wxyz=_wxyz(sdk), axes_length=.13, axes_radius=.003)
            site = self.scene.get("robot_metadata", {}).get("tcp_sites", {}).get(group)
            if site:
                urdf = np.eye(4)
                urdf[:3, :3] = np.asarray(self.data.site(site).xmat).reshape(3, 3)
                urdf[:3, 3] = self.data.site(site).xpos
                self.server.scene.add_frame(f"/unified/static/urdf_tcp/{group}", position=urdf[:3, 3],
                    wxyz=_wxyz(urdf), axes_length=.08, axes_radius=.002)
                error = np.linalg.inv(sdk) @ urdf
                details.append(f"{group} SDK FK TCP / 模型 FK TCP："
                    f"{np.linalg.norm(error[:3, 3])*1000:.3f} mm / "
                    f"{Rotation.from_matrix(error[:3, :3]).magnitude()*180/np.pi:.3f}°")
        self.alignment_info.content = ("\n\n".join(details) or
            "本日志未保存 SDK FK TCP；只能核对已保存模型、SDK基座与相机坐标链，不能补算成历史 SDK 实测。")
        placement = source.get("synthetic_placement_world")
        if placement:
            self.alignment_info.content += (
                "\n\n**合成摆位预览**：物体模型按旧 run 的 world 位姿放置；"
                "碗 mask 点云已刚体移到新位姿；微波炉点云和当前桌面保持原感知帧。"
                "仅评估当前规划逻辑，不代表真机或物理成功。")

    def _clear_dynamic(self):
        for handle in self.dynamic_handles:
            handle.remove()
        self.dynamic_handles = []

    def _process(self):
        """视图3～7共享已提交的全场景状态链，不播放候选或补造中间状态。"""
        self._clear_dynamic()
        row = self.timeline.process
        index = min(int(self.process_frame.value), len(row['times_s'])-1)
        apply_trajectory_frame(self.model, self.dynamic_data, row, index, self.base_qpos)
        self.robot.update_visuals(self.dynamic_data)
        show_robot, show_objects = self.panel in (3, 5, 6), self.panel in (4, 5, 6)
        for geom_id, handle in self.robot.visual_handles.items():
            body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                    int(self.model.geom_bodyid[geom_id])) or ''
            geom = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ''
            object_mesh = any(word in (body+'/'+geom).lower() for word in ('bowl', 'table', 'microwave'))
            observed_cloud = geom == 'observed_rgbd_surface'
            handle.visible = ((show_objects if object_mesh else show_robot) and not observed_cloud
                              or observed_cloud and self.process_cloud is None)
        self.robot_root.visible = True
        phase = row['phase_names'][index]
        self.process_info.content = (f"**完整过程 · {index+1}/{len(row['times_s'])}**\n\n"
            f"时间 {row['times_s'][index]:.3f} / {row['times_s'][-1]:.3f} s；阶段 `{phase}`。\n\n"
            "连续播放全部已提交操作，末帧停止；门、碗及夹爪使用保存的完整状态。"
            "点云固定为初始感知参照；这是理想交互的运动学回放，未验证物理成功。"
            + ("\n\n初始 RGB-D 点云缺失，仅显示已保存模型。" if self.process_cloud is None else ''))
        if show_objects:
            for name in ('microwave', 'microwave_door', 'bowl'):
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                if body_id < 0:
                    continue
                body = self.dynamic_data.body(body_id)
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = body.xmat.reshape(3, 3), body.xpos
                self.dynamic_handles.extend([
                    self.server.scene.add_frame(f'/unified/perception/process/{name}/axis',
                        position=pose[:3, 3], wxyz=_wxyz(pose), axes_length=.09, axes_radius=.002),
                    self.server.scene.add_label(f'/unified/perception/process/{name}/name',
                        text=name+' · 规划状态', position=pose[:3, 3]),
                ])
                self._process_bbox(name, body_id)
        if self.panel == 6:
            self._failure(process=True)

    def _process_bbox(self, name, body_id):
        """包围盒来自当前 visual 几何；随已保存状态移动，不沿用初始物体位姿。"""
        bounds = []
        cache = getattr(self, '_process_geom_bounds', {})
        self._process_geom_bounds = cache
        for geom_id in self.robot.visual_handles:
            parent = int(self.model.geom_bodyid[geom_id])
            while parent and parent != body_id:
                parent = int(self.model.body_parentid[parent])
            if parent != body_id:
                continue
            if geom_id not in cache:
                if self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = int(self.model.geom_dataid[geom_id])
                    start, count = int(self.model.mesh_vertadr[mesh]), int(self.model.mesh_vertnum[mesh])
                    vertices = self.model.mesh_vert[start:start+count]
                    cache[geom_id] = np.array([vertices.min(axis=0), vertices.max(axis=0)])
                else:
                    kind, size = self.model.geom_type[geom_id], self.model.geom_size[geom_id]
                    if kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                        extent = size[:3]
                    elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                        extent = np.array([size[0], size[0], size[1] +
                            (size[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.)])
                    else:
                        extent = np.full(3, self.model.geom_rbound[geom_id])
                    cache[geom_id] = np.array([-extent, extent])
            pose = np.eye(4)
            pose[:3, :3] = self.dynamic_data.geom_xmat[geom_id].reshape(3, 3)
            pose[:3, 3] = self.dynamic_data.geom_xpos[geom_id]
            bounds.extend(bbox_segments(cache[geom_id], pose).reshape(-1, 3))
        if bounds:
            bounds = np.asarray(bounds)
            self.dynamic_handles.append(_add_line_segments_compat(self.server.scene,
                f'/unified/perception/process/{name}/bbox',
                points=bbox_segments([bounds.min(axis=0), bounds.max(axis=0)], np.eye(4)),
                colors=(255, 180, 35), thickness=.002, thickness_units='world'))

    def _dynamic(self):
        self._clear_dynamic()
        if not self.timeline.frames:
            self.frame_info.content = "本运行只有初始场景包，没有多帧 capture；动态视图缺数据。"
            return
        index = min(int(self.frame.value), len(self.timeline.frames)-1)
        feedback = None
        if self.sample_mode.value and self.panel in (3, 5) and self.timeline.feedback:
            feedback = self.timeline.feedback[min(int(self.feedback_frame.value), len(self.timeline.feedback)-1)]
            preceding = [i for i, r in enumerate(self.timeline.frames) if r["timestamp_ms"] <= feedback["timestamp_ms"]]
            index = preceding[-1] if preceding else 0
        row = self.timeline.frames[index]
        try:
            cloud = self.timeline.cloud(index)
            self.dynamic_handles.append(self.server.scene.add_point_cloud("/unified/perception/cloud",
                points=cloud["points"], colors=cloud["colors"], point_size=.0025))
            drift = ""
            if self.baseline.value:
                first = self.timeline.cloud(0)
                self.dynamic_handles.append(self.server.scene.add_point_cloud("/unified/perception/reference",
                    points=first["points"], colors=(30, 220, 245), point_size=.0015))
                # 同内外参及分辨率才比较同像素深度；不做 ICP。
                ids, a, b = np.intersect1d(first["ids"], cloud["ids"], return_indices=True)
                same_camera = (row["camera"]["serial"] == self.timeline.frames[0]["camera"]["serial"]
                    and row["camera"]["intrinsic_matrix"] == self.timeline.frames[0]["camera"]["intrinsic_matrix"]
                    and cloud["rgb"].shape == first["rgb"].shape
                    and np.allclose(row["T_world_camera"], self.timeline.frames[0]["T_world_camera"], atol=1e-9, rtol=0))
                if len(ids) and same_camera:
                    delta = cloud["depth_m"][b]-first["depth_m"][a]
                    drift = f"同采样像素深度差中位数 {np.median(delta)*1000:.2f} mm，|差|P95 {np.percentile(abs(delta),95)*1000:.2f} mm。含物体运动/遮挡，不是纯传感器漂移估计。"
            show_objects = self.panel in (4, 5)
            self.rgb_image.image = cloud["overlay"] if show_objects else cloud["rgb"]
            provenance = row["provenance"]
            sample_note = ""
            if feedback is not None:
                provenance = {**provenance,
                    "gripper_widths_m": {**provenance.get("gripper_widths_m", {}), feedback["group"]: feedback["width_m"]},
                    "live_state": {**provenance.get("live_state", {}), "gripper_width_sources": {
                        **provenance.get("live_state", {}).get("gripper_width_sources", {}), feedback["group"]: "SDK原始检测样本"}}}
                if feedback["joint_state"]:
                    provenance["joint_positions_by_group_rad"] = {
                        **provenance.get("joint_positions_by_group_rad", {}),
                        feedback["group"]: feedback["joint_state"]["positions_rad"]}
                lag = feedback["timestamp_ms"]-row["timestamp_ms"]
                sample_note = (f"\n\n夹爪检测时刻 {feedback['timestamp_ms']:.3f}；背景帧与检测相差 {lag:.1f} ms。"
                    "点云为最近已采帧；初始化检测早于第一帧时使用首个后续帧，不冒称同步拍摄。"
                    f"\n\n原始反馈：`{json.dumps(feedback['sdk_reading'], ensure_ascii=False)}`")
            objects = self.timeline.objects(index) if show_objects else []
            for i, obj in enumerate(objects):
                pose = obj["pose"]
                self.dynamic_handles.append(self.server.scene.add_frame(f"/unified/perception/pose_{i}",
                    position=pose[:3, 3], wxyz=_wxyz(pose), axes_length=.09, axes_radius=.002))
                self.dynamic_handles.append(self.server.scene.add_label(f"/unified/perception/name_{i}",
                    text=obj["object_id"] + " · FoundationPose", position=pose[:3, 3]))
                if obj["bounds"] is not None:
                    self.dynamic_handles.append(_add_line_segments_compat(self.server.scene,
                        f"/unified/perception/bbox_{i}", points=bbox_segments(obj["bounds"], pose),
                        colors=(255, 180, 35), thickness=.002, thickness_units="world"))
            show_robot = self.panel in (3, 5)
            has_robot = bool(provenance.get("joint_positions_by_group_rad"))
            self.robot_root.visible = show_robot and has_robot
            if show_robot and has_robot:
                apply_observed_robot(self.model, self.dynamic_data, self.base_qpos, provenance)
                self.robot.update_visuals(self.dynamic_data)
                for group, pose in ({} if feedback is not None else provenance.get("tcp_poses_world", {})).items():
                    pose = np.asarray(pose)
                    self.dynamic_handles.append(self.server.scene.add_frame(f"/unified/perception/gripper_tcp_{group}",
                        position=pose[:3, 3], wxyz=_wxyz(pose), axes_length=.1, axes_radius=.003))
            widths = provenance.get("gripper_widths_m", {})
            sources = provenance.get("live_state", {}).get("gripper_width_sources", {})
            states = [f"{group} 开口 {width*1000:.3f} mm · `{sources.get(group, '旧日志未标注来源')}`"
                      for group, width in widths.items()] if show_robot else []
            self.frame_info.content = (f"**{index+1}/{len(self.timeline.frames)} · frame={row['frame_number']}**\n\n"
                f"采集 Unix ms `{row['timestamp_ms']:.3f}`；目录 `{row['label']}`。\n\n"
                "坐标链：固定 T_world_sdk × 本帧已记录 T_sdk_camera × 相机深度反投影。无逐帧自动配准。\n\n" + drift)
            retained = provenance.get("perception_refresh", {}).get("object_observations", {})
            self.state_info.content = ("\n\n".join(states) + ("\n\n缺少本帧关节状态，不显示机器人。" if show_robot and not has_robot else "")
                + sample_note + "\n\n夹爪按程序消费状态离散播放；复用值不是当帧重新检测，未测量帧不插值。"
                + (f"\n\n当帧原始 FoundationPose：{', '.join(o['object_id'] for o in objects) or '无'}；"
                   f"当帧 SAM3 mask：{len(cloud['masks'])}。tracking 帧没有重新分割时不贴旧 mask。"
                   "\n\n物体沿用来源（未画成当帧 FP）：\n```json\n"
                   + json.dumps(retained, ensure_ascii=False, indent=2) + "\n```" if show_objects else ""))
        except (ValueError, KeyError, OSError) as error:
            self._clear_dynamic()
            self.robot_root.visible = False
            self.frame_info.content = f"本帧无法显示：{error}；没有替换成其他帧。"

    def _plan_entries(self):
        """成功轨迹与失败目标分开标记；目标行不补造零长度轨迹。"""
        rows = [dict(row, entry_kind="trajectory") for row in self.timeline.trajectories]
        signature = (repr(getattr(self.timeline, 'report_signature', None)),
                     tuple((r.get('error_id'), r.get('plan_ref'), r.get('result_ref')) for r in self.failures))
        if getattr(self, 'failed_plan_signature', None) != signature:
            root = getattr(self.timeline, 'root', None)
            self.failed_plan_rows = failed_plan_entries(root, viewer_failures(root, self.failures))
            self.failed_plan_signature = signature
        failed = self.failed_plan_rows
        if getattr(self.timeline, 'process', None) is not None:
            # 主时间轴仅追加一次终止阶段；请求、停止状态和诊断路径共用该阶段。
            if not self.failures:
                return rows
            root = getattr(self.timeline, 'root', None)
            selected = self.failures[primary_failure_index(root, self.failures)]
            if not selected.get('terminal') and not selected.get('failure_state'):
                return rows
            entries = selected_failure_entries(root, self.failures, selected)
            terminal = next((r for r in entries if r['entry_kind'] == 'failed_target'),
                            next((r for r in failed if r['entry_kind'] == 'failed_state'), None))
            if terminal is not None:
                stop = next((r for r in self.failures if r.get('failure_state')), selected)
                base = stop.get('qpos_snapshot')
                rows.append(dict(terminal, label=terminal['phase_id']+' · 规划失败',
                    base_qpos_snapshot=terminal.get('base_qpos_snapshot') if base is None else base))
            return rows
        # Detailed failed-path rows supersede an unlabelled duplicate in older records.
        for item in failed:
            if item['entry_kind'] == 'failed_trajectory':
                rows = [r for r in rows if not (tuple(r.get('joint_names', ())) == item['joint_names']
                    and np.array_equal(r.get('positions_rad'), item['positions_rad']))]
        rows.extend(row for row in failed if row['entry_kind'] != 'failed_trajectory'
                    or getattr(getattr(self, 'plan_diagnostics', None), 'value', False))
        return rows

    def _selected_plan(self):
        entries = self._plan_entries()
        if not entries:
            return None
        return entries[min(int(self.plan.value.split(" · ")[0]), len(entries)-1)]

    def _refresh_plan_options(self):
        entries = self._plan_entries()
        label = str(self.plan.value).partition(" · ")[2]
        options = tuple(f"{i:03d} · {row['label']}" for i, row in enumerate(entries)) or ("无保存规划",)
        selected = next((option for option in options if option.partition(" · ")[2] == label), options[0])
        self.plan.options = options
        self.plan.value = selected
        self.plan.disabled = not entries
        self.previous_path = None
        self.dirty = True

    def _show_plan_target(self, row):
        for handle in self.plan_target_handles:
            handle.remove()
        self.plan_target_handles = []
        value = None if row is None else row.get("target_tcp_pose_world")
        if value is None:
            self.plan_target_info.content = "**规划目标**：本段未记录 world_tcp 目标位姿，不以轨迹终点代替。"
            return
        pose = np.asarray(value, dtype=float)
        self.plan_target_handles = [] if row.get('failed') else [
            self.server.scene.add_frame("/unified/planning_target/tcp", position=pose[:3, 3],
                wxyz=_wxyz(pose), axes_length=.12, axes_radius=.003),
            self.server.scene.add_label("/unified/planning_target/label", "规划目标 TCP",
                position=pose[:3, 3] + np.array([0., 0., .025])),
            self.server.scene.add_icosphere("/unified/planning_target/marker", radius=.008,
                color=(255, 45, 165), position=pose[:3, 3]),
        ]
        xyz = ", ".join(f"{v:.5f}" for v in pose[:3, 3])
        state = " · 未生成轨迹 / 未执行" if row.get("entry_kind") == "failed_target" else ""
        self.plan_target_info.content = (f"**规划目标 TCP · world · 米{state}**\n\nXYZ：`[{xyz}]`"
            f"\n\n四元数 wxyz：`{[round(float(v), 5) for v in _wxyz(pose)]}`"
            f"\n\n目标来源：`{row.get('target_source')}`。这是规划目标，非实测终态。")

    def _planning(self):
        row = self._selected_plan()
        if row is None:
            self._show_plan_target(None)
            show_failure_annotations(self, None)
            self.plan_info.content = "没有已保存的规划轨迹或目标。"
            return
        saved_qpos = row.get('base_qpos_snapshot')
        base_qpos = np.asarray(saved_qpos) if saved_qpos is not None else self.base_qpos
        if base_qpos.shape != self.base_qpos.shape:base_qpos = self.base_qpos
        index = int(self.plan.value.split(" · ")[0])
        target_only = row["entry_kind"] == "failed_target"
        static_candidate = row["entry_kind"] in {"failed_candidate", "failed_state"}
        if row.get('failed') and hasattr(self, 'runtime_log'):
            self._append_log('WARN' if row.get('terminal') is False else 'ERROR',
                f"[{row['label']}] {failure_reason_label(row)}\n" + '\n'.join(failure_log_lines(row)),
                key=('selected_failure', row['source'], row['label']))
        self.plan_frame.disabled = self.plan_play.disabled = target_only or static_candidate
        if target_only:
            self.playing = False
            self.plan_frame.max = 1
            self.plan_frame.value = 0
            self._show_plan_target(row)
            show_failure_annotations(self, row)
            if self.path_handle is not None:
                self.path_handle.remove()
                self.path_handle = None
            self.data.qpos[:] = base_qpos
            for name, value in zip(row["joint_names"], row["start_positions_rad"]):
                self.data.qpos[self.model.joint(name).qposadr[0]] = value
            mujoco.mj_forward(self.model, self.data)
            self.static.geometry.update_visuals(self.data)
            self.static.geometry.set_robot_spheres_visible(False)
            self.previous_path = index
            diagnostic_hint = ('在视图7打开诊断路径开关可查看后端返回路径。\n\n'
                if getattr(self.timeline, 'process', None) is not None else
                '勾选‘列出未执行的后端诊断路径’可查看后端返回路径。\n\n')
            self.plan_info.content = ((diagnostic_hint if row.get("has_returned_paths") else "**该阶段仅保存目标：未生成轨迹、未执行。**\n\n") +
                "音叉夹爪为请求目标；机器人显示保存的起始关节。\n\n"
                + str(row["failure_summary"].get("conclusion", "")) + failure_info(row)
                + f"\n\n来源 `{row['source']}`。")
            return
        self.plan_frame.max = max(1, len(row["positions_rad"])-1)
        frame = min(int(self.plan_frame.value), len(row["positions_rad"])-1)
        if self.previous_path != index:
            self._show_plan_target(row)
            if self.path_handle is not None:
                self.path_handle.remove()
            scratch = mujoco.MjData(self.model)
            scratch.qpos[:] = base_qpos
            group = row["joint_names"][0].split("_joint_")[0]
            site = self.scene["robot_metadata"]["tcp_sites"][group]
            points = []
            for sample in range(len(row["positions_rad"])):
                apply_trajectory_frame(self.model, scratch, row, sample, base_qpos)
                points.append(scratch.site(site).xpos.copy())
            points = np.asarray(points)
            self.path_handle = (_add_line_segments_compat(self.server.scene, "/unified/planned_tcp",
                points=np.stack((points[:-1], points[1:]), axis=1), colors=((255, 150, 30) if row.get("failed") else (30, 150, 255)),
                thickness=.004, thickness_units="world") if len(points) > 1 else None)
            show_failure_annotations(self, row, points)
            self.previous_path = index
        if static_candidate:self.playing = False
        apply_trajectory_frame(self.model, self.data, row, frame, base_qpos)
        self.static.geometry.update_visuals(self.data)
        self.static.geometry.set_robot_spheres_visible(False)
        self.plan_info.content = (f"**保存的规划 / FK 预览** · {frame+1}/{len(row['positions_rad'])}；"
            + (f"轨迹时间 {row['times_s'][frame]:.3f}s" if row.get('time_source') != 'sample_index' else "原记录未保存时间，按采样序号显示")
            + f"\n\n来源 `{row['source']}`。背景固定为初始点云；"
            + ("物体模型播放已保存的运动学状态：门随操作转动，附着的碗随夹爪移动，松爪后保持释放位姿；"
               "未模拟重力或验证真实夹持。规划障碍仍是阶段快照。"
               if row.get("qpos_samples") is not None else
               "该日志仅保存臂轨迹，物体和规划障碍沿用阶段快照。") + failure_info(row))

    def _failure(self, *, process=False):
        if not process:
            self._clear_dynamic()
        if not self.failures:
            show_failure_annotations(self, None)
            self.failure_info.content = '当前运行没有失败阶段。'
            return
        row = self.failures[int(self.failure_select.value.split(' · ')[0])]
        frame = row.get('source_frame_number')
        match = next((i for i,r in enumerate(self.timeline.frames) if r['frame_number']==frame), None)
        if process:
            match = None
        elif match is not None:
            self.frame.value = match
            self._dynamic()
        else:
            self.failure_info.content = '未找到该失败阶段的同帧点云；仅显示记录的目标和候选。'
        self._show_failure_markers(row)
        show_candidate = bool(not process and self.failure_candidate.value and row.get('selected_joint_positions_rad') is not None)
        values = row.get('selected_joint_positions_rad') if show_candidate else row.get('start_joint_positions_rad')
        if not process:
            self.robot_root.visible = False
        phase_qpos = np.asarray(row.get('qpos_snapshot'), dtype=float) if row.get('qpos_snapshot') is not None else None
        self._failure_qpos_snapshot_used = bool(not process and phase_qpos is not None and phase_qpos.shape == self.base_qpos.shape
                                               and np.isfinite(phase_qpos).all())
        if values is not None and not process:
            self.dynamic_data.qpos[:] = phase_qpos if self._failure_qpos_snapshot_used else self.base_qpos
            if match is not None and not self._failure_qpos_snapshot_used:
                apply_observed_robot(self.model,self.dynamic_data,self.base_qpos,self.timeline.frames[match]['provenance'])
            for name,value in zip(row.get('start_joint_names') or [], values):
                self.dynamic_data.qpos[self.model.joint(name).qposadr[0]] = value
            mujoco.mj_forward(self.model,self.dynamic_data)
            self.robot.update_visuals(self.dynamic_data)
            self.robot_root.visible = True
        summary = row.get('summary') or {}
        self.failure_info.content = ('**'+row['phase_id']+' · 本段规划拒绝，未执行**\n\n'
            + ('机器人和物体保持完整过程的当前回放帧；目标/FK为失败诊断，不覆盖回放状态。' if process else
               '机器人显示：失败 IK 数值候选，不是实测终态。' if show_candidate else
               '机器人显示该请求的起始关节。' if values is not None else
               '音叉显示该请求的目标位姿。')
            + ('\n\n点云为初始感知参照，并非该失败阶段的新实测帧。' if process else
               '\n\n同帧点云 frame='+str(frame) if match is not None else '')
            + ('\n\n机器人使用当前过程帧保存的完整qpos。' if process else
               '\n\n机器人使用该请求的完整qpos快照，保留当时夹爪/非活动关节状态。' if self._failure_qpos_snapshot_used
               else '')
            + '\n\n'+detailed_failure_markdown(row)

            + '\n\n证据：`'+row['result_ref']+'` / `'+str(row.get('plan_ref'))+'`'
            + ('\n\n运动学数据：\n```json\n'+json.dumps(row['target_kinematics'],ensure_ascii=False,indent=2)+'\n```'
               if row.get('target_kinematics') else ''))

    def _show_failure_markers(self, failure):
        """所选请求仅显示一套位置证据；失败候选路径必须由用户显式打开。"""
        root = getattr(self.timeline, 'root', None)
        key = (id(failure), repr(getattr(self.timeline, 'report_signature', None)))
        if getattr(self, '_failure_marker_key', None) != key:
            self._failure_marker_key = key
            self._failure_marker_entries = selected_failure_entries(root, self.failures, failure)
        annotations = []
        paths_visible = getattr(getattr(self, 'failure_paths', None), 'value', False)
        for entry_index, entry in enumerate(self._failure_marker_entries):
            if entry['entry_kind'] == 'failed_candidate':
                continue  # 未收敛种子的FK不是IK失败请求位置，查看种子仍用独立候选条目。
            poses = failure_waypoint_poses(self, entry, entry['failure_annotations'])
            for original in entry['failure_annotations']:
                annotation = dict(original)
                pose = poses.get(annotation.get('sample_index'))
                if pose is not None and annotation.get('marker') != 'collision_sphere':
                    annotation['tcp_pose_world'] = pose
                annotation['text'] = entry['phase_id']+' · '+annotation['text']
                annotations.append(annotation)
            if paths_visible and entry['entry_kind'] == 'failed_trajectory':
                # 路径来自后端记录；使用同一请求关节做FK，绝不连接到执行前缀。
                count = len(entry['positions_rad'])
                queries = [dict(sample_index=i) for i in range(count)]
                all_poses = failure_waypoint_poses(self, entry, queries)
                if len(all_poses) != count:
                    continue
                points = np.asarray([all_poses[i][:3, 3] for i in range(count)])
                if count > 1:
                    self.dynamic_handles.append(_add_line_segments_compat(self.server.scene,
                        f'/unified/perception/failure/diagnostic_path_{entry_index}',
                        points=np.stack([points[:-1], points[1:]], axis=1),
                        colors=(155, 155, 155), thickness=.002, thickness_units='world'))
                self.dynamic_handles.append(self.server.scene.add_label(
                    f'/unified/perception/failure/diagnostic_path_{entry_index}/label',
                    text=entry['label']+' · '+entry['source'], position=points[-1]))
        show_failure_annotations(self, dict(failure_annotations=annotations))

    def tick(self):
        with self._view_lock:
            return self._tick()

    def _tick(self):
        now = time.monotonic()
        if self.auto_capture_failures and self.failures and not self._auto_capture_started:
            clients = self.server.get_clients()
            if clients:
                from threading import Thread
                from gene_agent.feedback.failure_archive import read_json
                primary = read_json(self.timeline.root/'failure_index.json').get('primary_error_id')
                chosen = next((i for i,r in enumerate(self.failures) if r.get('error_id') == primary),
                              next((i for i,r in enumerate(self.failures) if r.get('terminal')), 0))
                self.failure_select.value = self.failure_select.options[chosen]
                self._auto_capture_started = True
                Thread(target=self.capture_failure_views,
                       args=(SimpleNamespace(client=next(iter(clients.values()))),), daemon=True).start()
        if self.follow and now-self.last_refresh >= 2.:
            self.last_refresh = now
            previous = [(r["label"], r["revision"]) for r in self.timeline.frames]
            self.timeline.refresh()
            if self.timeline.refresh_reports():
                self._refresh_plan_options()
                process = getattr(self.timeline, 'process', None)
                self.process_frame.disabled = self.process_play.disabled = process is None
                self.process_frame.max = max(1, 0 if process is None else len(process['times_s'])-1)
                self.sample_mode.disabled = self.feedback_frame.disabled = not self.timeline.feedback
                self.feedback_frame.max = max(1, len(self.timeline.feedback)-1)
                self.dirty = True
            if [(r["label"], r["revision"]) for r in self.timeline.frames] != previous:
                self.frame.max = max(1, len(self.timeline.frames)-1)
                self.frame.disabled = not self.timeline.frames
                self.dirty = True
            self.notice.content = "\n\n".join(self.timeline.warnings)
            from gene_agent.feedback.realworld_progress import stage_failure_evidence
            failures = viewer_failures(self.timeline.root, stage_failure_evidence(self.timeline.root))
            if failures != self.failures:
                self.failures = failures
                primary = primary_failure_index(self.timeline.root, failures)
                self.stop_info.content = detailed_failure_markdown(failures[primary]) if failures else ""
                self.stop_info.visible = bool(failures)
                self._refresh_plan_options()
                self.failure_select.options = tuple(f'{i:03d} · {r["phase_id"]}' for i,r in enumerate(failures)) or ('无失败规划',)
                self.failure_select.disabled = not failures
                self.dirty = True
            self._refresh_runtime_log()
        if self.playing:
            if self.panel == 1:
                self._advance_plan_playback(now)
            elif self.panel >= 2 and getattr(self.timeline, 'process', None) is not None:
                self._advance_playback(now, self.timeline.process, self.process_frame,
                                       self.process_speed, self.process_fps)
            elif now-self.last_tick >= 1 / self.fps.value:
                self.last_tick = now
                if self.panel in (3, 5) and self.sample_mode.value and self.timeline.feedback:
                    self.feedback_frame.value = (int(self.feedback_frame.value)+1) % len(self.timeline.feedback)
                elif self.panel >= 2 and self.timeline.frames:
                    self.frame.value = (int(self.frame.value)+1) % len(self.timeline.frames)
                self.dirty = True
        if not self.dirty:
            return
        self.dirty = False
        process = self.panel >= 2 and getattr(self.timeline, 'process', None) is not None
        self.title.content = "### " + PANELS[self.panel]
        self.static_root.visible = self.panel < 2
        self.dynamic_root.visible = self.panel >= 2
        self.process_root.visible = process
        self.robot_root.visible = False
        self.plan_target_root.visible = self.panel == 1 and self.plan_target_visible.value
        self.plan_evidence_root.visible = self.panel in (1, 6)
        self.static_folder.visible = self.panel == 0
        self.plan_folder.visible = self.panel == 1
        self.dynamic_folder.visible = self.panel >= 2 and not process
        self.process_folder.visible = process
        self.failure_folder.visible = self.panel == 6
        self.failure_candidate.disabled = process
        self.sample_mode.visible = self.feedback_frame.visible = self.panel in (3, 5)
        if self.path_handle is not None:
            self.path_handle.visible = self.panel == 1
        if self.panel == 0:
            self.data.qpos[:] = self.base_qpos
            mujoco.mj_forward(self.model, self.data)
            self.static.geometry.update_visuals(self.data)
        elif self.panel == 1:
            self._planning()
        elif process:
            self._process()
        elif self.panel == 6:
            self._failure()
        else:
            self._dynamic()
