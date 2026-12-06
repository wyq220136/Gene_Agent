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
from gene_agent.visualization.realworld_pick_debug import _add_line_segments_compat
from gene_agent.visualization.realworld_timeline import apply_observed_robot, bbox_segments
from gene_agent.visualization.realworld_failed_plans import failed_plan_entries, viewer_failures, show_failure_annotations, failure_info, detailed_failure_markdown, failure_reason_label, primary_failure_index

PANELS = ("1 · 初始标定 / 点云对齐", "2 · 规划轨迹", "3 · 感知点云逐帧",
          "4 · 点云 + 夹爪状态", "5 · 点云 + 物体 axis / bbox", "6 · 点云 + 夹爪 + 物体",
          "7 · 失败目标 / IK 候选（未执行）")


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
        from gene_agent.feedback.realworld_progress import stage_failure_evidence
        self.failures = viewer_failures(timeline.root, stage_failure_evidence(timeline.root))
        server.gui.add_markdown("## 真机统一回放\n\n七个视图共用保存的 world 坐标系，单位米。"
            "动态视图播放运行中已采集的 RGB-D；不重新感知、配准、规划或控制硬件。")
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
            if self.failures else "未保存规划失败证据。")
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
        for geom_id, handle in self.robot.visual_handles.items():
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                    int(model.geom_bodyid[geom_id])) or "").lower()
            # 动态背景只有本帧点云；旧静态物体 mesh 不遮住新的感知结果。
            handle.visible = any(name.startswith(group + "_") or name == group
                                 for group in ("left", "right"))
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
            entries = self._plan_entries()
            options = tuple(f"{i:03d} · {row['label']}" for i, row in enumerate(entries)) or ("无保存规划",)
            self.plan = server.gui.add_dropdown("规划阶段（轨迹 / 失败目标）", options=options, initial_value=options[0],
                                                disabled=not entries)
            self.plan_frame = server.gui.add_slider("轨迹采样帧", min=0, max=1, step=1, initial_value=0,
                                                   disabled=not timeline.trajectories)
            self.plan_play = server.gui.add_button("播放 / 暂停轨迹", disabled=not timeline.trajectories)
            self.plan_info = server.gui.add_markdown("没有保存轨迹时保持空白，不补造规划。")
            self.plan_target_visible = server.gui.add_checkbox("显示规划目标（粉色球 + 坐标轴）", initial_value=True)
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
            self.failure_candidate = server.gui.add_checkbox('显示选中失败 IK 候选（未执行）', initial_value=True)
            self.failure_info = server.gui.add_markdown('目标坐标轴、选中候选 FK 与红色误差线。候选不是实际终态。')
            self.failure_select.on_update(lambda _: self.invalidate())
            self.failure_candidate.on_update(lambda _: self.invalidate())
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
            if self.panel == 6 and self.failures:
                row=self.failures[int(self.failure_select.value.split(' · ')[0])]
                record.update(failure_phase=row['phase_id'],result_ref=row['result_ref'],
                              error_id=row.get('error_id'),
                              candidate_displayed=bool(self.failure_candidate.value),
                              failure_snapshot_sha256=row.get('stage_snapshot_sha256'))
                record['rendered_qpos_snapshot_sha256'] = (row.get('stage_snapshot_sha256')
                    if getattr(self, '_failure_qpos_snapshot_used', False) else None)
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
                detail += ' | IK CANDIDATE NOT EXECUTED'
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
            self._capture_camera_override = None
            self._capture_camera_view = 'current_view'
            self.dirty = True

    def invalidate(self):
        self.dirty = True

    def select_panel(self, index):
        self.panel, self.playing, self.dirty = index, False, True

    def step(self, delta):
        self.playing = False
        if self.sample_mode.value and self.panel in (3, 5) and self.timeline.feedback:
            self.feedback_frame.value = min(max(0, int(self.feedback_frame.value)+delta), len(self.timeline.feedback)-1)
        elif self.timeline.frames:
            self.frame.value = min(max(0, int(self.frame.value)+delta), len(self.timeline.frames)-1)
        self.dirty = True

    def toggle_play(self):
        if self.panel == 1 and not len((self._selected_plan() or {}).get("positions_rad", ())):
            self.playing = False
            return
        self.playing = not self.playing
        self.last_tick = time.monotonic()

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

    def _clear_dynamic(self):
        for handle in self.dynamic_handles:
            handle.remove()
        self.dynamic_handles = []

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
        # Detailed failed-path rows supersede an unlabelled duplicate in older records.
        for item in failed:
            if item['entry_kind'] == 'failed_trajectory':
                rows = [r for r in rows if not (tuple(r.get('joint_names', ())) == item['joint_names']
                    and np.array_equal(r.get('positions_rad'), item['positions_rad']))]
        rows.extend(failed)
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
        self.plan_target_handles = [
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
        static_candidate = row["entry_kind"] == "failed_candidate"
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
            self.plan_info.content = (("失败目标；后端返回的失败路径已在列表中另列，均未执行。\n\n" if row.get("has_returned_paths") else "**该阶段仅保存目标：未生成轨迹、未执行。**\n\n") +
                "粉色球和坐标轴为请求目标；机器人显示保存的起始关节。\n\n"
                + str(row["failure_summary"].get("conclusion", "")) + failure_info(row)
                + f"\n\n来源 `{row['source']}`；没有补造轨迹。")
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
            for q in row["positions_rad"]:
                for name, value in zip(row["joint_names"], q):
                    scratch.qpos[self.model.joint(name).qposadr[0]] = value
                mujoco.mj_forward(self.model, scratch)
                points.append(scratch.site(site).xpos.copy())
            points = np.asarray(points)
            self.path_handle = (_add_line_segments_compat(self.server.scene, "/unified/planned_tcp",
                points=np.stack((points[:-1], points[1:]), axis=1), colors=((255, 150, 30) if row.get("failed") else (30, 150, 255)),
                thickness=.004, thickness_units="world") if len(points) > 1 else None)
            show_failure_annotations(self, row, points)
            self.previous_path = index
        if static_candidate:self.playing = False
        self.data.qpos[:] = base_qpos
        for name, value in zip(row["joint_names"], row["positions_rad"][frame]):
            self.data.qpos[self.model.joint(name).qposadr[0]] = value
        mujoco.mj_forward(self.model, self.data)
        self.static.geometry.update_visuals(self.data)
        self.static.geometry.set_robot_spheres_visible(False)
        self.plan_info.content = (f"**保存的规划 / FK 预览** · {frame+1}/{len(row['positions_rad'])}；"
            + (f"轨迹时间 {row['times_s'][frame]:.3f}s" if row.get('time_source') != 'sample_index' else "原记录未保存时间，按采样序号显示")
            + f"\n\n来源 `{row['source']}`。背景固定为初始点云；"
            "物体和规划障碍属于初始快照，不表示逐帧碰撞验证或真实连续执行。" + failure_info(row))

    def _failure(self):
        self._clear_dynamic()
        if not self.failures:
            self.failure_info.content = '没有已保存的失败规划证据，不补造目标或 IK。'
            return
        row = self.failures[int(self.failure_select.value.split(' · ')[0])]
        frame = row.get('source_frame_number')
        match = next((i for i,r in enumerate(self.timeline.frames) if r['frame_number']==frame), None)
        if match is not None:
            self.frame.value = match
            self._dynamic()
        else:
            self.failure_info.content = '未找到该失败阶段的同帧点云；仅显示记录的目标和候选。'
        target = row.get('target_tcp_pose_world')
        fk = row.get('selected_fk_tcp_pose_world')
        for label, value in [('target',target), ('selected_fk',fk),
                             ('start_tcp',(row.get('target_kinematics') or {}).get('start_tcp_pose_world'))]:
            if value is None:
                continue
            pose = np.asarray(value)
            self.dynamic_handles.append(self.server.scene.add_frame('/unified/perception/failure/'+label,
                position=pose[:3,3], wxyz=_wxyz(pose), axes_length=.08, axes_radius=.002))
        if target is not None and fk is not None:
            self.dynamic_handles.append(_add_line_segments_compat(self.server.scene, '/unified/perception/failure/error',
                points=np.array([[np.asarray(fk)[:3,3],np.asarray(target)[:3,3]]]),
                colors=(255,40,40), thickness=.004, thickness_units='world'))
        if target is not None:
            self.dynamic_handles.append(self.server.scene.add_label('/unified/perception/failure/reason',
                failure_reason_label(row), position=np.asarray(target)[:3,3]+[0.,0.,.10]))
        show_candidate = bool(self.failure_candidate.value and row.get('selected_joint_positions_rad') is not None)
        values = row.get('selected_joint_positions_rad') if show_candidate else row.get('start_joint_positions_rad')
        self.robot_root.visible = False
        phase_qpos = np.asarray(row.get('qpos_snapshot'), dtype=float) if row.get('qpos_snapshot') is not None else None
        self._failure_qpos_snapshot_used = bool(phase_qpos is not None and phase_qpos.shape == self.base_qpos.shape
                                               and np.isfinite(phase_qpos).all())
        if values is not None:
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
            + ('机器人显示：失败 IK 数值候选，不是实测终态。' if show_candidate else
               '机器人显示：该请求的已记录起始关节；未保存的失败IK关节不补造。' if values is not None else
               '缺少该请求的机器人关节记录，仅显示保存的目标。')
            + ('\n\n同帧点云 frame='+str(frame) if match is not None else '\n\n该阶段同帧点云缺失，未替换成其他帧。')
            + ('\n\n机器人使用该请求的完整qpos快照，保留当时夹爪/非活动关节状态。' if self._failure_qpos_snapshot_used
               else '\n\n完整阶段qpos快照缺失：夹爪和非活动关节仅沿用保存现场，不能据此确认阶段碰撞。')
            + '\n\n'+detailed_failure_markdown(row)

            + '\n\n证据：`'+row['result_ref']+'` / `'+str(row.get('plan_ref'))+'`'
            + '\n\n运动学证据：\n```json\n'+json.dumps(row.get('target_kinematics'),ensure_ascii=False,indent=2)+'\n```'
            + '\n\n缺失：'+'；'.join(row.get('missing_evidence',[])))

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
                self.stop_info.content = detailed_failure_markdown(failures[primary]) if failures else "未保存规划失败证据。"
                self._refresh_plan_options()
                self.failure_select.options = tuple(f'{i:03d} · {r["phase_id"]}' for i,r in enumerate(failures)) or ('无失败规划',)
                self.failure_select.disabled = not failures
                self.dirty = True
        if self.playing:
            period = .08 if self.panel == 1 else 1 / self.fps.value
            if now-self.last_tick >= period:
                self.last_tick = now
                if self.panel == 1:
                    row = self._selected_plan()
                    if row is not None and row["entry_kind"] in {"trajectory", "failed_trajectory"}:
                        self.plan_frame.value = (int(self.plan_frame.value)+1) % len(row["positions_rad"])
                    else:
                        self.playing = False
                elif self.panel in (3, 5) and self.sample_mode.value and self.timeline.feedback:
                    self.feedback_frame.value = (int(self.feedback_frame.value)+1) % len(self.timeline.feedback)
                elif self.panel >= 2 and self.timeline.frames:
                    self.frame.value = (int(self.frame.value)+1) % len(self.timeline.frames)
                self.dirty = True
        if not self.dirty:
            return
        self.dirty = False
        self.title.content = "### " + PANELS[self.panel]
        self.static_root.visible = self.panel < 2
        self.dynamic_root.visible = self.panel >= 2
        self.robot_root.visible = False
        self.plan_target_root.visible = self.panel == 1 and self.plan_target_visible.value
        self.plan_evidence_root.visible = self.panel == 1
        self.static_folder.visible = self.panel == 0
        self.plan_folder.visible = self.panel == 1
        self.dynamic_folder.visible = self.panel >= 2
        self.failure_folder.visible = self.panel == 6
        self.sample_mode.visible = self.feedback_frame.visible = self.panel in (3, 5)
        if self.path_handle is not None:
            self.path_handle.visible = self.panel == 1
        if self.panel == 0:
            self.data.qpos[:] = self.base_qpos
            mujoco.mj_forward(self.model, self.data)
            self.static.geometry.update_visuals(self.data)
        elif self.panel == 1:
            self._planning()
        elif self.panel == 6:
            self._failure()
        else:
            self._dynamic()
