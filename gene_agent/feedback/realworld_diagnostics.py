"""真机规划证据与逐候选索引；读取和汇总均不连接设备。"""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import json
import hashlib
import time
from pathlib import Path
import shlex
import sys
import traceback
from uuid import uuid4
from .runtime_timing import timed_runtime_call

from .motion_diagnostics import summarize_motion_result, save_motion_diagnostic


@timed_runtime_call("diagnostics")
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                         default=lambda v: v.tolist()) + "\n"
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)
    return path


def candidate_inventory(candidates, plan=None, *, candidate_order=None, error=None):
    """生成、排序、评估和选中分别记录；没走到的阶段不能算失败路径。"""
    plan = plan or {}
    order = list(candidate_order or [c["candidate_id"] for c in candidates])
    rank = {name: i for i, name in enumerate(order)}
    attempts = plan.get("attempts", [])
    rows = []
    for generated_index, candidate in enumerate(candidates):
        name = candidate["candidate_id"]
        phases = []
        for index, attempt in enumerate(attempts):
            if attempt.get("candidate_id") != name:
                continue
            result = attempt.get("result") or {}
            summary = summarize_motion_result(result).to_dict() if result.get("failure") else None
            phases.append(dict(attempt_index=index, stage=attempt.get("stage"),
                request_id=(attempt.get("request") or {}).get("request_id") or attempt.get("request_id"),
                success=result.get("success"), summary=summary,
                failure=result.get("failure"), metrics=result.get("metrics", {}),
                postcheck_details={k: v for k, v in result.items() if k not in {
                    "success", "failure", "metrics", "request_id", "operation", "backend",
                    "planner_mode", "duration_s", "trajectory", "goal_state"}}))
        rejected = None
        for stage in ("final_grasp_ik", "pregrasp_ik", "pregrasp", "approach", "approach_contact_postcheck"):
            checked = [p for p in phases if p["stage"] == stage]
            if checked and all(p["success"] is False for p in checked):
                rejected = checked[0]
                break
        posture = [p for p in phases if p["stage"] == "pregrasp_posture_check" and p["success"] is False]
        bad_requests = {p["request_id"] for p in posture}
        viable = [p for p in phases if p["stage"] == "pregrasp_ik" and p["success"] is True
                  and p["request_id"] not in bad_requests]
        if rejected is None and posture and not viable:
            rejected = posture[0]
        chosen = name == plan.get("selected_candidate_id")
        prefix = {p["name"]: p["status"] for p in plan.get("stages", [])}
        prefix_planned = all(prefix.get(p) == "planned" for p in ("open", "pregrasp", "approach", "close"))
        status = ("selected" if chosen and prefix_planned else
                  "rejected" if rejected else "selected_prefix_incomplete" if chosen else
                  "evaluated_not_selected" if phases else
                  "not_evaluated" if name in rank else "not_in_selection")
        completed = {p["stage"] for p in phases}
        rows.append(dict(candidate_id=name, generated_index=generated_index,
            selection_index=rank.get(name), status=status,
            target_world_tcp=candidate.get("T_world_tcp"),
            parameters=candidate.get("parameters", {}), first_rejection=rejected,
            phases=phases, not_reached=[dict(stage=stage,
                reason=("earlier_stage_rejected" if rejected else
                        "selection_stopped_or_not_required"))
                for stage in ("final_grasp_ik", "pregrasp_ik", "pregrasp", "approach")
                if stage not in completed]))
    return dict(schema_version=1, canonical_stage_map="docs/01-task-skills.svg",
        task_stage="load_bowl/pick_bowl", generated_count=len(candidates),
        selection_count=len(order), selected_candidate_id=plan.get("selected_candidate_id"),
        candidate_order=order, counts=dict(Counter(r["status"] for r in rows)),
        candidates=rows, error=error,
        scope="每行是一个抓取候选；phase 是实际请求。未到达阶段不代表该路径已求解或失败。")


@timed_runtime_call("diagnostics")
def write_candidate_inventory(output, candidates, plan=None, **kwargs):
    payload = candidate_inventory(candidates, plan, **kwargs)
    from gene_agent.motion.recording import current_motion_recording
    policy = getattr(current_motion_recording(), "curobo_logs", None)
    if policy is not None:
        stages = {row["name"]: row["status"] for row in (plan or {}).get("stages", ())}
        prefix_ok = all(stages.get(name) == "planned" for name in ("open", "pregrasp", "approach", "close"))
        for row in payload["candidates"]:
            row["phase_count"] = len(row["phases"])
            for phase in row["phases"]:
                if phase.get("failure"):
                    phase["failure"] = {key: phase["failure"].get(key)
                                        for key in ("kind", "summary", "backend_status")}
                phase["metrics"] = {key: val for key, val in phase.get("metrics", {}).items()
                                    if key in {"backend_status", "request_reuse", "replay_request_ref"}}
            if prefix_ok:
                row["phases"] = []
        payload["detail_logging"] = "terminal_curobo_failure_only; full results use events/result refs"
    path = write_json(Path(output) / "candidate_diagnostics.json", payload)
    lines = ["# 抓碗候选筛选", payload["scope"],
             f"生成 {payload['generated_count']}；进入筛选 {payload['selection_count']}；状态 {payload['counts']}",
             "|候选|顺序|状态|首个拒绝阶段|原因|", "|---|---:|---|---|---|"]
    for row in payload["candidates"]:
        first = row["first_rejection"] or {}
        summary = first.get("summary") or {}
        reason = (summary.get("conclusion") or (first.get("failure") or {}).get("summary")
                  or first.get("postcheck_details", {}).get("reason")
                  or first.get("postcheck_details", {}).get("reason_code", ""))
        reason = str(reason).replace("|", "\\|").replace("\n", " ")
        lines.append(f"|{row['candidate_id']}|{row['selection_index']}|{row['status']}|{first.get('stage', '')}|{reason}|")
    path.with_suffix(".md").write_text("\n\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:]) + "\n", encoding="utf-8")
    return path


class RealworldRunDiagnostics:
    """一次真机运行的记录生命周期；旁路错误不会改写正式规划/执行结果。"""
    def __init__(self, output, *, perception_paths=(), options=None, metadata=None, failure_only=False):
        self.root = Path(output).resolve()
        self.request_output_dir = (self.root / "initial_scene" / "motion_requests"
                                   if failure_only else self.root / "motion_requests")
        self.options = dict(options or {"mode": "on_failure", "budget_s": 5.})
        from gene_agent.motion.curobo.diagnostics import DiagnosticOptions
        DiagnosticOptions(**self.options)
        self.metadata = dict(metadata or {})
        self.perception_paths = tuple(perception_paths)
        self.errors = []
        self._request_dirs = {self.request_output_dir}
        self._initial_attempted = False
        self._playback_trajectories = {}
        self._progress_sequence = 0
        self._progress_started = time.monotonic()
        from .failure_archive import FailureArchive
        self.failure_archive = FailureArchive(self.root)
        self._terminal_report = None
        from .curobo_log_policy import FailureOnlyCuroboLogs
        self.curobo_logs = FailureOnlyCuroboLogs(self) if failure_only else None

    @timed_runtime_call("diagnostics")
    def __enter__(self):
        from gene_agent.motion.recording import motion_recording
        from gene_agent.realworld.scene_archive import SceneArchive
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / "events.jsonl").exists():
            raise ValueError("诊断事件目录已有记录，不能混入另一轮运行")
        self.archive = SceneArchive(self.root / "initial_scene", metadata=self.metadata)
        self.stack = ExitStack()
        self.stack.enter_context(motion_recording(self))
        try:
            identity = {'git_commit': None}
            try:
                import subprocess
                project = Path(__file__).resolve().parents[2]
                files = ('gene_agent/realworld/microwave/door.py',
                         'gene_agent/realworld/microwave/door_handoff.py',
                         'gene_agent/realworld/microwave/door_wrap.py',
                         'gene_agent/realworld/microwave/door_macro.py',
                         'gene_agent/realworld/microwave/macro_planning.py',
                         'gene_agent/visualization/open3d_macro.py',
                         'gene_agent/realworld/microwave/door_reposition.py',
                         'gene_agent/realworld/microwave/task_transitions.py',
                         'gene_agent/tasks/policies/microwave_task/operations/before_knob.py',
                         'gene_agent/realworld/microwave/door_plane.py',
                         'gene_agent/realworld/microwave/door_planning.py',
                         'gene_agent/realworld/microwave/operation_perception.py',
                         'gene_agent/knowledge/operation/handle_pull.py',
                         'gene_agent/visualization/grasp_tuner/microwave_scene.py',
                         'tools/run/run_microwave_task1_realworld.py',
                         'gene_agent/motion/curobo/core.py', 'gene_agent/feedback/realworld_progress.py')
                identity.update(project_root=str(project),python=sys.executable,
                    file_sha256={name:hashlib.sha256((project/name).read_bytes()).hexdigest()
                                 for name in files if (project/name).is_file()})
                try:
                    commit = subprocess.run(['git','rev-parse','HEAD'],cwd=project,capture_output=True,text=True,timeout=2)
                    identity['git_commit'] = commit.stdout.strip() if commit.returncode == 0 else None
                except (OSError, subprocess.TimeoutExpired):
                    pass
                write_json(self.root/'code_identity.json',identity)
            except Exception as identity_error:
                self.record_error('code_identity',identity_error)
            write_json(self.root / "diagnostic_manifest.json", dict(schema_version=1,
                options=self.options, metadata=self.metadata,
                initial_scene_ref="initial_scene/manifest.json", events_ref="events.jsonl",
                error_contract="gene_agent.sim_real_failure.v1", summary_ref="summary.json",
                failure_index_ref="failure_index.json", request_failures_ref="request_failures.jsonl",
                planned_trajectory_dir="planned_trajectories",
                code_identity_ref='code_identity.json', progress_ref='progress.jsonl',
                scene_viewer=dict(entrypoint="tools/viewers/view_realworld_scene.py",
                    argv=["--run", str(self.root), "--host", "127.0.0.1", "--port", "8120"],
                    read_only=True, source="initial_scene/manifest.json")))
            viewer = Path(__file__).resolve().parents[2] / "tools/viewers/view_realworld_scene.py"
            print(f"[diagnostics] 记录目录：{self.root}", flush=True)
            print(f"[version] git={identity['git_commit']} python={sys.executable} source_hashes={self.root/'code_identity.json'}", flush=True)
            print("[diagnostics] Viser（观测完成后可打开）："
                  f"{shlex.quote(sys.executable)} {shlex.quote(str(viewer))} "
                  f"--run {shlex.quote(str(self.root))}", flush=True)
        except Exception:
            self.stack.close()
            raise
        return self

    def progress(self, kind, **fields):
        """即时终端摘要和 JSONL 使用同一事件，诊断 IO 失败不改变任务结果。"""
        try:
            return self._progress(kind, **fields)
        except Exception as error:
            self.record_error('progress', error)

    def _progress(self, kind, **fields):
        # elapsed_s始终表示运行时间轴；调用方传入的是本次操作耗时。
        if 'elapsed_s' in fields:
            fields.setdefault('duration_s', fields.pop('elapsed_s'))
        self._progress_sequence += 1
        elapsed = time.monotonic()-self._progress_started
        event = dict(schema_version=1, sequence=self._progress_sequence,
                     timestamp_unix_ms=time.time()*1000., elapsed_s=elapsed, kind=kind, **fields)
        text = f"[{kind}] +{elapsed:.2f}s"
        for name in ('phase', 'skill', 'operation', 'status', 'success', 'execute', 'frame', 'snapshot'):
            if fields.get(name) is not None:
                text += f" {name}={fields[name]}"
        if kind == 'observation':
            text += (f" measured={fields.get('refreshed')} retained={fields.get('retained')}"
                     f" predicted={fields.get('estimated')} door_rad={fields.get('door_angle_rad')}"
                     f" plane={fields.get('plane')}")
        if kind == 'planning_start':
            pose = fields.get('target_tcp_pose_world')
            text += f" target_xyz_m={None if pose is None else [round(row[3],5) for row in pose[:3]]} cache_hit={fields.get('cache_hit')}"
        if kind == 'planning_batch':
            text += f" requests={fields.get('requests')} passed={fields.get('success_count')} rejected={fields.get('failed_count')}（请求数非候选数）"
        if kind == 'skill_targets':
            text += ' phases='+','.join(p['phase_id'] for p in fields.get('phases',[]))
        if kind == 'execution_result':
            record = fields.get('record') or {}
            confirm = record.get('endpoint_confirmation') or {}
            readings = confirm.get('readings') or []
            final_sdk = (readings[-1].get('sdk_reading') or {}) if readings else {}
            text += (f" duration_s={fields.get('duration_s',0.):.3f}"
                     f" end_width_m={record.get('measured_end_width_m')}"
                     f" motion_complete={confirm.get('motion_complete')}"
                     f" endpoint_joint_error_rad={record.get('endpoint_error_rad')}"
                     f" failure={record.get('failure')}")
            if final_sdk:
                text += f" sdk_final={final_sdk.get('raw')}"
        try:
            with (self.root/'progress.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False, default=lambda v:v.tolist())+'\n')
            with (self.root/'progress.log').open('a', encoding='utf-8') as stream:
                stream.write(text+'\n')
            print(text, flush=True)
            visual = fields.get('visual') or {}
            if kind == 'observation' and visual.get('status') == 'available':
                index = dict(source='physical_camera_rgbd', frame=fields.get('frame'),
                    snapshot=fields.get('snapshot'), timestamp_unix_ms=event['timestamp_unix_ms'],
                    files=visual, claim='相机采集的离散观测帧，不代表连续执行录像')
                with (self.root/'visual_index.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(index,ensure_ascii=False)+'\n')
                print(f"[visual] source=physical_camera_rgbd frame={fields.get('frame')} rgb={visual['rgb']} depth={visual['depth']}",flush=True)
            if (kind == 'planning_result' and fields.get('success') is False
                    and fields.get('planning_role') != 'branch_probe'):
                summary = fields.get('failure_summary') or {}
                from .realworld_progress import print_failure_evidence
                print_failure_evidence(dict(phase_id=fields.get('phase'), execution_status='not_executed',
                    evidence_strength='finite_search', summary=summary,
                    target_kinematics=fields.get('target_kinematics'), missing_evidence=summary.get('unknowns', []),
                    result_ref=fields.get('result_ref'), plan_ref=str(Path(fields['result_ref']).with_name('plan.json'))))
        except Exception as error:
            self.record_error('progress', error)

    def print_viewer_ready(self):
        viewer = Path(__file__).resolve().parents[2]/'tools/viewers/view_realworld_scene.py'
        print('[viser] 初始场景已落盘，可在另一终端启动只读跟随查看器：', flush=True)
        print(f"[viser] {shlex.quote(sys.executable)} {shlex.quote(str(viewer))} --run {shlex.quote(str(self.root))} --follow --host 127.0.0.1 --port 8120 --capture-output {shlex.quote(str(self.root/'diagnosis/viser_captures'))}", flush=True)
        print('[viser] 启动后访问 http://127.0.0.1:8120；远程需转发对应端口。视图：对齐、轨迹、点云、夹爪、物体、联合回放、失败目标/FK。', flush=True)

    @timed_runtime_call("diagnostics")
    def record_trajectory(self, request, result, *, stage=None):
        """成功关节轨迹即时保存；独立于仅失败时落盘的 solver 详情策略。"""
        if not result.success or result.trajectory is None or request.operation.value == "ik":
            return None
        try:
            trajectory = result.trajectory.to_dict()
            identity = json.dumps([request.request_id, request.scene.snapshot_sha256,
                                   trajectory], sort_keys=True, allow_nan=False)
            key = hashlib.sha256(identity.encode()).hexdigest()
            if key in self._playback_trajectories:
                return self._playback_trajectories[key]
            index = len(self._playback_trajectories)
            path = self.root / "planned_trajectories" / f"{index:06d}_{key[:16]}.json"
            write_json(path, dict(schema_version=1, source_format="planned_motion_trajectory",
                stage=stage or request.request_id, request_id=request.request_id,
                group=request.group, operation=request.operation.value,
                scene_snapshot_sha256=request.scene.snapshot_sha256,
                recorded_at_unix_ms=time.time()*1000., trajectory=trajectory,
                target=None if request.target is None else request.target.to_dict(),
                approximate_ik=result.metrics.get("approximate_ik"),
                claim="保存的成功规划轨迹，供 FK 播放；不是实际连续执行或任务成功证据"))
            self._playback_trajectories[key] = str(path.relative_to(self.root))
            return self._playback_trajectories[key]
        except Exception as error:
            self.record_error("planned_trajectory", error)
            return None

    def finish(self, report):
        """在 planner 释放前按操作终态决定是否落盘详细 cuRobo 证据。"""
        if self.curobo_logs is not None:
            self.curobo_logs.finish(report)
        # 已完成的报告只供旁路读取，不复制可能带执行对象的策略状态。
        self._terminal_report = report
        return report

    def record_request_failure(self, request, result, *, source_ref=None, request_ref=None, full=False):
        """轻量请求失败始终保存；反馈异常不改写 planner 或 Skill 返回值。"""
        if result.success:
            return None
        try:
            return self.failure_archive.record(request, result, source_ref=source_ref,
                                               request_ref=request_ref, full=full)
        except Exception as error:
            self.record_error("normalized_failure", error)
            return None

    def record_error(self, scope, error):
        self.errors.append(dict(scope=scope, error=f"{type(error).__name__}: {error}"))
        try:
            write_json(self.root / "diagnostic_errors.json", self.errors)
        except Exception:
            pass

    @timed_runtime_call("diagnostics")
    def capture_initial(self, scene):
        if self._initial_attempted:
            return
        self._initial_attempted = True
        try:
            self.archive.add_scene(scene, label="initial")
            snapshot = scene.get("snapshot", {})
            print("[perception] 冻结现场："
                  f"frame={scene.get('provenance', {}).get('source_frame_number')} "
                  f"group={snapshot.get('active_group')} "
                  f"obstacles={len(snapshot.get('records', []))} "
                  f"snapshot={snapshot.get('snapshot_sha256')}", flush=True)
        except Exception as error:
            self.record_error("initial_scene", error)
        # 模型构建/导出失败时仍保存已有原始帧，不让现场证据随之丢失。
        try:
            self.archive.add_perception(scene, self.perception_paths)
            self.archive.save()
            self.print_viewer_ready()
            for folder in self.perception_paths:
                path = Path(folder)/'perception_setup.json'
                if path.is_file():
                    setup = json.loads(path.read_text(encoding='utf-8'))
                    reconstruction = setup.get('microwave_frame_reconstruction') or {}
                    self.progress('prepare_alignment', applied=reconstruction.get('applied'),
                        reason=reconstruction.get('reason'), plane=reconstruction.get('door_plane'))
                    print(f"[alignment] reconstruction_applied={reconstruction.get('applied')} reason={reconstruction.get('reason')} plane={ {k:(reconstruction.get('door_plane') or {}).get(k) for k in ('inlier_fraction','rmse_m','yaw_correction_deg','region_margin_m')} }", flush=True)
                    break
        except Exception as error:
            self.record_error("initial_perception", error)

    def wrap_observer(self, observe):
        def recorded(*, gripper_width_overrides=None):
            from gene_agent.feedback.runtime_timing import measure_runtime
            with measure_runtime("perception", "observe_collision_scene"):
                if gripper_width_overrides is None:
                    scene = observe()
                else:
                    scene = observe(gripper_width_overrides=gripper_width_overrides)
            with measure_runtime("diagnostics", "capture_initial_scene"):
                self.capture_initial(scene)
            try:
                from .realworld_progress import observation_fields
                self.progress('observation', **observation_fields(scene))
            except Exception as error:
                self.record_error('observation_progress', error)
            return scene
        from gene_agent.realworld.microwave.operation_perception import forward_observation_hooks
        forward_observation_hooks(observe, recorded)
        return recorded

    def note_selection(self, scene, candidates, parameters, profile_path, seed):
        try:
            result = self.archive.add_selection(scene, candidates, parameters, profile_path, seed)
            print("[grasp] 候选已生成："
                  f"count={len(candidates)} policy={parameters.get('candidate_order_policy')} "
                  f"profile={profile_path}", flush=True)
            return result
        except Exception as error:
            self.record_error("selection_scene", error)
            return None

    @timed_runtime_call("diagnostics")
    def record(self, requests, results, *, snapshot, replay_ref=None, invocation=None,
               source_batch_indices=None, source_batch_size=None):
        requests, results = list(requests), list(results)
        call_id = uuid4().hex
        if replay_ref:
            self._request_dirs.add(Path(replay_ref).resolve().parent)
        result_refs = []
        indices = tuple(range(len(requests))) if source_batch_indices is None else tuple(source_batch_indices)
        for index, (request, result) in enumerate(zip(requests, results)):
            self.record_trajectory(request, result)
            value = result.to_dict()
            identity = f"{call_id}_{index:04d}"
            if not result.success:
                value["error_report_ref"] = self.record_request_failure(
                    request, result, source_ref=f"motion_results/{identity}.json",
                    request_ref=str(replay_ref) if replay_ref else None, full=True)
            ref = write_json(self.root / "motion_results" / f"{identity}.json", value)
            result_refs.append(str(ref.relative_to(self.root)))
            event = dict(schema_version=1, episode_id=self.root.name,
                kind="planning", invocation_id=call_id, batch_index=indices[index],
                batch_size=len(requests) if source_batch_size is None else source_batch_size,
                invocation=invocation,
                stage_id=request.request_id, request_id=request.request_id,
                phase=("final_grasp_ik" if request.request_id.rsplit(":", 1)[-1] == "final_ik" else
                       "pregrasp_ik" if request.request_id.rsplit(":", 1)[-1].startswith("pregrasp_ik_") else
                       request.request_id.rsplit(":", 1)[-1]),
                candidate_id=request.request_id.rsplit(":", 1)[0] if ":" in request.request_id else None,
                operation=request.operation.value, state_id=request.scene.snapshot_sha256,
                scene_revision=request.scene.revision, group=request.group,
                target_world_tcp=request.target.matrix.tolist(),
                result_ref=str(ref.relative_to(self.root)),
                replay_request_ref=((str(Path(replay_ref).relative_to(self.root))
                    if Path(replay_ref).is_relative_to(self.root) else str(replay_ref)) if replay_ref else None),
                success=result.success, duration_s=result.duration_s,
                duration_scope="backend_method_only",
                error_report_ref=value.get("error_report_ref"),
                runtime_timing_event_id=result.metrics.get("runtime_timing_event_id"))
            if not result.success:
                try:
                    summary = summarize_motion_result(result, snapshot)
                    event["summary"] = summary.to_dict()
                    if self.curobo_logs is not None:
                        detail = write_json(self.root / "diagnostics" / f"{identity}.json", dict(
                            schema_version=2, request_id=request.request_id,
                            summary=summary.to_dict(), result_ref=event["result_ref"],
                            replay_request_ref=event["replay_request_ref"]))
                    else:
                        detail = save_motion_diagnostic(self.root, dict(event, planning=value), snapshot)
                    event["diagnostic_ref"] = str(detail.relative_to(self.root))
                except Exception as error:
                    event["diagnostic_error"] = f"{type(error).__name__}: {error}"
                    self.record_error("motion_diagnostic", error)
            encoded = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
            with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.flush()
        if requests and self.curobo_logs is None:
            phase = ("final_grasp_ik" if requests[0].request_id.rsplit(":", 1)[-1] == "final_ik" else
                     "pregrasp_ik" if requests[0].request_id.rsplit(":", 1)[-1].startswith("pregrasp_ik_") else
                     requests[0].request_id.rsplit(":", 1)[-1])
            failed = [result.to_dict() for result in results if not result.success]
            print(f"[planning] {phase}: requests={len(requests)} "
                  f"success={len(results) - len(failed)} failed={len(failed)} "
                  f"elapsed={sum(float(result.duration_s) for result in results):.3f}s", flush=True)
            if failed:
                reasons = Counter((item.get("failure") or {}).get("summary")
                                  or (item.get("failure") or {}).get("backend_status")
                                  or (item.get("failure") or {}).get("kind") or "未知失败"
                                  for item in failed)
                reason, count = reasons.most_common(1)[0]
                print(f"[planning] 主要失败：{count}/{len(failed)} {reason}", flush=True)

        return tuple(result_refs)

    @timed_runtime_call("diagnostics")
    def __exit__(self, typ, error, tb):
        if self.curobo_logs is not None and not self.curobo_logs.finished:
            # 未走到正常报告时，只把 cuRobo 调用栈中的异常归为后端失败。
            import traceback as traceback_module
            frames = traceback_module.extract_tb(tb) if tb is not None else ()
            backend_error = any("/motion/curobo/" in frame.filename.replace("\\", "/") for frame in frames)
            self.finish({"first_failure": {"code": "backend_error"}} if backend_error else {})
        self.stack.close()
        if self.curobo_logs is not None:
            try:
                path = self.root / "diagnostic_manifest.json"
                manifest = json.loads(path.read_text(encoding="utf-8"))
                manifest["curobo_logging"] = self.manifest_curobo_logging
                write_json(path, manifest)
            except Exception as recording_error:
                self.record_error("curobo_logging_manifest", recording_error)
        if error is not None:
            try:
                write_json(self.root / "diagnostic_exception.json", dict(
                    error=f"{typ.__name__}: {error}", exception_type=typ.__name__,
                    traceback="".join(traceback.format_exception(typ, error, tb))))
            except Exception as recording_error:
                self.record_error("exception_recording", recording_error)
        try:
            if not self._initial_attempted:
                self.archive.add_perception(None, self.perception_paths)
            for directory in self._request_dirs:
                self.archive.add_requests(directory)
        except Exception as recording_error:
            self.record_error("archive_inputs", recording_error)
        self.archive.manifest["recording_errors"] = list(self.errors)
        for scope, finalize in (("archive_manifest", self.archive.save),
                                ("normalized_failures", lambda: self.failure_archive.finish(
                                    self._terminal_report, exception=(
                                        {"error": f"{typ.__name__}: {error}", "type": typ.__name__}
                                        if error is not None else None))),
                                ("failure_summary", lambda: write_realworld_summary(self.root, compact=self.curobo_logs is not None))):
            try:
                finalize()
            except Exception as recording_error:
                self.record_error(scope, recording_error)
        return False


def inspect_realworld_run(root, *, candidate=None, stage=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("运行目录不存在")
    events, errors = [], []
    path = root / "events.jsonl"
    if path.is_file():
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            try:
                event = json.loads(line)
            except ValueError:
                errors.append(f"events.jsonl:{index+1} 不完整，覆盖可能缺失")
                continue
            if stage and stage not in event.get("stage_id", "") and stage != event.get("phase"):
                continue
            if candidate and candidate != event.get("candidate_id"):
                continue
            events.append(event)
    inventories = []
    for path in sorted(root.rglob("candidate_diagnostics.json")):
        if "initial_scene" in path.relative_to(root).parts:
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        if candidate:
            value["candidates"] = [r for r in value["candidates"] if r["candidate_id"] == candidate]
        inventories.append(dict(ref=str(path.relative_to(root)), **value))
    if not inventories:
        # 旧日志只能提炼已保存的 attempts；未记录的候选参数和现场不补造。
        for path in sorted(root.rglob("candidate_selection.json")):
            if "initial_scene" in path.relative_to(root).parts:
                continue
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                errors.append(str(path.relative_to(root)) + " 不完整")
                continue
            attempts = saved.get("plan", {}).get("attempts", [])
            order = saved.get("candidate_order") or list(dict.fromkeys(
                row.get("candidate_id") for row in attempts if row.get("candidate_id")))
            targets = {row["candidate_id"]: (row.get("request") or {}).get("target", {}).get("matrix")
                       for row in attempts if row.get("stage") == "final_grasp_ik"}
            candidates = [{"candidate_id": name, "T_world_tcp": targets.get(name),
                           "parameters": {"source": "legacy_parameters_not_recorded"}} for name in order]
            inventory = candidate_inventory(candidates, saved.get("plan"), candidate_order=order)
            inventory.update(ref=str(path.relative_to(root)), legacy_extracted=True,
                             scope="从旧 attempts 提炼；没有记录的生成候选/参数/现场保持未知")
            if candidate:
                inventory["candidates"] = [row for row in inventory["candidates"] if row["candidate_id"] == candidate]
            inventories.append(inventory)
            for index, row in enumerate(attempts):
                request, result = row.get("request") or {}, row.get("result") or {}
                request_id = request.get("request_id") or row.get("request_id")
                if (candidate and row.get("candidate_id") != candidate) or (stage and stage not in str(row.get("stage", ""))):
                    continue
                events.append(dict(request_id=request_id, stage_id=row.get("stage"), success=result.get("success"),
                    result_ref=f"{path.relative_to(root)}#/plan/attempts/{index}/result",
                    diagnostic_ref=None, replay_request_ref=result.get("metrics", {}).get("replay_request_ref"),
                    summary=summarize_motion_result(result).to_dict() if result.get("failure") else {}))
    operation_failures = []
    terminal_reports = []
    for path in sorted(root.rglob("*_result.json")):
        if "initial_scene" in path.relative_to(root).parts:
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            errors.append(str(path.relative_to(root)) + " 终态报告不完整")
            continue
        if not isinstance(report, dict):
            continue
        if not isinstance(report.get("execute"), bool) and path.name != "entry_result.json":
            continue
        reference = str(path.relative_to(root))
        terminal_reports.append(dict(report_ref=reference, status=report.get("status"),
            execute=report.get("execute"), task_success=report.get("task_success"),
            success=report.get("success"), kind=report.get("subtask") or report.get("skill_id")))
        failure = report.get("first_failure") or report.get("failure")
        if failure:
            operation_failures.append(dict(report_ref=reference, status=report.get("status"),
                execute=report.get("execute"), first_failure=failure))
    exception_path = root / "diagnostic_exception.json"
    exception = json.loads(exception_path.read_text()) if exception_path.is_file() else None
    recording_path = root / "diagnostic_errors.json"
    recording_errors = json.loads(recording_path.read_text()) if recording_path.is_file() else []
    planning_failures, phase_execution = [], []
    try:
        from .realworld_progress import stage_failure_evidence, executed_prefix
        planning_failures = stage_failure_evidence(root)
        phase_execution = executed_prefix(root)
    except Exception as error:
        errors.append(f'optional_stage_evidence: {type(error).__name__}: {error}')
    return dict(schema_version=1, root=str(root), events=events, inventories=inventories,
        planning_failures=planning_failures, phase_execution=phase_execution,
        exception=exception, recording_errors=recording_errors,
        terminal_reports=terminal_reports, operation_failures=operation_failures,
        task_result_coverage="available" if terminal_reports else "not_recorded; planning success is not task success",
        counts=dict(Counter("success" if e.get("success") is True else "failed" if e.get("success") is False else "unknown" for e in events)),
        errors=errors, initial_scene_ref="initial_scene/manifest.json",
        scope="只读已保存证据；没有执行的阶段不补造结果；有限搜索失败不是全局不可达证明。")


@timed_runtime_call("diagnostics")
def write_realworld_summary(root, *, compact=False):
    root = Path(root)
    payload = inspect_realworld_run(root)
    index_path = root / "failure_index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        payload["error_contract"] = index["contract"]
        payload["failure_index_ref"] = "failure_index.json"
        payload["primary_error_id"] = index["primary_error_id"]
        summary_path = root / "summary.json"
        if summary_path.is_file():
            payload["failure"] = json.loads(summary_path.read_text(encoding="utf-8")).get("failure")
    events = payload["events"]
    if compact:
        unique_failures = {}
        for failure in payload["operation_failures"]:
            key = json.dumps(failure.get("first_failure"), sort_keys=True, ensure_ascii=False)
            saved = unique_failures.setdefault(key, {**failure, "report_refs": []})
            saved["report_refs"].append(failure["report_ref"])
        payload["operation_failures"] = list(unique_failures.values())
        payload["event_count"] = len(events)
        payload["events_ref"] = "events.jsonl"
        payload["events"] = []
        payload["event_scope"] = "failed_curobo_requests_only"
        payload["inventories"] = [{key: value for key, value in row.items()
                                  if key in {"ref", "generated_count", "selection_count", "counts",
                                             "selected_candidate_id", "error", "scope"}}
                                 for row in payload["inventories"]]
    write_json(root / "failure_analysis.json", payload)
    lines = ["# 真机失败定位", payload["scope"],
        ("已记录 cuRobo 失败请求：" if compact else "规划请求：") + str(payload['counts']),
        "初始感知/场景包：initial_scene/manifest.json",
        "候选完整清单：各 selection/candidate_diagnostics.json 和同名 .md",
        "检查：python tools/diagnostics/inspect_realworld_run.py --run " + str(root) + " --details",
        "离线现场：python tools/diagnostics/replay_realworld_scene.py --bundle " + str(root / "initial_scene"),
        "|请求/阶段|分类|后端误差（m/rad）|详细证据|", "|---|---|---|---|"]
    for failure in payload['planning_failures']:
        s = failure.get('summary') or {}
        lines.insert(3, f"门规划 {failure['phase_id']}：本段未执行；{s.get('conclusion')} "
            f"选中seed={s.get('selected_seed_index')}；FK误差={s.get('best_position_error_m')}m / {s.get('best_rotation_error_rad')}rad；"
            f"阈值={s.get('position_tolerance_m')}m / {s.get('rotation_tolerance_rad')}rad；"
            f"证据={failure['result_ref']} / {failure['plan_ref']}；缺失={failure['missing_evidence']}")
    if not payload["terminal_reports"]:
        lines.insert(3, "未找到任务/子任务终态报告；不能从规划结果判断执行或任务成功。")
    for failure in payload["operation_failures"]:
        detail = failure["first_failure"]
        lines.insert(3, "首个操作拒绝：" + str(detail.get("code") or detail.get("kind"))
                     + "；" + str(detail.get("message") or detail.get("summary"))
                     + "；原报告：" + failure["report_ref"])
    if payload["exception"]:
        lines.insert(3, "运行异常：" + payload["exception"]["error"] + "；完整栈见 diagnostic_exception.json")
    if compact:
        groups = {}
        for row in events:
            if row.get("success"):
                continue
            summary = row.get("summary", {})
            key = (row.get("phase"), summary.get("kind"), summary.get("raw_status"),
                   summary.get("conclusion", "未知"))
            group = groups.setdefault(key, {"count": 0, "examples": []})
            group["count"] += 1
            if len(group["examples"]) < 3:
                group["examples"].append(row)
        for (phase, kind, status, conclusion), group in groups.items():
            example = group["examples"][0]
            reason = str(conclusion).replace("|", "\\|")
            lines.append(f"|{phase}（{group['count']} 次）|{reason}|见详细证据|{example.get('diagnostic_ref')}；完整索引 events.jsonl|")
    else:
        for row in payload["events"]:
            if row.get("success"):
                continue
            summary = row.get("summary", {})
            reason = str(summary.get("conclusion", "未知")).replace("|", "\\|")
            lines.append(f"|{row['request_id']}|{reason}|{summary.get('best_position_error_m')}/{summary.get('best_rotation_error_rad')}|{row.get('diagnostic_ref')}|")
    table_start = next(index for index, line in enumerate(lines) if line.startswith("|请求/阶段|"))
    (root / "failure_analysis.md").write_text("\n\n".join(lines[:table_start]) + "\n\n" + "\n".join(lines[table_start:]) + "\n", encoding="utf-8")
    return root / "failure_analysis.json"


def print_realworld_console_summary(root, report, *, subtask, execute, collision_mode,
                                    plan_only=False):
    """打印面向现场操作者的摘要；最后的机器可读 JSON 仍由 CLI 单独输出。"""
    root = Path(root).resolve()
    from gene_agent.visualization.realworld_pick_debug import load_pick_debug
    try:
        debug = load_pick_debug(root)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        debug = None
        debug_error = f"{type(error).__name__}: {error}"
    else:
        debug_error = None
    first_failure = report.get("first_failure") or report.get("failure") or {}
    if not first_failure and isinstance(report.get("grasp"), dict):
        first_failure = report["grasp"].get("first_failure") or {}
    stages = report.get("stages") or (report.get("grasp") or {}).get("stages") or []
    viewer = Path(__file__).resolve().parents[2] / "tools/viewers/view_realworld_scene.py"
    viewer_command = (f"{shlex.quote(sys.executable)} {shlex.quote(str(viewer))} "
                      f"--run {shlex.quote(str(root))} --follow --host 127.0.0.1 --port 8120 "
                      f"--capture-output {shlex.quote(str(root/'diagnosis/viser_captures'))}")
    from .realworld_progress import executed_prefix, stage_failure_evidence, print_failure_evidence
    try:
        prefix = executed_prefix(root)
    except Exception:
        prefix = []
    print("\n" + "=" * 78, flush=True)
    print("[task] 真机运行摘要", flush=True)
    mode = "execute" if execute else "plan_only" if plan_only else "preflight"
    print(f"[task] subtask={subtask} mode={mode} "
          f"collision={collision_mode or 'configured'} status={report.get('status')} "
          f"success={report.get('success', report.get('pick_success'))}", flush=True)
    if stages:
        print("[task] 阶段：" + ", ".join(
            f"{stage.get('phase_id', stage.get('name', stage.get('stage_id', stage.get('stage', '?'))))}="
            f"{stage.get('status', stage.get('success'))}"
            for stage in stages), flush=True)
    elif prefix:
        print('[task] 实际阶段：'+', '.join(f"{s['phase_id']}={s['status']}" for s in prefix), flush=True)
    else:
        print("[task] 阶段：尚未生成可执行阶段", flush=True)
    if debug is not None:
        print(f"[grasp] 候选={debug['candidate_count']} 状态={debug['status_counts']} "
              f"selected={debug['selected_candidate_id']}", flush=True)
        if debug["top_failures"]:
            top = debug["top_failures"][0]
            print(f"[grasp] 主要失败={top['count']}/{debug['candidate_count']} "
                  f"stage={next(iter(debug['failure_stage_counts']), 'unknown')} "
                  f"kind={top['kind']} backend={top['backend_status']} reason={top['reason']}", flush=True)
        if debug["clamp_summary"]:
            clamp = debug["clamp_summary"]
            print(f"[grasp] 桌面抬升修正={clamp['count']} 个 "
                  f"range={clamp['min_m'] * 1000:.2f}..{clamp['max_m'] * 1000:.2f}mm "
                  f"mean={clamp['mean_m'] * 1000:.2f}mm", flush=True)
        print(f"[trajectory] 已保存={debug['trajectory_count']}"
              + (f"；{debug['no_trajectory_reason']}" if debug["no_trajectory_reason"] else "；可在 Viser 回放"),
              flush=True)
        print(f"[evidence] selection={debug['selection_path']}", flush=True)
    elif debug_error:
        print(f"[grasp] 候选诊断加载失败：{debug_error}", flush=True)
    elif subtask in {'pick_bowl', 'load_bowl'}:
        print("[grasp] 未找到 selection.json；候选可能尚未生成", flush=True)
    if first_failure:
        print(f"[failure] code={first_failure.get('code', first_failure.get('kind'))}", flush=True)
        print(f"[failure] {first_failure.get('message') or first_failure.get('summary')}", flush=True)
    try:
        for evidence in stage_failure_evidence(root, report):
            print_failure_evidence(evidence)
    except Exception as error:
        print(f'[diagnostics] 补充摘要未完成：{type(error).__name__}: {error}',flush=True)
    print(f"[evidence] 逐阶段文本={root / 'progress.log'}；结构化事件={root / 'progress.jsonl'}", flush=True)
    print(f"[evidence] {root / 'failure_analysis.json'}", flush=True)
    print(f"[evidence] {root / 'initial_scene/manifest.json'}", flush=True)
    print(f"[viser] {viewer_command}", flush=True)
    print("=" * 78, flush=True)
    return viewer_command
