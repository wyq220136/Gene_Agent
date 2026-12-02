"""真机可读进度与失败证据索引；不连接设备、不重规划、不推测执行成功。"""
from __future__ import annotations
import json
from pathlib import Path
import time


def emit(kind, **fields):
    recorder = None
    try:
        from gene_agent.motion.recording import current_motion_recording
        recorder = current_motion_recording()
        if recorder is not None and hasattr(recorder, 'progress'):
            recorder.progress(kind, **fields)
    except Exception as error:
        try:
            if recorder is not None:
                recorder.record_error('progress', error)
        except Exception:
            pass


def emit_lazy(kind, fields):
    """日志字段的提取也属于旁路，不能在调用 emit 前抛错中止任务。"""
    try:
        emit(kind, **fields())
    except Exception as error:
        emit('diagnostic_error', scope=kind, error=f'{type(error).__name__}: {error}')


def observation_fields(scene):
    source = scene.get('provenance', {})
    refresh = source.get('perception_refresh', {})
    plane = refresh.get('door_plane') or {}
    visual = dict(source='physical_camera_rgbd', status='same_frame_capture_unavailable')
    try:
        folder = Path(scene['scene_xml_path']).parents[2]/'capture'
        camera = json.loads((folder/'camera.json').read_text(encoding='utf-8'))
        if camera.get('frame_number') == source.get('source_frame_number') and (folder/'rgb.png').is_file() and (folder/'depth.png').is_file():
            visual.update(status='available', rgb=str(folder/'rgb.png'), depth=str(folder/'depth.png'),
                          camera=str(folder/'camera.json'), context=str(folder/'viewer_context.json'))
    except (KeyError, IndexError, OSError, ValueError):
        pass
    return dict(frame=source.get('source_frame_number'), snapshot=scene.get('snapshot', {}).get('snapshot_sha256'),
        operation=refresh.get('operation'), door_angle_rad=source.get('door_angle_rad'),
        door_source=(source.get('angle_sources') or {}).get('door'),
        refreshed=refresh.get('refreshed_object_ids', []), retained=refresh.get('retained_object_ids', []),
        estimated=refresh.get('estimated_object_ids', []),
        object_observations=refresh.get('object_observations', {}),
        joint_positions_by_group_rad=source.get('joint_positions_by_group_rad'),
        gripper_widths_m=source.get('gripper_widths_m'),
        plane={k:plane.get(k) for k in ('applied','reason','yaw_correction_deg','inlier_fraction','rmse_m')},
        frame_age_at_input_s=source.get('frame_age_at_input_s'), visual=visual)


def trace_runtime(runtime):
    """在原 Runtime 实例上加日志；身份、类型和现场复核回调均保持原样。"""
    from functools import wraps

    def traced(original, name):
        @wraps(original)
        def call(stage, *args, **kwargs):
            started = time.monotonic()
            emit_lazy('execution_start', lambda:dict(phase=str(getattr(stage,'name',stage)), method=name,
                execute=kwargs.get('execute',False),target_width_m=kwargs.get('target_width_m'),
                command_mode=kwargs.get('command_mode')))
            try:
                result = original(stage, *args, **kwargs)
            except Exception as error:
                emit_lazy('execution_exception', lambda:dict(phase=str(getattr(stage,'name',stage)),
                    error=f'{type(error).__name__}: {error}'))
                # 继续传播原有硬件/执行异常；日志不能吞掉真实任务失败。
                raise
            emit_lazy('execution_result', lambda:dict(phase=str(getattr(stage,'name',stage)),
                status=result.get('status'),success=result.get('success'),elapsed_s=time.monotonic()-started,record=result))
            return result
        call._realworld_progress_traced = True
        return call
    try:
        for name in ('run_motion_stage','run_gripper_stage','run_last_joint_stage'):
            original = getattr(runtime,name,None)
            if callable(original) and not getattr(original,'_realworld_progress_traced',False):
                setattr(runtime,name,traced(original,name))
    except Exception as error:
        emit('diagnostic_error',scope='trace_runtime',error=f'{type(error).__name__}: {error}')
    return runtime


def stage_failure_evidence(root, report=None):
    """从已保存 result/plan 定位首个失败，兼容日志来自不同机器的绝对路径。"""
    root = Path(root)
    report = report or {}
    failure = report.get('first_failure') or report.get('failure') or {}
    phase = failure.get('phase_id')
    rows = []
    paths = sorted(root.rglob('result.json')) + sorted(root.rglob('transition_result.json'))
    for path in paths:
        if 'initial_scene' in path.relative_to(root).parts:
            continue
        try:
            result = json.loads(path.read_text(encoding='utf-8'))
            legacy_raw = None
            if path.name == 'transition_result.json':
                if path.with_name('result.json').is_file():
                    continue  # 新记录已用标准文件进入索引。
                stage = result.get('plan') or {}
                saved_result = stage.get('result') or {}
                request = stage.get('request') or {}
                failure = saved_result.get('failure') or {}
                if saved_result.get('success') is not False or not request:
                    continue
                legacy_raw = {**(saved_result.get('metrics') or {}), **(failure.get('details') or {}),
                    'status': failure.get('backend_status'), 'message': failure.get('summary')}
                legacy_raw['failure_category'] = legacy_raw.get('failure_category') or failure.get('kind')
                result = {**result, 'phase_id':result.get('phase_id') or stage.get('name'),
                    'effective_tcp_pose_world':(request.get('target') or {}).get('matrix'),
                    'start_joint_names':(request.get('start') or {}).get('joint_names'),
                    'start_joint_positions_rad':(request.get('start') or {}).get('positions_rad'),
                    'stage_collision_snapshot_sha256':(request.get('scene') or {}).get('snapshot_sha256')}
            if result.get('planning_role') == 'branch_probe':
                continue  # 路线筛选失败会切换到回home，不是正式任务停止点。
            if result.get('success') is not False or not result.get('phase_id'):
                continue
            if phase and result['phase_id'] != phase:
                continue
            raw_path = path if legacy_raw is not None else path.with_name('plan.json')
            raw = legacy_raw if legacy_raw is not None else (json.loads(raw_path.read_text(encoding='utf-8')) if raw_path.is_file() else {})
        except (OSError, ValueError, AttributeError):
            continue
        from gene_agent.feedback.motion_diagnostics import summarize_motion_failure
        summary = summarize_motion_failure(raw).to_dict() if raw else result.get('failure_summary', {})
        collected = raw.get('failure_evidence') or {}
        goal = collected.get('goal') or {}
        ik = raw.get('ik_diagnostic') or goal.get('ik') or {}
        provenance_path = path.with_name('observed_stage_provenance.json')
        try:
            provenance = json.loads(provenance_path.read_text(encoding='utf-8')) if provenance_path.is_file() else {}
        except (OSError, ValueError):
            provenance = {}
        selected = next((s for s in ik.get('seeds', []) if s.get('index') == ik.get('selected_seed_index')), {})
        missing = []
        if not raw:
            missing.append('缺少原始 plan.json')
        if not raw.get('target_kinematics'):
            missing.append('缺少目标伸展边界与起点/候选 Jacobian 诊断')
        diagnostic_notes = []
        probe = ik.get('world_obstruction_probe') or goal.get('world_obstruction_probe')
        if not probe:
            budget = collected.get('budget') or {}
            skipped = [item for item in budget.get('skipped', ()) if 'world_relaxed_ik' in item]
            if skipped:
                reasons = budget.get('skip_reasons') or {}
                diagnostic_notes.append('关闭场景碰撞的对照未执行：'+
                    ', '.join(item+':'+','.join(reasons.get(item) or ['legacy_budget_rejection_reason_not_recorded'])
                              for item in skipped)+
                    f"；已用补充求解={budget.get('solver_calls')}/{budget.get('max_solver_calls', '旧记录未保存上限')}")
            if summary.get('kind') != 'confirmed_invalid_start':
                missing.append('没有关闭场景碰撞的对照求解；目标可行性按已记录的IK结果报告')
        # 本函数索引的是未执行的规划失败，执行视频不是该层故障归因的前提。

        rows.append(dict(phase_id=result['phase_id'], result_ref=str(path.relative_to(root)),
            stage_snapshot_sha256=result.get('stage_collision_snapshot_sha256'),
            plan_ref=str(raw_path.relative_to(root)) if raw else None,
            execution_status='not_executed; planning rejected', summary=summary,
            target_tcp_pose_world=result.get('effective_tcp_pose_world'),
            start_joint_names=result.get('start_joint_names'), start_joint_positions_rad=result.get('start_joint_positions_rad'),
            source_frame_number=result.get('source_frame_number', provenance.get('source_frame_number')),
            selected_fk_tcp_pose_world=selected.get('fk_tcp_pose_world'),
            selected_joint_positions_rad=selected.get('joint_positions_rad'),
            target_kinematics=raw.get('target_kinematics'),
            missing_evidence=missing, diagnostic_notes=diagnostic_notes,
            evidence_strength=summary.get('evidence_strength') or (raw.get('failure_detail') or {}).get('evidence_strength', 'insufficient_evidence'),
            root_cause_status=('confirmed_configuration_violation' if summary.get('kind') == 'confirmed_invalid_start'
                               else 'bounded_evidence; no calibrated probability estimate')))
    return rows


def executed_prefix(root):
    rows = []
    for path in sorted(Path(root).rglob('skill_result.json')):
        if 'initial_scene' in path.relative_to(root).parts:
            continue
        try:
            report = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        for stage in report.get('stages', []):
            execution = stage.get('execution') or {}
            rows.append(dict(phase_id=stage.get('phase_id') or stage.get('name'),
                status=stage.get('status'), execution_status=execution.get('status', 'not_recorded'),
                execution_success=execution.get('success'),
                report_ref=str(path.relative_to(root))))
    return rows


def print_failure_evidence(evidence):
    import math
    summary = evidence.get('summary') or {}
    print(f"[failure] phase={evidence['phase_id']} execution={evidence['execution_status']} evidence={evidence['evidence_strength']}", flush=True)
    print(f"[failure] {summary.get('conclusion', '详细原因尚未记录')}", flush=True)
    for fact in summary.get('diagnostic_facts', ()):
        print('[fact] '+str(fact), flush=True)
    if summary.get('collection_status'):
        print('[evidence_status] collection='+str(summary['collection_status'])+
              ' strength='+str(summary.get('evidence_strength'))+
              ' absolute_unreachability_proven='+str(summary.get('absolute_unreachability_proven')), flush=True)
    position = summary.get('best_position_error_m')
    rotation = summary.get('best_rotation_error_rad')
    tolerance = summary.get('position_tolerance_m')
    print(f"[ik] selected_seed={summary.get('selected_seed_index')} success={summary.get('ik_success_count')}/{summary.get('ik_seed_count')} "
          f"FK_position_mm={None if position is None else round(position*1000,3)} limit_mm={None if tolerance is None else tolerance*1000} "
          f"FK_rotation_deg={None if rotation is None else round(math.degrees(rotation),3)} limit_rad={summary.get('rotation_tolerance_rad')}", flush=True)
    print(f"[collision] scope={summary.get('collision_evidence_source')} scene={summary.get('scene_collision')} "
          f"self={summary.get('self_collision')} joint_limit={summary.get('joint_limit_violation')}", flush=True)
    minimum = summary.get('minimum_position_error_m')
    delta = summary.get('translation_delta_world_m')
    print(f"[ik] minimum_position_mm={None if minimum is None else round(minimum*1000,3)} "
          f"selected_delta_xyz_mm={None if delta is None else [round(v*1000,3) for v in delta]}",flush=True)
    reach = (evidence.get('target_kinematics') or {}).get('reach_envelope')
    if reach:
        print(f"[kinematics] shoulder_wrist_required_mm={reach['required_shoulder_wrist_m']*1000:.3f} "
              f"max_mm={reach['max_shoulder_wrist_m']*1000:.3f} exact_excess_mm={reach['exact_target_excess_m']*1000:.3f} "
              f"tolerance_margin_m={reach.get('tolerance_envelope_margin_m')}; 必要界通过不能证明可解", flush=True)
    kinematics = evidence.get('target_kinematics') or {}
    for label in ('start','selected_failed_candidate'):
        state = kinematics.get(label)
        if state:
            print(f"[kinematics] configuration={label} Jacobian_condition_m_rad={state.get('jacobian_condition_number')} "
                  f"joint_limit_margins_rad={state.get('joint_limit_margin_rad')}",flush=True)
    for item in evidence.get('diagnostic_notes', []):
        print('[diagnostic] '+item, flush=True)
    for item in evidence.get('missing_evidence', []):
        print('[unknown] '+item, flush=True)
    print(f"[evidence] result={evidence['result_ref']} plan={evidence.get('plan_ref')}", flush=True)
