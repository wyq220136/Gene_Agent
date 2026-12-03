"""真机阶段的后置条件来源检查；不改变仿真任务的判定。"""

from __future__ import annotations

import math
import time
from typing import Callable, Mapping

import numpy as np

from gene_agent.realworld.scene import observed_joint_state as _observed_start
from gene_agent.tasks.checks import CheckResult, resolve_unknown

# 来源属于执行边界协议。新增后端必须显式声明其现场证据名称，不能靠
# 「未出现在仿真黑名单」推断是真实测量；离线假设备测试也用这些语义名。
_REALWORLD_SUCCESS_SOURCES = frozenset({
    "manual_terminal", "vision", "camera", "observed_door_angle",
    "observed_robot_and_door", "realworld_reobserved_scene",
})


def has_realworld_success_evidence(result: Mapping | None) -> bool:
    """完整现场任务读取子任务报告时，只认可有真实来源的成功证据。"""
    if not isinstance(result, Mapping) or result.get("status") != "pass":
        return False
    source = result.get("source")
    evidence = result.get("evidence") or {}
    if not isinstance(evidence, Mapping):
        return False
    predicted = result.get("predicted", False) or evidence.get("predicted", False)
    return isinstance(source, str) and source in _REALWORLD_SUCCESS_SOURCES and not predicted


def has_accepted_realworld_completion(result: Mapping | None) -> bool:
    if has_realworld_success_evidence(result):
        return True
    if not isinstance(result, Mapping) or result.get("status") != "pass":
        return False
    evidence = result.get("evidence") or {}
    return (result.get("source") == "open_loop_object_state"
            and isinstance(evidence, Mapping)
            and evidence.get("policy") == "affordtoolact_operation_scoped"
            and evidence.get("authorized_open_loop") is True
            and evidence.get("physical_verification") is False
            and evidence.get("sdk_state_observed") is True
            and evidence.get("source_frame_number") is not None
            and bool(evidence.get("collision_snapshot_sha256")))


def bind_check_to_scene(scene: dict, check: CheckResult) -> CheckResult:
    """绑定场景身份并保留原观测帧；不以帧号或帧龄否决。"""
    evidence = dict(check.evidence)
    expected = {
        "collision_snapshot_sha256": scene["snapshot"]["snapshot_sha256"],

    }
    # 检查器可以省略来源字段；如果明确给出来源，就必须与本次观测相同。
    if any(key in evidence and evidence[key] != value
           for key, value in expected.items()):
        raise ValueError("现场检查证据与当前观测帧不一致")
    evidence.setdefault("source_frame_number", scene["provenance"]["source_frame_number"])
    evidence.update(expected)
    return CheckResult(check.status, check.source, evidence, check.reason)


def resolve_realworld_check(
    result: CheckResult, *, ask: Callable[[str], str] | None = None,
    question: str = "本阶段是否达到现场目标？[y/n/?] ",
) -> CheckResult:
    """证据不明时允许人工确认；仿真来源的通过不能充当现场成功。"""
    from gene_agent.feedback.runtime_timing import measure_runtime
    def timed_ask(prompt):
        with measure_runtime("manual_wait", "manual_confirmation"):
            return ask(prompt)
    checked = resolve_unknown(result, ask=None if ask is None else timed_ask, question=question)
    if checked is not result and checked.source == "manual_terminal":
        # 问题和回答由共享检查器保存；时间只属于现场人工确认，
        # 不改变 Viser/MuJoCo 的 CheckResult 输出格式。
        checked = CheckResult(
            checked.status, checked.source,
            {**checked.evidence, "answered_at_unix_ms": int(time.time() * 1000)},
            checked.reason,
        )
    if checked.passed and not has_accepted_realworld_completion(checked.to_dict()):
        raise ValueError("仿真、预测或未声明的证据来源不能作为真机后置条件")
    return checked


__all__ = [
    "bind_check_to_scene", "has_realworld_success_evidence", "has_accepted_realworld_completion",
    "resolve_realworld_check", "execution_handoff_error",
    "check_observed_condition",
]


def execution_handoff_error(
    previous: dict, current: dict, execution: dict, *,
    max_joint_error_rad: float, max_width_error_m: float,
) -> str | None:
    """兼容旧调用签名；真机不再以帧递增或SDK终点二次读取差异拒绝阶段交接。

    后续阶段直接消费当前状态；发令前机器人起点与请求合同仍由runtime处理。
    """
    return None


def check_observed_condition(
    callback: Callable | None, *args, ask_manual: Callable[[str], str] | None,
    question: str,
) -> CheckResult:
    outcome = (CheckResult("unknown", "not_configured", {}, "未配置现场检查")
               if callback is None else callback(*args))
    if not isinstance(outcome, CheckResult):
        raise TypeError("现场子任务检查器必须返回 CheckResult")
    return resolve_realworld_check(outcome, ask=ask_manual, question=question)
