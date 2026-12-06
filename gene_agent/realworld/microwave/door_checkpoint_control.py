"""离散门角反馈：中点调整输出，末点交接偏差，不以名义角度误差拒绝流程。"""
import math
from gene_agent.skills.contracts import CheckResult


def angle_deviation(actual_rad, nominal_rad):
    actual, nominal = float(actual_rad), float(nominal_rad)
    if not math.isfinite(actual) or not math.isfinite(nominal):
        raise ValueError("门角反馈需要有限的实测角与名义角")
    error = actual - nominal
    return {"actual_rad": actual, "nominal_target_rad": nominal,
        "signed_error_rad": error, "overshoot_rad": max(0., error),
        "undershoot_rad": max(0., -error), "actual_deg": math.degrees(actual),
        "nominal_target_deg": math.degrees(nominal), "signed_error_deg": math.degrees(error),
        "overshoot_deg": math.degrees(max(0., error)),
        "undershoot_deg": math.degrees(max(0., -error)), "predicted": False}


def remaining_push_command(before_rad, checkpoint_rad, actual_rad, final_rad):
    feedback = angle_deviation(actual_rad, checkpoint_rad)
    before, final = float(before_rad), float(final_rad)
    if not math.isfinite(before) or not math.isfinite(final):
        raise ValueError("门角反馈的起点和最终参考角必须有限")
    commanded = checkpoint_rad - before
    observed = actual_rad - before
    response = max(0., observed / commanded) if commanded > 1e-9 else 1.
    # 推过头时降低输出增益；推少时按实际剩余角补足，不激进放大增益。
    output_gain = 1. / max(1., response)
    remaining = max(0., final - actual_rad)
    output = output_gain * remaining
    return {**feedback, "before_rad": before, "final_reference_rad": final,
        "first_command_delta_rad": commanded, "first_observed_delta_rad": observed,
        "response_gain": response, "output_gain": output_gain,
        "remaining_error_rad": remaining, "command_delta_rad": output,
        "command_target_rad": actual_rad + output,
        "action": "continue_with_adjusted_push" if output > 1e-9 else "handoff_without_more_push"}


def measured_angle_handoff(scene, *, nominal_rad, tolerance_rad, predicted=False):
    source = scene["provenance"]
    if predicted:
        return CheckResult("unknown", "observed_door_angle", {"predicted": True},
                           "缺少实测门角，不能交接预测状态")
    evidence = angle_deviation(source["door_angle_rad"], nominal_rad)
    evidence.update(completion_semantics="measured_angle_handoff",
        nominal_tolerance_rad=float(tolerance_rad),
        within_nominal_tolerance=abs(evidence["signed_error_rad"]) <= tolerance_rad,
        source_frame_number=source.get("source_frame_number"),
        collision_snapshot_sha256=scene["snapshot"]["snapshot_sha256"])
    return CheckResult("pass", "observed_door_angle", evidence,
        "推门实测状态已交接；开度偏差供后续使用，不作为流程终止条件")
