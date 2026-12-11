"""Held-out consistency metrics; errors are reported without acceptance thresholds."""
import numpy as np
from ..math3d import inverse, distance

ACCEPTANCE_CRITERIA = {"policy": "report_only", "minimum_validation_samples": 10}

def validation_complete(stats, minimum=10):
    """Completion is a sample/finite-data check, not an accuracy verdict."""
    if not stats or stats.get("count", 0) < minimum:
        return False
    try:
        values = [float(stats[key]) for key in ("translation_rms_mm", "rotation_rms_deg")]
    except (KeyError, TypeError, ValueError):
        return False
    return bool(np.isfinite(values).all() and min(values) >= 0)

def summarize(stats, minimum=10):
    summary = dict(stats or {"count": 0})
    summary.update(policy="report_only", passed=None,
                   complete=validation_complete(summary, minimum))
    return summary

def attach_validation(result, stats, training_complete=True):
    """Clear archived pass/fail fields when a frozen result is reused."""
    result.update(validation=stats, acceptance_criteria=dict(ACCEPTANCE_CRITERIA),
                  held_out_consistency_passed=None, validation_policy="report_only",
                  calibration_complete=bool(training_complete and stats["complete"]),
                  status="METRICS_REPORTED" if training_complete and stats["complete"] else "INCOMPLETE")
    return result

def metrics_text(result):
    parts = []
    for label, stats in (("训练", result.get("training")), ("验证", result.get("validation"))):
        if stats and stats.get("translation_rms_mm") is not None:
            parts.append(f"{label} {stats['count']} 组：位置 RMS {stats['translation_rms_mm']:.3f} mm，角度 RMS {stats['rotation_rms_deg']:.3f}°")
        else:
            parts.append(f"{label}暂无 RMS")
    return "；".join(parts) + "；仅报告误差，不作精度验收判定。"

def evaluate(samples, result, criteria=None):
    # Historical translation/rotation thresholds in archived configs are ignored.
    minimum = (criteria or ACCEPTANCE_CRITERIA).get("minimum_validation_samples", 10)
    mode = result.get("mode", "eye_to_hand")
    if mode == "eye_in_hand":
        x = np.array(result["T_ee_camera"]); y = np.array(result["T_reference_board"])
        errors = [distance(np.array(s["T_reference_ee"]) @ x @ np.array(s["board"]["T_camera_board"]), y) for s in samples]
    elif mode == "eye_to_hand":
        x = np.array(result["T_reference_camera"]); y = np.array(result["T_ee_board"])
        errors = [distance(inverse(np.array(s["T_reference_ee"])) @ x @ np.array(s["board"]["T_camera_board"]), y) for s in samples]
    else:
        raise ValueError("验证结果包含未知模式")
    if not errors:
        return summarize(None, minimum)
    a = np.array(errors)
    if not np.isfinite(a).all():
        raise ValueError("验证误差包含非有限数值")
    stats = {"count": len(a),
             "translation_rms_mm": float(np.sqrt(np.mean(a[:, 0]**2))*1000),
             "translation_max_mm": float(a[:, 0].max()*1000),
             "rotation_rms_deg": float(np.sqrt(np.mean(a[:, 1]**2))),
             "rotation_max_deg": float(a[:, 1].max()),
             "errors": [{"translation_mm": float(e[0]*1000), "rotation_deg": float(e[1])} for e in errors]}
    return summarize(stats, minimum)
