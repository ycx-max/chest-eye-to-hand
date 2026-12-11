"""Position-only TCP fitting. All targets use measured, paired robot poses."""
import numpy as np
from ..calibration.solver import validate_transform
from ..math3d import inverse

def reference_points(T_reference_ee, T_ee_camera, T_camera_board, points):
    transform = validate_transform(T_reference_ee) @ validate_transform(T_ee_camera) @ validate_transform(T_camera_board)
    return {name: (transform @ np.r_[point, 1])[:3].tolist() for name, point in points.items()}

def solve(records, probe_ids):
    samples = [x for x in records if not x.get("excluded", False)]
    if len(samples) < 3 or set(x["probe_id"] for x in samples) != set(probe_ids):
        raise ValueError("至少记录三个探针各一次；建议每点重复三次")
    offsets = []
    for s in samples:
        p = np.asarray(s["target_reference_m"], float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("抓取目标坐标无效")
        offsets.append((inverse(validate_transform(s["T_reference_flange"])) @ np.r_[p, 1])[:3])
    xyz = np.array(offsets)
    center = xyz.mean(axis=0)
    errors = np.linalg.norm(xyz-center, axis=1)*1000
    widths=[float(s["gripper"]["width"])*1000 for s in samples if "gripper" in s]
    width_range=[min(widths),max(widths)] if widths else None
    return {"gripper_width_range_mm":width_range, "kind": "tcp_position", "translation_m": center.tolist(),
            "translation_mm": (center*1000).tolist(), "orientation_calibrated": False,
            "count": len(samples), "rms_mm": float(np.sqrt(np.mean(errors**2))),
            "max_mm": float(errors.max()), "axis_std_mm": (xyz.std(axis=0, ddof=1)*1000).tolist(),
            "per_probe_count": {p: sum(s["probe_id"] == p for s in samples) for p in probe_ids},
            "samples": [{"index": s["index"], "probe_id": s["probe_id"],
                         "offset_mm": (v*1000).tolist(), "deviation_mm": float(e)}
                        for s, v, e in zip(samples, xyz, errors)],
            "status": "POSITION_ESTIMATE", "note": "离散程度衡量采样一致性，不是独立绝对精度；未标定工具方向。"}
