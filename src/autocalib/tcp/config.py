"""Metric fixture geometry and immutable, validated hand-eye input."""
from pathlib import Path
import hashlib
import re
import numpy as np
import yaml
from ..calibration.solver import validate_transform
from ..calibration.validation import validation_complete

def read_yaml(path):
    p = Path(path).resolve()
    value = yaml.safe_load(p.read_text())
    if not isinstance(value, dict):
        raise ValueError("配置必须为 YAML 映射：" + str(p))
    return value

def probe_points(fixture):
    if fixture.get("positions_confirmed") is not True:
        raise ValueError("请填写并确认探针安装坐标、方向和抓取高度：positions_confirmed")
    probes = fixture.get("probes", [])
    if len(probes) != 3:
        raise ValueError("工装需要三个不共线探针")
    points = {}
    for p in probes:
        name = str(p["id"])
        if name in points or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
            raise ValueError("探针编号无效或重复")
        base = np.asarray(p["base_position_mm"], float)
        axis = np.asarray(p["axis_board"], float)
        height = float(p.get("grasp_height_mm", 100.0))
        if base.shape != (3,) or axis.shape != (3,) or not np.isfinite(np.r_[base, axis, height]).all():
            raise ValueError("探针几何必须是有限的三维坐标")
        if not np.isclose(np.linalg.norm(axis), 1, atol=1e-6):
            raise ValueError("axis_board 必须为单位方向向量")
        if height < 0:
            raise ValueError("抓取高度必须是从板面量起的非负距离")
        points[name] = (base + height * axis) / 1000
    xyz = np.array(list(points.values()))
    if np.linalg.norm(np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])) < 1e-6:
        raise ValueError("三个指定抓取点重合、共线或间距过小")
    return points

def load_handeye(path, cfg, arm, camera):
    if not path:
        raise ValueError("请通过 --handeye 指定已采集10组独立验证数据的手眼结果")
    p = Path(path).resolve()
    result = read_yaml(p)
    if result.get("mode") != "eye_in_hand":
        raise ValueError("TCP首版使用腕部相机眼在手上的手眼结果")
    v = result.get("validation", {})
    criteria = cfg["calibration"]["acceptance"]
    if not validation_complete(v, max(10, criteria.get("minimum_validation_samples", 10))):
        raise ValueError("所选手眼结果缺少完整的独立验证数据或有效RMS，不能作为TCP标定输入")
    frames = result.get("frames", {})
    expected = {"reference": cfg["arms"][arm]["reference_frame"],
                "ee": cfg["arms"][arm]["end_effector_frame"], "camera": cfg["camera"]["frame"]}
    if frames != expected:
        raise ValueError("手眼结果与当前侧/相机/参考坐标系不匹配")
    # Legacy reports carry provenance in the adjacent session file.
    meta_path = p.parent.parent / "session.json"
    meta = read_yaml(meta_path) if meta_path.exists() else result
    if meta.get("robot") != cfg["id"] or meta.get("arm") != arm:
        raise ValueError("手眼结果缺少匹配的机器人和机械臂身份")
    intrinsics = result.get("camera_intrinsics")
    if intrinsics is None and meta_path.exists():
        import json
        samples = sorted((meta_path.parent / "samples/train").glob("*.json"))
        if samples:
            intrinsics = json.loads(samples[0].read_text())["camera"]
    if intrinsics != camera:
        raise ValueError("当前相机内参/分辨率与手眼标定不一致")
    x = validate_transform(result["T_ee_camera"])
    return x, {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
               "validation": v, "frames": frames, "camera_intrinsics": intrinsics}

def tool_frame(tool, arm, model, ee):
    if tool.get("frame_confirmed") is not True:
        raise ValueError("请在工具配置确认法兰参考系：frame_confirmed")
    name = tool.get("flange_frames", {}).get(arm)
    if name not in model.links:
        raise ValueError("工具配置缺少有效的本侧 flange_frames 坐标系")
    if model.rigid_root(name) != model.rigid_root(ee):
        raise ValueError("法兰参考系必须与手眼末端坐标系刚性连接")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", str(tool.get("id", ""))):
        raise ValueError("工具 id 仅允许字母、数字、下划线和横线")
    if tool.get("geometry_confirmed") is not True:
        raise ValueError("请确认当前工具碰撞模型：geometry_confirmed")
    return name
