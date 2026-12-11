import html
import json
from pathlib import Path

import yaml
import numpy as np
import cv2

from .storage import atomic, dumps, read_samples, digest
from .calibration.solver import compute, validate_transform
from .calibration.validation import evaluate, attach_validation, metrics_text
from .vision.board import Board

def write_report(session, result):
    out = Path(session) / "results"
    out.mkdir(parents=True, exist_ok=True)
    atomic(out / "handeye.json", result)
    temp = out / "handeye.yaml.tmp"
    temp.write_text(yaml.safe_dump(json.loads(dumps(result)), allow_unicode=True, sort_keys=False), encoding="utf-8")
    temp.replace(out / "handeye.yaml")
    status = "已完成" if result.get("calibration_complete") else "采集未完成"
    mode = result.get("mode", "eye_to_hand")
    if mode == "eye_in_hand":
        title = "眼在手上"
        description = "T_ee_camera：腕部相机光学坐标 → 当前侧 URDF 机械臂末端坐标；平移单位米。"
    else:
        title = "眼在手外"
        description = "T_reference_camera：相机光学坐标 → 参考坐标；平移单位米。"
    text = "<meta charset='utf-8'><title>自动手眼标定报告</title><style>body{max-width:1000px;margin:40px auto;font:18px sans-serif}pre{white-space:pre-wrap}</style>"
    text += f"<h1>{title} · {status}</h1><p>{description}</p><p>{html.escape(metrics_text(result))}</p>"
    text += "<p>此结果衡量板位姿一致性；实际抓取精度需另行验证。未自动发布 TF 或修改机器人配置。</p><pre>" + html.escape(dumps(result)) + "</pre>"
    (out / "report.html").write_text(text, encoding="utf-8")
    print(metrics_text(result), flush=True)

def solve_session(path):
    meta, samples = read_samples(path)
    cfg = meta["config"]
    mode = cfg["calibration"].get("mode", "eye_to_hand")
    if mode not in ("eye_in_hand", "eye_to_hand"):
        raise ValueError("会话模式无效")
    if not samples:
        raise ValueError("本轮没有已提交样本")
    train = [s for s in samples if s["split"] == "train"]
    val = [s for s in samples if s["split"] == "validation"]
    training_hash = digest(train)
    detector = Board(cfg["board"], cfg["capture"])
    arm = meta["arm"]
    endpoint = cfg["arms"][arm]
    expected_frames = {"reference": endpoint["reference_frame"], "ee": endpoint["end_effector_frame"], "camera": cfg["camera"]["frame"]}
    first_camera = samples[0]["camera"]
    for sample in samples:
        if sample.get("mode", "eye_to_hand") != mode:
            raise ValueError("样本混入了不同标定模式")
        if sample["frames"] != expected_frames or sample["camera"] != first_camera:
            raise ValueError("样本混入了不同坐标系或相机内参")
        validate_transform(sample["T_reference_ee"])
        image = cv2.imread(str(Path(path) / sample["image"]))
        if image is None:
            raise ValueError("图像损坏")
        sample["board"] = detector.estimate(image, sample["camera"])
    frozen = Path(path) / "results" / "frozen_training.json"
    if frozen.exists():
        result = json.loads(frozen.read_text())
        if result.get("mode", "eye_to_hand") != mode:
            raise ValueError("固定训练结果与会话模式不一致")
        if result.get("training_samples_sha256") != training_hash:
            raise ValueError("训练数据与固定结果不一致；拒绝使用旧结果验证")
    else:
        result = compute([np.array(s["T_reference_ee"]) for s in train],
                         [np.array(s["board"]["T_camera_board"]) for s in train], [], [], mode=mode)
        result["frames"] = expected_frames
        result["training_samples_sha256"] = training_hash
        if len(train) == cfg["calibration"]["training_samples"]:
            atomic(frozen, result)
    result["validation"] = evaluate(val, result, cfg["calibration"]["acceptance"])
    attach_validation(result, result["validation"], len(train) == cfg["calibration"]["training_samples"])
    result.update(robot=meta["robot"], arm=arm, camera_intrinsics=first_camera)
    result["board_config"] = dict(cfg["board"])
    result["board_dimensions_measured"] = bool(cfg["board"]["dimensions_measured"])
    write_report(path, result)
    return result
