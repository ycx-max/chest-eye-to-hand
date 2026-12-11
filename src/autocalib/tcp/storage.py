import html
import json
from pathlib import Path
import yaml
from ..storage import Session, atomic, dumps, digest
from .solver import solve

def write_result(session, result):
    out = session.path / "results"
    out.mkdir(exist_ok=True)
    atomic(out / "tcp.json", result)
    target = out / "tcp.yaml"
    temp = target.with_suffix(".tmp")
    temp.write_text(yaml.safe_dump(json.loads(dumps(result)), allow_unicode=True, sort_keys=False))
    temp.replace(target)
    (out / "report.html").write_text("<meta charset='utf-8'><title>TCP位置标定</title><h1>TCP位置标定</h1><pre>"
                                   + html.escape(dumps(result)) + "</pre>")

def solve_session(path):
    p = Path(path)
    meta = json.loads((p/"session.json").read_text())
    if meta.get("calibration_mode") != "tcp":
        raise ValueError("不是TCP会话")
    if digest(meta["config"])!=meta["config_sha256"]:
        raise ValueError("TCP会话配置被修改")
    observation=json.loads((p/"observation.json").read_text())
    record=observation["record"]
    image=(p/record["image"]).resolve()
    import hashlib
    if not image.is_relative_to(p.resolve()) or hashlib.sha256(image.read_bytes()).hexdigest()!=record["image_sha256"]:
        raise ValueError("视觉记录图像被修改或缺失")
    records = [json.loads(f.read_text()) for f in sorted((p/"grasps").glob("*.json"))]
    for r in records:
        if r["observation_sha256"]!=digest(observation) or r["handeye_sha256"]!=meta["config"]["tcp_identity"]["handeye"]["sha256"]:
            raise ValueError("抓取记录与视觉/手眼版本不匹配")
        if r["target_reference_m"]!=observation["targets_reference_m"][r["probe_id"]]:
            raise ValueError("抓取目标与锁定的视觉位置不一致")
    result = solve(records, [x["id"] for x in meta["config"]["fixture"]["probes"]])
    result.update(meta["config"]["tcp_identity"])
    write_result(type("SavedSession", (), {"path": p})(), result)
    return result
