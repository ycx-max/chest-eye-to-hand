"""Completed results restricted to this robot, arm, mode and camera."""
import json,re
from pathlib import Path
import yaml
from ..storage import digest

class ResultsCatalog:
    def __init__(self,root,cfg,arm):
        self.root=Path(root).resolve()
        self.cfg,self.arm=cfg,arm
        self.base=self.root/cfg["id"]/"eye_to_hand"/arm

    def read(self,identity):
        if not isinstance(identity,str) or not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9]+",identity):
            raise ValueError("会话编号无效")
        folder=self.base/identity
        def safe(relative):
            p=folder/relative
            if relative.startswith("results/") and (folder/"results").is_symlink():
                expected = self.root.parent/"results"/identity/Path(relative).relative_to("results")
                if self.root.name != "sessions" or expected.resolve() != expected or p.resolve() != expected:
                    raise ValueError("结果路径无效")
                return p
            if not p.resolve().is_relative_to(self.root) or p.resolve()!=p.absolute():
                raise ValueError("结果路径无效")
            return p
        meta=json.loads(safe("session.json").read_text())
        cfg=meta["config"];a=self.cfg["arms"][self.arm]
        frames={"reference":a["reference_frame"],"ee":a["end_effector_frame"],"camera":self.cfg["camera"]["frame"]}
        if (meta["robot"]!=self.cfg["id"] or meta["arm"]!=self.arm or meta["calibration_mode"]!="eye_to_hand"
            or cfg["camera"]["frame"]!=frames["camera"] or digest(cfg)!=meta["config_sha256"]):
            raise ValueError("结果不属于当前机器人/机械臂/相机")
        result=json.loads(safe("results/handeye.json").read_text())
        if not result.get("calibration_complete") or result.get("mode")!="eye_to_hand" or result.get("frames")!=frames:
            raise ValueError("该会话尚未完成独立验证")
        train=[]
        for split,key in (("train","training_samples"),("validation","validation_samples")):
            count=cfg["calibration"][key]
            if count<(12 if split=="train" else 10):raise ValueError("样本目标不足")
            files=sorted((folder/"samples"/split).glob("*.json"))
            records=[json.loads(safe(str(f.relative_to(folder))).read_text()) for f in files]
            if [r["index"] for r in records]!=list(range(1,count+1)):
                raise ValueError("实际样本编号不完整")
            if any(r["split"]!=split or r["config_sha256"]!=meta["config_sha256"] for r in records):
                raise ValueError("样本归属不一致")
            if result["training" if split=="train" else "validation"]["count"]!=count:
                raise ValueError("报告样本数量不一致")
            if split=="train":train=records
        frozen=json.loads(safe("results/frozen_training.json").read_text())
        if digest(train)!=frozen["training_samples_sha256"]:raise ValueError("训练数据摘要不一致")
        for k in ("T_reference_camera","T_ee_board","method","training_samples_sha256"):
            if frozen[k]!=result[k]:raise ValueError("结果与冻结训练不一致")
        raw=safe("results/handeye.yaml").read_bytes()
        if yaml.safe_load(raw)!=result:raise ValueError("结果文件正在更新，请稍后重试")
        return {"id":identity,"filename":f"eye_to_hand_{self.cfg['id']}_{self.arm}_{identity}.yaml",
                "result":{k:result.get(k) for k in ("calibration_complete","method","frames","training","validation","T_reference_camera","T_ee_board","warning")}},raw

    def list(self):
        items=[]
        for path in sorted(self.base.glob("*"),reverse=True):
            if len(items)>=20:break
            try:item,_=self.read(path.name);items.append(item)
            except (ValueError,OSError,KeyError,TypeError,yaml.YAMLError):continue
        return items
