import dataclasses,hashlib,json,os,time
from pathlib import Path
import cv2
import numpy as np
def default(v):
    if dataclasses.is_dataclass(v):return dataclasses.asdict(v)
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)
def dumps(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,default=default,indent=2)
def digest(v):return hashlib.sha256(dumps(v).encode()).hexdigest()
def atomic(path,v):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",encoding="utf-8") as f:f.write(dumps(v));f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
class Session:
    def __init__(self,root,robot,arm,config,mode=None,variant=None):
        base=Path(root)/robot
        if mode is not None:base=base/mode
        base=base/arm
        if variant is not None:base=base/variant
        self.path=base/(time.strftime("%Y%m%d_%H%M%S")+"_"+str(time.time_ns()%1000000000))
        self.path.mkdir(parents=True,exist_ok=False);self.config_hash=digest(config)
        atomic(self.path/"session.json",{"schema":2,"robot":robot,"arm":arm,"calibration_mode":mode,"config":config,"config_sha256":self.config_hash})
        from .result_paths import centralize_results
        centralize_results(self.path, root)
    def event(self,kind,**data):
        line=json.dumps({"time":time.time(),"kind":kind,**data},ensure_ascii=False,allow_nan=False,default=default)
        with (self.path/"events.jsonl").open("a") as f:f.write(line+"\n");f.flush()
    def save_sample(self,split,index,record,image):
        folder=self.path/"samples"/split;folder.mkdir(parents=True,exist_ok=True);stem=f"{index:03d}";p=folder/(stem+".json")
        if p.exists():raise ValueError("样本编号重复")
        tmp=folder/(stem+".tmp.png")
        if not cv2.imwrite(str(tmp),image):raise IOError("图像保存失败")
        os.replace(tmp,folder/(stem+".png"))
        record={**record,"image_sha256":hashlib.sha256((folder/(stem+".png")).read_bytes()).hexdigest(),"split":split,"index":index,"config_sha256":self.config_hash,"image":str((folder/(stem+".png")).relative_to(self.path))}
        atomic(p,record);return record
    def progress(self,**state):atomic(self.path/"progress.json",state)
    def trajectory(self,index,traj,check):atomic(self.path/"trajectories"/f"{index:04d}.json",{"trajectory":traj,"validation":check})
def read_samples(path):
    root=Path(path);meta=json.loads((root/"session.json").read_text());samples=[]
    for p in sorted((root/"samples").glob("*/*.json")):
        s=json.loads(p.read_text());image=(root/s["image"]).resolve()
        if not image.is_relative_to(root.resolve()) or not image.is_file():raise ValueError("样本图像缺失或路径非法")
        if s["config_sha256"]!=meta["config_sha256"]:raise ValueError("样本配置不匹配")
        if s["split"]!=p.parent.name or s["split"] not in ("train","validation"):raise ValueError("样本用途不一致")
        if s.get("image_sha256")!=hashlib.sha256(image.read_bytes()).hexdigest():raise ValueError("样本图像内容被修改")
        samples.append(s)
    return meta,samples
