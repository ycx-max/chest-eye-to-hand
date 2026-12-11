import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from ..math3d import inverse

def origin(e):
    t=np.eye(4)
    if e is not None:
        t[:3,3]=np.fromstring(e.get("xyz","0 0 0"),sep=" ")
        t[:3,:3]=Rotation.from_euler("xyz",np.fromstring(e.get("rpy","0 0 0"),sep=" ")).as_matrix()
    return t

class URDFModel:
    def __init__(self,xml):
        self.xml=xml;self.tree=ET.fromstring(xml)
        self.links={x.get("name"):x for x in self.tree.findall("link")}
        self.joints={};self.by_child={}
        for x in self.tree.findall("joint"):
            lim,axis,mimic=x.find("limit"),x.find("axis"),x.find("mimic")
            j=dict(name=x.get("name"),kind=x.get("type"),parent=x.find("parent").get("link"),
                child=x.find("child").get("link"),origin=origin(x.find("origin")),
                axis=np.fromstring(axis.get("xyz","1 0 0"),sep=" ") if axis is not None else np.array([1.,0,0]),
                lower=float(lim.get("lower","-inf")) if lim is not None else -np.inf,
                upper=float(lim.get("upper","inf")) if lim is not None else np.inf,
                velocity=float(lim.get("velocity","inf")) if lim is not None else np.inf,
                mimic=None if mimic is None else (mimic.get("joint"),float(mimic.get("multiplier","1")),float(mimic.get("offset","0"))))
            norm=np.linalg.norm(j["axis"])
            if norm==0:raise ValueError("URDF零关节轴")
            j["axis"]/=norm;self.joints[j["name"]]=j;self.by_child[j["child"]]=j
        roots=set(self.links)-set(self.by_child)
        if len(roots)!=1:raise ValueError("URDF必须是单根树")
        self.root=roots.pop()
    def chain(self,link):
        out=[]
        while link!=self.root:
            j=self.by_child[link];out.append(j);link=j["parent"]
            if len(out)>len(self.joints):raise ValueError("URDF环")
        return out[::-1]
    def transforms(self,positions,links):
        cache={self.root:np.eye(4)}
        def val(j):
            if j["mimic"]:
                n,m,b=j["mimic"];return m*val(self.joints[n])+b
            if j["name"] not in positions:raise ValueError("缺少实际反馈："+j["name"])
            v=float(positions[j["name"]])
            if not np.isfinite(v):raise ValueError("反馈含非有限值")
            return v
        def walk(link):
            if link in cache:return cache[link]
            j=self.by_child[link];t=walk(j["parent"])@j["origin"];d=np.eye(4)
            if j["kind"] in ("revolute","continuous"):d[:3,:3]=Rotation.from_rotvec(j["axis"]*val(j)).as_matrix()
            elif j["kind"]=="prismatic":d[:3,3]=j["axis"]*val(j)
            elif j["kind"]!="fixed":raise ValueError("不支持的关节类型")
            cache[link]=t@d;return cache[link]
        for l in links:walk(l)
        return cache
    def fk(self,positions,tip,base=None):
        base=base or self.root;t=self.transforms(positions,[tip,base]);return inverse(t[base])@t[tip]
    def bounds(self,names,margin):
        lo=np.array([self.joints[n]["lower"] for n in names])+margin
        hi=np.array([self.joints[n]["upper"] for n in names])-margin
        if not np.isfinite([lo,hi]).all() or np.any(lo>=hi):raise ValueError("规划需有限关节范围")
        return lo,hi
    def velocity_limits(self,names):
        limits=np.array([self.joints[n]["velocity"] for n in names])
        if not np.isfinite(limits).all() or np.any(limits<=0):raise ValueError("模型缺少有效的关节速度上限")
        return limits
    def moving_links(self,names):
        return {l for l in self.links if any(j["name"] in names for j in self.chain(l))}
    def rigid_root(self,link):
        while link in self.by_child and self.by_child[link]["kind"]=="fixed":link=self.by_child[link]["parent"]
        return link
