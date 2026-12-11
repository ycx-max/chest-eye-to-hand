"""Conservative convex-hull collision geometry; sampled paths, no CCD claim."""
from pathlib import Path
import struct
import numpy as np
from scipy.spatial import ConvexHull
from .model import origin
from ..tool_geometry import box_transform

def stl_vertices(path):
    data=Path(path).read_bytes()
    if len(data)>=84 and 84+50*struct.unpack_from("<I",data,80)[0]==len(data):
        record=np.dtype([("normal","<f4",3),("vertices","<f4",(3,3)),("attr","<u2")])
        v=np.frombuffer(data,dtype=record,offset=84)["vertices"].reshape(-1,3).astype(float)
    else:v=np.array([[float(x) for x in l.split()[1:]] for l in data.decode().splitlines() if l.strip().startswith("vertex ")])
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all():raise ValueError("无效STL："+str(path))
    return np.unique(v,axis=0)

class CollisionScene:
    def __init__(self,model,names,config,resolve):
        import fcl
        self.fcl,self.model,self.names=fcl,model,tuple(names)
        self.margin=float(config["clearance_m"]);self.moving=model.moving_links(names);self.entries=[]
        self.mesh_margins={frozenset(x["links"]):float(x["clearance_m"]) for x in config.get("mesh_pair_clearance",[])}
        self.exact={}
        for link,e in model.links.items():
            for c in e.findall("collision"):
                kind=list(c.find("geometry"))[0];tag=kind.tag
                if tag=="mesh":
                    mesh_path=resolve(kind.get("filename"))
                    scale=np.fromstring(kind.get("scale","1 1 1"),sep=" ")
                    v=stl_vertices(mesh_path)*scale
                    if any(link in pair for pair in self.mesh_margins):
                        raw=Path(mesh_path).read_bytes()
                        if len(raw)<84 or 84+50*struct.unpack_from("<I",raw,80)[0]!=len(raw):raise ValueError("精确网格需二进制STL")
                        record=np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")])
                        vertices=np.frombuffer(raw,dtype=record,offset=84)["v"].reshape(-1,3).astype(float)*scale
                        mesh=fcl.BVHModel();mesh.beginModel(len(vertices),len(vertices)//3)
                        mesh.addSubModel(vertices,np.arange(len(vertices)).reshape(-1,3));mesh.endModel()
                        self.exact[len(self.entries)]=fcl.CollisionObject(mesh)
                    hull=ConvexHull(v);faces=hull.simplices.copy()
                    for i,face in enumerate(faces):
                        if np.dot(np.cross(v[face[1]]-v[face[0]],v[face[2]]-v[face[0]]),hull.equations[i,:3])<0:faces[i]=face[::-1]
                    geometry=fcl.Convex(v,len(faces),np.c_[np.full(len(faces),3),faces].astype(np.int32).ravel())
                elif tag=="box":geometry=fcl.Box(*np.fromstring(kind.get("size"),sep=" "))
                elif tag=="sphere":geometry=fcl.Sphere(float(kind.get("radius")))
                elif tag=="cylinder":geometry=fcl.Cylinder(float(kind.get("radius")),float(kind.get("length")))
                else:raise ValueError("不支持碰撞几何："+tag)
                self.entries.append((link,origin(c.find("origin")),fcl.CollisionObject(geometry)))
        if not self.entries:raise ValueError("没有碰撞几何")
        self.exclusions={frozenset(p) for p in config.get("allowed_pairs",[])}
        self.internal_groups=[set(g) for g in config.get("mechanical_contact_groups",[])]
        self.pairs=[]
        for i,(a,_,_) in enumerate(self.entries):
            for j,(b,_,_) in enumerate(self.entries[:i]):
                if a not in self.moving and b not in self.moving:continue
                if not self.exempt(a,b):self.pairs.append((i,j))
        self.board=None
        self.fixed_grasp=None
    def exempt(self,a,b):
        if a==b or frozenset((a,b)) in self.exclusions:return True
        if any(a in g and b in g for g in self.internal_groups):return True
        ca,cb=self.model.rigid_root(a),self.model.rigid_root(b)
        if ca==cb:return True
        for x,y in ((ca,cb),(cb,ca)):
            if x in self.model.by_child and self.model.rigid_root(self.model.by_child[x]["parent"])==y:return True
        return False
    def attach_board(self,tip,T_ee_board,boxes,touch_links):
        if not boxes:raise ValueError("缺少标定板实体包络")
        self.board=(tip,np.asarray(T_ee_board),[],set(touch_links))
        for box in boxes:
            size=np.asarray(box["size_m"],float)
            if size.shape!=(3,) or np.any(size<=0) or not np.isfinite(size).all():raise ValueError("板包络尺寸无效")
            local=box_transform(box)
            self.board[2].append((local,self.fcl.CollisionObject(self.fcl.Box(*size))))
    def clear_board(self):self.board=None
    def check(self,positions):
        if self.board and self.fixed_grasp:self.fixed_grasp.check(positions)
        links=[e[0] for e in self.entries]+([self.board[0]] if self.board else [])
        ts=self.model.transforms(positions,links)
        for i,(link,local,obj) in enumerate(self.entries):
            t=ts[link]@local;tf=self.fcl.Transform(t[:3,:3],t[:3,3]);obj.setTransform(tf)
            if i in self.exact:self.exact[i].setTransform(tf)
        minimum=float("inf");pair=None
        def gap(a,b,label,margin=None):
            nonlocal minimum,pair
            d=float(self.fcl.distance(a,b,self.fcl.DistanceRequest(),self.fcl.DistanceResult()))
            if not np.isfinite(d):raise ValueError("碰撞距离无效")
            if d<minimum:minimum,pair=d,label
            limit=self.margin if margin is None else margin
            if d<0:raise ValueError(f"模型碰撞：{label[0]} ↔ {label[1]}")
            if d<limit:raise ValueError(f"碰撞间隙不足：{label[0]} ↔ {label[1]}，{d*1000:.1f} mm，要求 {limit*1000:.1f} mm")
        for i,j in self.pairs:
            label=(self.entries[i][0],self.entries[j][0]);margin=self.mesh_margins.get(frozenset(label))
            if margin is not None:gap(self.exact[i],self.exact[j],label,margin)
            else:gap(self.entries[i][2],self.entries[j][2],label)
        if self.board:
            tip,mount,boxes,touch=self.board
            for index,(local,obj) in enumerate(boxes):
                t=ts[tip]@mount@local;obj.setTransform(self.fcl.Transform(t[:3,:3],t[:3,3]))
                for link,_,other in self.entries:
                    if self.fixed_grasp and (index,link) in self.fixed_grasp.pairs:continue
                    if link not in touch:gap(obj,other,("标定板/夹持柄",link))
        return {"minimum_clearance_m":minimum if np.isfinite(minimum) else None,"pair":pair}
