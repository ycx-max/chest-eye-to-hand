import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ..math3d import distance
from ..vision.geometry import board_outline
def visible(pose,camera,board,margin=24):
    corners=board_outline(board)
    p=np.concatenate([a+np.linspace(0,1,9)[:,None]*(b-a) for a,b in zip(corners,np.roll(corners,-1,axis=0))])
    pc=p@pose[:3,:3].T+pose[:3,3]
    if min(pc[:,2])<.15 or max(pc[:,2])>1.2 or abs(pose[2,2])<.45:return False
    px=cv2.projectPoints(p,cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],np.array(camera["k"],dtype=float).reshape(3,3),np.array(camera["d"],dtype=float))[0].reshape(-1,2)
    return bool(np.isfinite(px).all() and np.all(px>margin) and np.all(px<[camera["width"]-margin,camera["height"]-margin]))
def goals(anchor,board,split="train",count=180,*,batch=0,wide=False,rotation_deg=None,translation_m=None):
    if rotation_deg is not None and (not np.isfinite(rotation_deg) or not 2<=rotation_deg<=24):raise ValueError("采样转角范围无效")
    if translation_m is not None and (not np.isfinite(translation_m) or not 0<translation_m<=.045):raise ValueError("采样平移范围无效")
    rng=np.random.default_rng((5801 if split=="train" else 5811)+104729*batch)
    center=board_outline(board).mean(axis=0)
    fixed=anchor[:3,:3]@center+anchor[:3,3]
    for i in range(count):
        angle=rotation_deg if rotation_deg is not None else (12 if split=="train" and i<48 and not wide else 24)
        axis=np.eye(3)[i%3] if i<12 else rng.normal(size=3);axis/=np.linalg.norm(axis)
        r=Rotation.from_rotvec(axis*np.radians((1 if i%2 else -1)*rng.uniform(.65*angle,angle))).as_matrix()@anchor[:3,:3]
        p=np.eye(4);p[:3,:3]=r;span=.020 if split=="train" and i<48 and not wide else .045
        if translation_m is not None:span=translation_m
        p[:3,3]=fixed+rng.uniform(-span,span,3)-r@center;yield p
def ik(model,snapshot,names,tip,reference,goal,lower,upper,seeds,tick=lambda:None):
    def residual(q):
        tick();s=dict(snapshot);s.update(zip(names,q));p=model.fk(s,tip,reference)
        return np.r_[p[:3,3]-goal[:3,3],.20*Rotation.from_matrix(p[:3,:3]@goal[:3,:3].T).as_rotvec()]
    results=[]
    for seed in seeds:
        fit=least_squares(residual,np.clip(seed,lower+1e-7,upper-1e-7),bounds=(lower,upper),max_nfev=60)
        s=dict(snapshot);s.update(zip(names,fit.x));d,a=distance(model.fk(s,tip,reference),goal)
        if d<.001 and a<.4 and not any(np.linalg.norm(fit.x-q)<.02 for q in results):results.append(fit.x)
    return sorted(results,key=lambda q:np.linalg.norm(q-seeds[0]))
