"""Current-mount planning. No ROS action is submitted by this module."""
import copy,datetime,hashlib,json,math,pathlib,secrets,time
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from .geometry import invert,rotation_angle_deg,excitation
from .model import Scene
from .recipe import BOARD_CENTER,board_target,box_corners,project,check_visibility,solve_ik,plan_path
from .stable_capture import image_geometry
from .vision import Board
from .workflow import hash_data,write_json
from .config import require_setup,effective_config,geometry_preflight,model_fingerprint,LEFT_NAMES

def moderate_anchor(C,correction_deg=18.):
    C=np.array(C);center=C[:3,:3]@BOARD_CENTER+C[:3,3]
    normal=C[:3,2];view=center/np.linalg.norm(center)
    if normal@view<0:view=-view
    cross=np.cross(normal,view);angle=np.arctan2(np.linalg.norm(cross),np.dot(normal,view))
    R=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-10)*min(np.deg2rad(correction_deg),max(0,angle-np.deg2rad(15)))).as_matrix()
    out=C.copy();out[:3,:3]=R@C[:3,:3];out[:3,3]=center-out[:3,:3]@BOARD_CENTER
    return out

def candidates():
    rows=[]
    # Bias toward reachable yaw directions, retain complementary pitch and roll.
    for split in ('train','validation'):
        rotations=([(x,y,z) for x in (-5.,1.,7.,11.) for y in (-8.,-3.,1.) for z in (-8.,8.)]
                   if split=='train' else [(x,y,z) for x in (-2.,5.,9.) for y in (-6.,-1.) for z in (-4.,4.)])
        for depth in range(3):
            for k,rot in enumerate(rotations):
                phi=k*2.399963229728653+(0 if split=='train' else .71)
                rows.append({'candidate_id':len(rows)+1,'split':split,'depth_layer':depth,
                    'rotation_vector_deg':list(rot),
                    'center_offset_camera_m':[.006*math.sin(phi),.006*math.cos(phi),.014*(depth-1)]})
    return rows

def select_balanced(feasible):
    selected=[]
    for split,count in [('train',30),('validation',10)]:
        pool=[c for c in feasible if c['split']==split]
        counts=[0,0,0]
        for _ in range(count):
            choices=[]
            for c in pool:
                T=np.array(c['T_reference_ee_achieved'])
                if any(np.linalg.norm(T[:3,3]-np.array(s['T_reference_ee_achieved'])[:3,3])<.0045 and
                       rotation_angle_deg(T[:3,:3].T@np.array(s['T_reference_ee_achieved'])[:3,:3])<2.8 for s in selected):continue
                vectors=[Rotation.from_matrix(np.array(s['T_reference_ee_achieved'])[:3,:3].T@T[:3,:3]).as_rotvec()
                         for s in selected if s['split']=='train']
                info=np.eye(3)*1e-4
                for a in vectors:info+=np.dot(a,a)*np.eye(3)-np.outer(a,a)
                score=float(np.linalg.slogdet(info)[1]) if vectors else -c['image_geometry']['tilt_to_center_view_deg']
                choices.append((-counts[c['depth_layer']],score,c))
            if not choices:raise ValueError('可达的中等倾角候选不足：%s 需要 %d'%(split,count))
            _,_,best=max(choices,key=lambda x:(x[0],x[1]));selected.append(best);pool.remove(best);counts[best['depth_layer']]+=1
        if min(counts)<3:raise ValueError('深度层覆盖不足')
    return selected
