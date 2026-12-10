"""Deterministic relative-board recipes and bounded planning. No ROS or actuation."""
import itertools
import math
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .geometry import check_transform, invert, rotation_angle_deg, excitation

BOARD_CENTER = np.array([.05,.035,0.])
PLATE = np.array([[-.025,-.04,0],[.125,-.04,0],[.125,.11,0],[-.025,.11,0]])
OBJECTS = np.array([[x*.01,y*.01,0.] for y in range(8) for x in range(11)])

def template(count):
    if count not in (10,40):
        raise ValueError('Only pilot10 and full40 are defined')
    result=[]
    def add(rot,shift,split):
        result.append({'id':len(result)+1,'rotation_vector_deg':list(rot),
                       'center_offset_camera_m':list(shift),'split':split})
    add([0,0,0],[0,0,0],'train')
    angle=9 if count==10 else 16
    for axis in range(3):
        for sign in (1,-1):
            rot=[0.,0.,0.];rot[axis]=sign*angle
            add(rot,[0,0,0],'train')
    if count==10:
        add([6,6,-4],[.008,0,.004],'train')
        add([5,-6,4],[-.012,.006,.004],'validation')
        add([-5,4,-6],[.010,-.008,-.004],'validation')
    else:
        for k in range(23):
            z=1-2*(k+.5)/23
            phi=k*math.pi*(3-math.sqrt(5))
            direction=np.array([math.sqrt(1-z*z)*math.cos(phi),math.sqrt(1-z*z)*math.sin(phi),z])
            add((direction*(12+3*(k%3))).tolist(),
                [.018*math.sin(k*1.7),.014*math.cos(k*1.3),.008*((k%3)-1)],'train')
        for k in range(10):
            phi=(k+.5)*2*math.pi/10
            add([11*math.cos(phi),11*math.sin(phi),7*((k%2)*2-1)],
                [.014*math.cos(phi+.4),.012*math.sin(phi+.4),.006*((k%3)-1)],'validation')
    return result

def board_target(anchor, entry):
    anchor=check_transform(anchor)
    rot=Rotation.from_rotvec(np.deg2rad(entry['rotation_vector_deg'])).as_matrix()@anchor[:3,:3]
    center=anchor[:3,:3]@BOARD_CENTER+anchor[:3,3]+np.asarray(entry['center_offset_camera_m'])
    target=np.eye(4);target[:3,:3]=rot;target[:3,3]=center-rot@BOARD_CENTER
    return target

def project(T, camera, points=OBJECTS):
    T=check_transform(T)
    if np.any((points@T[:3,:3].T+T[:3,3])[:,2]<=.10):
        raise ValueError('Target too near/behind camera')
    return cv2.projectPoints(points,cv2.Rodrigues(T[:3,:3])[0],T[:3,3],
        np.asarray(camera['k'],dtype=float).reshape(3,3),np.asarray(camera['d'],dtype=float))[0].reshape(-1,2)

def check_visibility(T,camera):
    pixels=project(T,camera,PLATE)
    if (pixels.min(axis=0)<[12,12]).any() or (pixels.max(axis=0)>[camera['width']-12,camera['height']-12]).any():
        raise ValueError('Entire plate would leave protected image region')
    grid=project(T,camera).reshape(8,11,2)
    spacing=min(np.linalg.norm(np.diff(grid,axis=0),axis=2).min(),np.linalg.norm(np.diff(grid,axis=1),axis=2).min())
    if spacing<7:
        raise ValueError('Projected checkerboard cells too small')
    return {'minimum_square_px':float(spacing),'plate_min_px':pixels.min(axis=0).tolist(),'plate_max_px':pixels.max(axis=0).tolist()}

def assembly_boxes(T_ee_board, photo, padding=.015):
    T_ee_board=check_transform(T_ee_board)
    boxes=[]
    for name,rec in photo['measurements'].items():
        plane=rec['checkerboard_frame'];lo=np.asarray(plane['min_mm'])/1000;hi=np.asarray(plane['max_mm'])/1000
        center=np.r_[(lo+hi)/2,.035]
        T=T_ee_board.copy();T[:3,3]=(T_ee_board@np.r_[center,1])[:3]
        boxes.append({'name':name,'size_m':np.r_[hi-lo+2*padding,.07+2*padding].tolist(),
          'center_m':T[:3,3].tolist(),'rpy_rad':Rotation.from_matrix(T[:3,:3]).as_euler('xyz').tolist()})
    return boxes

def box_corners(boxes):
    values=[]
    for b in boxes:
        R=Rotation.from_euler('xyz',b['rpy_rad']).as_matrix();c=np.asarray(b['center_m']);h=np.asarray(b['size_m'])/2
        values.extend(c+R@(np.asarray(sign)*h) for sign in itertools.product([-1,1],repeat=3))
    return np.c_[values,np.ones(len(values))].T

def solve_ik(model,positions,names,reference,target,seed,validator=None):
    lower,upper,_=model.bounds(names,.03)
    seed=np.asarray(seed,float)
    def pose(q):
        p=dict(positions);p.update(zip(names,q))
        return model.pose(p,'left_arm_ee',reference)
    def residual(q,preferred):
        T=pose(q)
        return np.r_[80*(T[:3,3]-target[:3,3]),
            4*Rotation.from_matrix(target[:3,:3].T@T[:3,:3]).as_rotvec(),.006*(q-preferred)]
    starts=[seed]
    for amount in (.15,.30,.45):
        inward=seed.copy();inward[5]-=amount;starts.append(inward)
    rng=np.random.default_rng(20261210)
    starts.extend(seed+rng.uniform(-.12,.12,len(seed)) for _ in range(3))
    best=None
    for initial in starts:
        solved=least_squares(lambda q:residual(q,initial),np.clip(initial,lower+1e-5,upper-1e-5),
            bounds=(lower+1e-6,upper-1e-6),max_nfev=150,xtol=1e-9,ftol=1e-9,gtol=1e-9)
        T=pose(solved.x);dt=float(np.linalg.norm(T[:3,3]-target[:3,3]));dr=rotation_angle_deg(T[:3,:3].T@target[:3,:3])
        if dt<.0004 and dr<.15:
            if validator is not None:
                try:validator(solved.x)
                except ValueError:continue
            value=float(np.linalg.norm(solved.x-seed))
            if best is None or value<best[0]:best=(value,solved.x,dt,dr)
            break
    if best is None:raise ValueError('IK cannot reach target inside joint margins')
    return best[1],{'translation_error_m':best[2],'rotation_error_deg':best[3]}

def plan_path(model,scene,positions,names,reference,start,goal,T_ref_camera,T_ee_board,camera,anchor_tool,max_envelope=.08):
    start,goal=np.asarray(start),np.asarray(goal)
    lower,upper,_=model.bounds(names,.03)
    if np.any(goal<lower) or np.any(goal>upper):raise ValueError('Goal outside joint margins')
    P=box_corners(scene.assembly_config['tool']['boxes_ee'])
    invC=invert(T_ref_camera)
    def pose(q):
        p=dict(positions);p.update(zip(names,q))
        return p,model.pose(p,'left_arm_ee',reference)
    tests=max(1,int(math.ceil(max(abs(goal-start))/.004)))
    minimum_square=1e9
    for f in np.linspace(0,1,tests+1):
        p,T=pose(start+f*(goal-start))
        scene.check(p)
        vis=check_visibility(invC@T@T_ee_board,camera);minimum_square=min(minimum_square,vis['minimum_square_px'])
        if max(np.linalg.norm((T@P)[:3].T-anchor_tool,axis=1))>max_envelope:
            raise ValueError('Target leaves the bounded region around the central posture')
    count=max(1,int(math.ceil(max(abs(goal-start))/np.deg2rad(4))),
              int(math.ceil(sum(abs(goal-start))/np.deg2rad(8))))
    for _ in range(8):
        waypoints=[start+i/count*(goal-start) for i in range(count+1)]
        worst_sweep=worst_angle=0.
        for qa,qb in zip(waypoints[:-1],waypoints[1:]):
            _,Ta=pose(qa);_,Tb=pose(qb)
            worst_sweep=max(worst_sweep,float(max(np.linalg.norm((Tb@P)[:3].T-(Ta@P)[:3].T,axis=1))))
            worst_angle=max(worst_angle,rotation_angle_deg(Ta[:3,:3].T@Tb[:3,:3]))
        if worst_sweep<=.029 and worst_angle<=4.9:break
        count*=2
    else:raise ValueError('Cannot bound substeps')
    if count>150:raise ValueError('Too many substeps')
    return [q.tolist() for q in waypoints[1:]],{'path_samples':tests+1,'substeps':count,
          'maximum_tool_sweep_per_substep_m':worst_sweep,'maximum_rotation_per_substep_deg':worst_angle,
          'minimum_projected_square_px':minimum_square}
