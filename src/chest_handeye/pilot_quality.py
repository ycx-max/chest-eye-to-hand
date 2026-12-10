"""Separate provisional eight-pose fit; formal minimum and validation stay unchanged."""
import copy
import cv2
import numpy as np
from .geometry import paired,excitation,fit,metrics,check_transform,invert,rotation_angle_deg
from .recipe import project,OBJECTS

def solve_pilot(robot_poses,board_poses):
    robots,boards=paired(robot_poses,board_poses)
    if len(robots)!=8:raise ValueError('pilot10必须恰好使用8个训练姿态')
    coverage=excitation(robots)
    X,Y=fit(robots,boards,cv2.CALIB_HAND_EYE_PARK)
    leave_one_out=[]
    for omit in range(8):
        a=[x for i,x in enumerate(robots) if i!=omit];c=[x for i,x in enumerate(boards) if i!=omit]
        try:
            excitation(a);x,y=fit(a,c,cv2.CALIB_HAND_EYE_PARK)
            leave_one_out.append({'omitted_index':omit+1,'camera_difference_mm':float(np.linalg.norm(x[:3,3]-X[:3,3])*1000),
              'camera_difference_deg':rotation_angle_deg(X[:3,:3].T@x[:3,:3]),
              'omitted_residual':metrics([robots[omit]],[boards[omit]],x,y)})
        except Exception as e:leave_one_out.append({'omitted_index':omit+1,'error':str(e)})
    return {'mode':'eye_to_hand','method':'PARK','profile':'pilot10','provisional':True,
       'T_reference_camera':X.tolist(),'T_ee_board':Y.tolist(),'training':metrics(robots,boards,X,Y),
       'excitation':coverage,'leave_one_out':leave_one_out,'units':'metres',
       'physical_accuracy_verified':False,'production_ready':False,'validation':None}

def validation_report(samples,result,camera,pilot):
    X=check_transform(result['T_reference_camera']);Y=check_transform(result['T_ee_board'])
    robots=[x['T_reference_ee'] for x in samples];boards=[x['observation']['T_camera_board'] for x in samples]
    robots,boards=paired(robots,boards)
    report=metrics(robots,boards,X,Y)
    pixels=[]
    for sample,A in zip(samples,robots):
        prediction=invert(X)@A@Y
        measured=np.asarray(sample['observation']['points_px'])
        predicted=project(prediction,camera,OBJECTS)
        error=np.linalg.norm(measured-predicted,axis=1)
        pixels.append({'index':sample['index'],'predicted_corner_rms_px':float(np.sqrt(np.mean(error**2))),
                       'predicted_corner_max_px':float(max(error))})
    report['predicted_corner_errors']=pixels
    enough=len(samples)>=(2 if pilot else 10)
    meets=bool(enough and report['translation_rms_mm']<2 and report['rotation_rms_deg']<.5)
    report.update(criteria={'minimum_samples':2 if pilot else 10,'translation_rms_mm':2.,'rotation_rms_deg':.5},
       consistency_thresholds_met=meets,passed=(meets if not pilot else False),
       scope='two_local_heldout_poses_only' if pilot else 'ten_independent_heldout_poses',
       note='仅为初步局部验证，不能据两个验证点宣称正式标定精度' if pilot else '独立位姿一致性验证，不等于外部测量的绝对定位精度')
    return report
