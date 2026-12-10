"""Frozen training and auditable, offline YAML handoff."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from .geometry import solve_hand_eye, check_transform, invert
from .pilot_quality import validation_report
from .workflow import hash_data, write_json

def freeze(samples, frames, profile='fresh_left_stable40_v1'):
    if len(samples)!=30:
        raise ValueError('冻结训练必须恰好30个姿态')
    result=solve_hand_eye([s['T_reference_ee'] for s in samples],
                         [s['observation']['T_camera_board'] for s in samples])
    result.update(frames=copy.deepcopy(frames),training_sha256=hash_data(samples),profile=profile)
    return result

def evaluate_samples(samples, frozen, camera, quality):
    report=validation_report(samples,frozen,camera,False)
    report['criteria']={'minimum_samples':10,**quality}
    report['passed']=bool(len(samples)==10 and report['translation_rms_mm']<quality['translation_rms_mm']
                          and report['rotation_rms_deg']<quality['rotation_rms_deg'])
    report['consistency_thresholds_met']=report['passed']
    return report

def load_session(folder):
    folder=Path(folder).resolve()
    manifest=json.loads((folder/'session.json').read_text())
    if manifest.get('mode')!='eye_to_hand' or manifest.get('arm')!='left':
        raise ValueError('需要独立的左臂眼在手外会话')
    rows={}
    for split in ('train','validation'):
        rows[split]=[]
        for i,p in enumerate(sorted((folder/'samples'/split).glob('*.json')),1):
            record=json.loads(p.read_text())
            if record['index']!=i or record['split']!=split:
                raise ValueError('样本编号/分组不连续')
            image=(folder/record['image']).resolve()
            if not image.is_relative_to(folder) or hashlib.sha256(image.read_bytes()).hexdigest()!=record['image_sha256']:
                raise ValueError('样本原图校验失败')
            check_transform(record['T_reference_ee']);check_transform(record['observation']['T_camera_board'])
            rows[split].append(record)
    frozen=json.loads((folder/'frozen_training.json').read_text())
    if frozen['training_sha256']!=hash_data(rows['train']) or len(rows['train'])!=30:
        raise ValueError('冻结训练集校验失败')
    if frozen['frames']!=manifest['frames']:
        raise ValueError('冻结结果与会话坐标系不一致')
    return manifest,rows,frozen

def evaluate(folder):
    folder=Path(folder)
    manifest,rows,frozen=load_session(folder)
    report=evaluate_samples(rows['validation'],frozen,manifest['camera'],manifest['config']['quality'])
    result={**copy.deepcopy(frozen),'validation':report}
    write_json(folder/'validation.json',report)
    write_json(folder/'result.json',result)
    return result

def export_yaml(folder,destination):
    folder=Path(folder);destination=Path(destination)
    result=evaluate(folder)
    manifest,rows,frozen=load_session(folder)
    X=check_transform(frozen['T_reference_camera']);Y=check_transform(frozen['T_ee_board'])
    def transform(T,source,target):
        return {'source_frame':source,'target_frame':target,'matrix_4x4':T.tolist(),
                'translation_m':T[:3,3].tolist(),'quaternion_xyzw':Rotation.from_matrix(T[:3,:3]).as_quat().tolist()}
    frames=frozen['frames']
    payload={'schema_version':1,'calibration_type':'eye_to_hand','method':frozen['method'],
        'units':{'translation':'metre','quaternion_order':'xyzw'},
        'convention':'column_vectors; p_target = T_target_source @ p_source',
        'camera_to_reference':transform(X,frames['camera'],frames['reference']),
        'reference_to_camera':transform(invert(X),frames['reference'],frames['camera']),
        'board_to_end_effector':transform(Y,'calibration_board',frames['ee']),
        'camera_intrinsics':manifest['camera'],'board':manifest['config']['board'],
        'quality':{'training_pose_count':len(rows['train']),'validation_pose_count':len(rows['validation']),
                   'validation':result['validation'],'physical_accuracy_verified':False},
        'provenance':{'frozen_training_sha256':hashlib.sha256((folder/'frozen_training.json').read_bytes()).hexdigest(),
                      'training_sha256':frozen['training_sha256'],'plan_sha256':manifest.get('plan_sha256'),
                      'synthetic':manifest.get('synthetic',False)},
        'notes':['Validation is FK/PnP consistency, not external absolute accuracy.',
                 'Reference is waist_yaw_link, not base_link. Compose the current base-to-reference TF when needed.',
                 'Board-to-end-effector is the calibration mounting transform, not a grasping TCP.']}
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(yaml.safe_dump(payload,allow_unicode=True,sort_keys=False))
    # Independently load the delivered bytes, including the inverse mapping.
    loaded=yaml.safe_load(destination.read_text())
    np.testing.assert_allclose(loaded['camera_to_reference']['matrix_4x4'],X,rtol=0,atol=1e-14)
    np.testing.assert_allclose(np.array(loaded['reference_to_camera']['matrix_4x4'])@X,np.eye(4),atol=1e-12)
    return payload
