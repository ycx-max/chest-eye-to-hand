"""Offline synthetic 30+10 example. Never constructs a robot transport."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import make_transform,invert,rotation_angle_deg
from .recipe import project
from .results import freeze,export_yaml
from .workflow import write_json

def run_demo(root):
    root=Path(root).resolve()
    folder=root/'synthetic_session'
    folder.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(431)
    X=make_transform(Rotation.from_euler('xyz',[7,-11,5],degrees=True).as_matrix(),[.08,-.03,.12])
    Y=make_transform(Rotation.from_euler('xyz',[5,3,9],degrees=True).as_matrix(),[.01,-.02,.07])
    camera={'frame':'chest_camera_color_optical_frame','width':848,'height':480,
            'k':[600.,0.,424.,0.,600.,240.,0.,0.,1.],'d':[0.,0.,0.,0.,0.]}
    frames={'reference':'waist_yaw_link','ee':'left_arm_ee','camera':camera['frame']}
    config={'quality':{'translation_rms_mm':2.,'rotation_rms_deg':.5},
            'board':{'model':'synthetic_Q12','columns':12,'rows':9,'square_m':.01}}
    write_json(folder/'session.json',{'schema':1,'mode':'eye_to_hand','arm':'left',
        'frames':frames,'camera':camera,'config':config,'synthetic':True,
        'notice':'Software demonstration only; no physical image, feedback or motion.'})
    samples={'train':[],'validation':[]}
    for total in range(40):
        split='train' if total<30 else 'validation'
        number=len(samples[split])+1
        A=make_transform(Rotation.from_euler('xyz',rng.uniform(-24,24,3),degrees=True).as_matrix(),
                         np.array([.02,.0,.60])+rng.uniform(-.045,.045,3))
        C=invert(X)@A@Y
        pixels=project(C,camera)
        image=np.full((480,848,3),240,np.uint8)
        for u,v in pixels:
            cv2.circle(image,(round(u),round(v)),2,(0,0,0),-1)
        cv2.putText(image,'SYNTHETIC SOFTWARE TEST - NO CAMERA',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,180),2)
        dest=folder/'samples'/split;dest.mkdir(parents=True,exist_ok=True)
        picture=dest/('%03d.png'%number);cv2.imwrite(str(picture),image)
        sample={'index':number,'split':split,'T_reference_ee':A.tolist(),
                'observation':{'T_camera_board':C.tolist(),'points_px':pixels.tolist(),'reprojection_rms_px':0.},
                'image':str(picture.relative_to(folder)),
                'image_sha256':hashlib.sha256(picture.read_bytes()).hexdigest(),'synthetic':True}
        samples[split].append(sample);write_json(dest/('%03d.json'%number),sample)
    frozen=freeze(samples['train'],frames,profile='synthetic_offline_demo')
    write_json(folder/'frozen_training.json',frozen)
    write_json(folder/'synthetic_ground_truth.json',{'T_reference_camera':X.tolist(),'T_ee_board':Y.tolist()})
    delivered=export_yaml(folder,folder/'calibration.yaml')
    actual=np.asarray(delivered['camera_to_reference']['matrix_4x4'])
    error={'translation_error_m':float(np.linalg.norm(actual[:3,3]-X[:3,3])),
           'rotation_error_deg':rotation_angle_deg(actual[:3,:3].T@X[:3,:3])}
    write_json(folder/'software_test.json',{'synthetic':True,'counts':{'train':30,'validation':10},**error})
    return {'session':str(folder),'yaml':str(folder/'calibration.yaml'),'synthetic':True,**error}
