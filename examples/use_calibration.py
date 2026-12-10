"""Read a handoff YAML; convert one camera-frame 3D point in metres."""
import argparse
import numpy as np
import yaml
p=argparse.ArgumentParser()
p.add_argument('yaml')
p.add_argument('--point',nargs=3,type=float,required=True,metavar=('X','Y','Z'))
a=p.parse_args()
with open(a.yaml) as stream:data=yaml.safe_load(stream)
if data['calibration_type']!='eye_to_hand' or data['units']['translation']!='metre':
    raise ValueError('Wrong calibration convention')
T=np.asarray(data['camera_to_reference']['matrix_4x4'])
point=T@np.r_[a.point,1.]
print(data['camera_to_reference']['target_frame'],point[:3].tolist(),'metres')
print('Independent validation passed:',data['quality']['validation']['passed'])
