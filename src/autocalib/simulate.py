"""Synthetic math check. Imports no ROS and cannot move hardware."""
import numpy as np
from scipy.spatial.transform import Rotation
from .math3d import inverse
from .calibration.solver import compute
from .report import write_report

def dataset(seed=20261211):
    rng=np.random.default_rng(seed)
    def pose(angles,xyz):
        t=np.eye(4);t[:3,:3]=Rotation.from_euler("xyz",angles,degrees=True).as_matrix();t[:3,3]=xyz
        return t
    x=pose([4,-12,7],[.15,-.08,.45])
    y=pose([8,15,-4],[.04,.02,.11])
    b=[pose(rng.uniform(-35,35,3),rng.uniform([.25,-.3,.4],[.55,.1,.75])) for _ in range(40)]
    c=[inverse(x)@v@y for v in b]
    return x,y,b,c

def run(path):
    x,y,b,c=dataset()
    result=compute(b[:30],c[:30],b[30:],c[30:],mode="eye_to_hand")
    result.update(synthetic_only=True,motion_sent=False,
        frames={"reference":"head_pitch_link","ee":"right_arm_ee","camera":"head_camera_color_optical_frame"})
    error=max(np.abs(np.array(result["T_reference_camera"])-x).max(),
              np.abs(np.array(result["T_ee_board"])-y).max())
    if error > 1e-8:raise AssertionError("合成数据外参恢复失败")
    result["synthetic_max_matrix_error"]=float(error)
    write_report(path,result)
    return result
