"""ChArUco detection and planar pose estimation for the fixed camera."""
from pathlib import Path
import cv2
import numpy as np
from ..math3d import transform as make_transform

def planar_pose(objects, pixels, camera, distortion, max_rms_px):
    solutions = cv2.solvePnPGeneric(objects, pixels, camera, distortion, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for rvec, tvec in zip(solutions[1], solutions[2]):
        if np.any((objects @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(3))[:, 2] <= 0):
            continue
        projected = cv2.projectPoints(objects, rvec, tvec, camera, distortion)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected - pixels)**2, axis=1))))
        candidates.append((rms, rvec, tvec))
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        raise ValueError("无法计算标定板位姿")
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .05:
        raise ValueError("平面位姿有歧义，请稍微倾斜标定板")
    _, rvec, tvec = candidates[0]
    rvec, tvec = cv2.solvePnPRefineLM(objects, pixels, camera, distortion, rvec, tvec)
    rotation = cv2.Rodrigues(rvec)[0]
    if np.any((objects @ rotation.T + tvec.reshape(3))[:, 2] <= 0):
        raise ValueError("优化后的标定板位姿无效")
    projected = cv2.projectPoints(objects, rvec, tvec, camera, distortion)[0].reshape(-1, 2)
    errors = np.linalg.norm(projected - pixels, axis=1)
    rms = float(np.sqrt(np.mean(errors**2)))
    if rms > max_rms_px or errors.max() > 3:
        raise ValueError("角点重投影误差过大，请检查板和图像")
    return make_transform(rotation, tvec), rms
