import cv2
import numpy as np


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = np.asarray(rotation).reshape(3, 3)
    result[:3, 3] = np.asarray(translation).reshape(3)
    if not np.isfinite(result).all():
        raise ValueError("变换含 NaN/Inf")
    return result


def inverse(matrix):
    return transform(matrix[:3, :3].T, -matrix[:3, :3].T @ matrix[:3, 3])


def from_pose(position, xyzw):
    q = np.asarray(xyzw, dtype=float)
    if not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 0.01:
        raise ValueError("末端反馈四元数无效")
    x, y, z, w = q / np.linalg.norm(q)
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    return transform(rotation, position)


def distance(a, b):
    translation = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rotation = float(np.linalg.norm(cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0]))
    return translation, float(np.degrees(rotation))


def mean_transform(matrices):
    u, _, vt = np.linalg.svd(sum(m[:3, :3] for m in matrices))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return transform(rotation, np.mean([m[:3, 3] for m in matrices], axis=0))
