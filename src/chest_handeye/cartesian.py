"""Local, orientation-preserving Cartesian jogs; no ROS or motor commands here."""
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MAX_STEP_M = .005
MAX_JOINT_CHANGE_RAD = .05
POSITION_TOLERANCE_M = .00005
ORIENTATION_TOLERANCE_RAD = np.deg2rad(.1)


def target_pose(current, axis, direction, frame, step_m):
    if type(axis) is not int or axis not in (0, 1, 2):
        raise ValueError('笛卡尔轴必须为 X、Y 或 Z')
    if type(direction) not in (int, float) or direction not in (-1, 1):
        raise ValueError('点动方向必须为 +1 或 -1')
    if frame not in ('base', 'tool'):
        raise ValueError('坐标系必须为 base 或 tool')
    if type(step_m) not in (int, float) or not np.isfinite(step_m) or not .0001 <= step_m <= MAX_STEP_M:
        raise ValueError('笛卡尔步长应在 0.1–5 mm 范围内')
    pose = np.asarray(current, float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('末端实测位姿无效')
    displacement = np.eye(3)[axis] * direction * step_m
    goal = pose.copy()
    goal[:3, 3] += displacement if frame == 'base' else pose[:3, :3] @ displacement
    return goal


def pose_error(current, target):
    return (float(np.linalg.norm(current[:3, 3] - target[:3, 3])),
            float(Rotation.from_matrix(target[:3, :3].T @ current[:3, :3]).magnitude()))


def check_path_pose(pose, start_pose, target, fraction):
    expected = start_pose.copy()
    expected[:3, 3] += fraction * (target[:3, 3] - start_pose[:3, 3])
    distance, angle = pose_error(pose, expected)
    if distance > .0002 or angle > np.deg2rad(.15):
        raise ValueError('关节插值偏离笛卡尔小步路径；请减小步长或调整姿态')


def solve_local(model, positions, names, tip, base, target, margin, guard=lambda: None):
    q0 = np.array([positions[n] for n in names], dtype=float)
    hard_lower, hard_upper, _ = model.bounds(names, margin)
    if not np.isfinite(q0).all() or np.any(q0 < hard_lower) or np.any(q0 > hard_upper):
        raise ValueError('当前关节不在保护范围内，请先用关节点动退离限位')
    lower = np.maximum(hard_lower, q0 - MAX_JOINT_CHANGE_RAD)
    upper = np.minimum(hard_upper, q0 + MAX_JOINT_CHANGE_RAD)
    deadline = time.monotonic() + 2.5
    def fk(q):
        guard()
        if time.monotonic() > deadline:
            raise ValueError('逆运动学求解超时；未发送运动')
        p = dict(positions)
        p.update(zip(names, q))
        return model.pose(p, tip, base)
    def task_error(q):
        pose = fk(q)
        return np.r_[pose[:3, 3] - target[:3, 3],
                     .2 * Rotation.from_matrix(target[:3, :3].T @ pose[:3, :3]).as_rotvec()]
    # Reject an underactuated or nearly singular pose before attempting a branch change.
    def conditioning(q):
        eps = 1e-6
        jac = np.column_stack([(task_error(q + np.eye(len(q))[i]*eps) -
                                task_error(q - np.eye(len(q))[i]*eps))/(2*eps)
                               for i in range(len(q))])
        values = np.linalg.svd(jac, compute_uv=False)
        if len(values) < 6 or values[-1] < 1e-4 or values[0]/values[-1] > 1e4:
            raise ValueError('末端接近奇异位形；请减小步长或用关节点动调整姿态')
        return float(values[0]/values[-1])
    condition_start = conditioning(q0)
    def residual(q):
        return np.r_[task_error(q), .0001 * (q - q0)]
    fit = least_squares(residual, np.clip(q0, lower+1e-10, upper-1e-10),
                        bounds=(lower, upper), max_nfev=70, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    actual = fk(fit.x)
    distance, angle = pose_error(actual, target)
    if not fit.success or distance > POSITION_TOLERANCE_M or angle > ORIENTATION_TOLERANCE_RAD:
        raise ValueError('当前方向没有满足精度与关节小步限制的逆解；未发送运动')
    if np.any(fit.x < hard_lower) or np.any(fit.x > hard_upper) or max(abs(fit.x-q0)) > MAX_JOINT_CHANGE_RAD+1e-10:
        raise ValueError('逆解越限或关节跳变；未发送运动')
    condition_goal = conditioning(fit.x)
    return fit.x, {'position_error_m': distance, 'orientation_error_rad': angle,
                   'condition_start': condition_start, 'condition_goal': condition_goal,
                   'max_joint_delta_rad': float(max(abs(fit.x-q0)))}
