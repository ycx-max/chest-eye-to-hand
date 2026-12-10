"""T_A_B maps points from B to A. All translations use metres."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

def check_transform(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("坐标变换必须为有限的 4×4 矩阵")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError("坐标变换的旋转或末行无效")
    return matrix

def make_transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation).reshape(3, 3)
    matrix[:3, 3] = np.asarray(translation).reshape(3)
    return check_transform(matrix)

def invert(value):
    matrix = check_transform(value)
    rotation = matrix[:3, :3].T
    return make_transform(rotation, -rotation @ matrix[:3, 3])

def rotation_angle_deg(rotation):
    return float(np.degrees(Rotation.from_matrix(rotation).magnitude()))

def paired(robot_poses, board_poses):
    if len(robot_poses) != len(board_poses):
        raise ValueError("机器人和标定板位姿数量不同")
    return ([check_transform(p) for p in robot_poses], [check_transform(p) for p in board_poses])

def excitation(poses):
    vectors, equations = [], []
    for i, pose in enumerate(poses):
        for other in poses[:i]:
            relative = other[:3, :3].T @ pose[:3, :3]
            vectors.append(Rotation.from_matrix(relative).as_rotvec())
            equations.append(np.eye(3) - relative)
    singular = np.linalg.svd(vectors, compute_uv=False)
    translation = np.linalg.svd(np.concatenate(equations), compute_uv=False)
    maximum = float(np.degrees(np.linalg.norm(vectors, axis=1).max()))
    if maximum < 15 or singular[0] < 1e-8 or singular[1] < .1 * singular[0] or translation[-1] < .05:
        raise ValueError("姿态变化不足，需要绕至少两个不同方向明显转动")
    return {"maximum_relative_rotation_deg": maximum,
            "rotation_singular_values": singular.tolist(),
            "translation_condition_number": float(translation[0] / translation[-1])}

def fit(robots, boards, method):
    inverses = [invert(p) for p in robots]
    rotation, translation = cv2.calibrateHandEye(
        [p[:3, :3] for p in inverses], [p[:3, 3] for p in inverses],
        [p[:3, :3] for p in boards], [p[:3, 3] for p in boards], method=method)
    camera = make_transform(rotation, translation)
    mounts = [robot @ camera @ board for robot, board in zip(inverses, boards)]
    rotation = Rotation.from_matrix(np.stack([p[:3, :3] for p in mounts])).mean().as_matrix()
    mount = make_transform(rotation, np.mean([p[:3, 3] for p in mounts], axis=0))
    return camera, mount

def metrics(robots, boards, camera, mount):
    errors = []
    for robot, board in zip(robots, boards):
        observed = invert(robot) @ camera @ board
        errors.append([np.linalg.norm(observed[:3, 3] - mount[:3, 3]) * 1000,
                       rotation_angle_deg(mount[:3, :3].T @ observed[:3, :3])])
    if not errors:
        return {"count": 0, "translation_rms_mm": None, "rotation_rms_deg": None, "errors": []}
    array = np.array(errors)
    return {"count": len(errors), "translation_rms_mm": float(np.sqrt(np.mean(array[:, 0]**2))),
            "rotation_rms_deg": float(np.sqrt(np.mean(array[:, 1]**2))),
            "translation_max_mm": float(array[:, 0].max()), "rotation_max_deg": float(array[:, 1].max()),
            "errors": [{"translation_mm": float(p), "rotation_deg": float(r)} for p, r in errors]}

def solve_hand_eye(robot_poses, board_poses):
    robots, boards = paired(robot_poses, board_poses)
    if len(robots) < 12:
        raise ValueError("至少需要 12 组训练数据")
    coverage = excitation(robots)
    camera, mount = fit(robots, boards, cv2.CALIB_HAND_EYE_PARK)
    training = metrics(robots, boards, camera, mount)
    comparison = {"PARK": training}
    try:
        alternative, other_mount = fit(robots, boards, cv2.CALIB_HAND_EYE_TSAI)
        comparison["TSAI"] = {
            **metrics(robots, boards, alternative, other_mount),
            "camera_difference_mm": float(np.linalg.norm(camera[:3, 3] - alternative[:3, 3]) * 1000),
            "camera_difference_deg": rotation_angle_deg(camera[:3, :3].T @ alternative[:3, :3])}
    except (cv2.error, ValueError, np.linalg.LinAlgError) as error:
        comparison["TSAI"] = {"error": str(error)}
    return {"mode": "eye_to_hand", "method": "PARK",
            "T_reference_camera": camera.tolist(), "T_ee_board": mount.tolist(),
            "training": training, "excitation": coverage, "method_comparison": comparison,
            "units": "metres", "validation": None, "physical_accuracy_verified": False}

def validate_hand_eye(robot_poses, board_poses, result):
    if result.get("mode") != "eye_to_hand":
        raise ValueError("验证结果必须为眼在手外")
    robots, boards = paired(robot_poses, board_poses)
    report = metrics(robots, boards, check_transform(result["T_reference_camera"]), check_transform(result["T_ee_board"]))
    report["passed"] = bool(report["count"] >= 10 and report["translation_rms_mm"] < 2 and report["rotation_rms_deg"] < .5)
    report["criteria"] = {"minimum_samples": 10, "translation_rms_mm": 2., "rotation_rms_deg": .5}
    return report
