import cv2
import numpy as np
from ..math3d import distance, inverse, mean_transform, transform
from .validation import ACCEPTANCE_CRITERIA, summarize

METHODS = {'PARK': cv2.CALIB_HAND_EYE_PARK, 'TSAI': cv2.CALIB_HAND_EYE_TSAI,
           'HORAUD': cv2.CALIB_HAND_EYE_HORAUD}


def validate_transform(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('无效的 4x4 变换')
    r = matrix[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1, atol=1e-5) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError('无效旋转或齐次变换')
    return matrix


def excitation(poses):
    vectors, equations = [], []
    for i in range(len(poses)):
        for j in range(i):
            r = poses[j][:3, :3].T @ poses[i][:3, :3]
            vectors.append(cv2.Rodrigues(r)[0].ravel())
            equations.append(np.eye(3)-r)
    singular = np.linalg.svd(np.array(vectors), compute_uv=False)
    span = np.degrees(max(np.linalg.norm(v) for v in vectors))
    translation_singular = np.linalg.svd(np.concatenate(equations), compute_uv=False)
    if span < 15 or singular[1] < 0.15*singular[0] or translation_singular[-1] < 0.1:
        raise ValueError('姿态变化不足：需要明显转动手腕，且至少围绕两个不同方向转；只平移或只绕一个轴不够')
    return {'max_pair_rotation_deg': float(span), 'rotation_singular_values': singular.tolist(),
            'translation_system_condition': float(translation_singular[0]/translation_singular[-1])}


def fit(poses, boards, method):
    rotation, translation = cv2.calibrateHandEye(
        [m[:3, :3] for m in poses], [m[:3, 3] for m in poses],
        [m[:3, :3] for m in boards], [m[:3, 3] for m in boards], method=METHODS[method])
    return validate_transform(transform(rotation, translation))


def residuals(poses, boards, x, reference):
    return [distance(b @ x @ c, reference) for b, c in zip(poses, boards)]


def statistics(errors):
    if not errors:
        return None
    values = np.array(errors)
    mm, deg = values[:, 0]*1000, values[:, 1]
    return {'count': len(errors), 'translation_rms_mm': float(np.sqrt(np.mean(mm**2))),
            'translation_p95_mm': float(np.percentile(mm, 95)), 'translation_max_mm': float(mm.max()),
            'rotation_rms_deg': float(np.sqrt(np.mean(deg**2))), 'rotation_max_deg': float(deg.max())}


def compute(train_poses, train_c, val_poses, val_c, *, bootstrap=False, mode="eye_in_hand"):
    if mode not in ("eye_in_hand", "eye_to_hand"):
        raise ValueError("未知标定模式")
    if len(train_poses) != len(train_c) or len(val_poses) != len(val_c):
        raise ValueError("机器人姿态与标定板观测数量不一致")
    train_poses = [validate_transform(m) for m in train_poses]
    val_poses = [validate_transform(m) for m in val_poses]
    train_c = [validate_transform(m) for m in train_c]
    val_c = [validate_transform(m) for m in val_c]
    # EIH: B X C = Y. ETH numerical legacy: inv(B) X C = Y.
    train_b = train_poses if mode == "eye_in_hand" else [inverse(m) for m in train_poses]
    val_b = val_poses if mode == "eye_in_hand" else [inverse(m) for m in val_poses]
    minimum = 12
    if len(train_b) < minimum:
        raise ValueError(f'训练样本只有 {len(train_b)} 组；至少 {minimum} 组，建议约 25～30 组')
    if bootstrap and val_b:
        raise ValueError('初算不接受验证样本')
    coverage = excitation(train_b)
    candidates, failures = {}, {}
    for method in METHODS:
        try:
            x = fit(train_b, train_c, method)
            reference = mean_transform([b @ x @ c for b, c in zip(train_b, train_c)])
            stats = statistics(residuals(train_b, train_c, x, reference))
            candidates[method] = (x, reference, stats)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            failures[method] = str(error)
    if not candidates:
        raise ValueError(f'所有解法均失败：{failures}')
    # Model selection uses training data only; held-out poses remain independent.
    method = min(candidates, key=lambda m: candidates[m][2]['translation_rms_mm'])
    x, reference, train_stats = candidates[method]
    val_errors = residuals(val_b, val_c, x, reference)
    val_stats = summarize(statistics(val_errors))
    jackknife = []
    jackknife_failures = 0
    for i in range(len(train_b)):
        try:
            b, c = train_b[:i]+train_b[i+1:], train_c[:i]+train_c[i+1:]
            excitation(b)
            jackknife.append(distance(fit(b, c, method), x))
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            jackknife_failures += 1
    agreement = {m: {'translation_mm': distance(a[0], x)[0]*1000,
                     'rotation_deg': distance(a[0], x)[1]} for m, a in candidates.items()}
    if mode == "eye_in_hand":
        matrices = {"T_ee_camera": x.tolist(), "T_camera_ee": inverse(x).tolist(),
                    "T_reference_board": reference.tolist()}
        meaning = "p_ee = T_ee_camera @ p_camera; T_reference_ee @ T_ee_camera @ T_camera_board = T_reference_board; meters"
    else:
        matrices = {"T_reference_camera": x.tolist(), "T_camera_reference": inverse(x).tolist(),
                    "T_ee_board": reference.tolist()}
        meaning = "p_reference = T_reference_camera @ p_camera; T_reference_ee @ T_ee_board = T_reference_camera @ T_camera_board; meters"
    return {
        **matrices, 'mode': mode, 'method': method, 'excitation': coverage,
        'training': train_stats, 'validation': val_stats,
        'validation_errors': [{'translation_mm': e[0]*1000, 'rotation_deg': e[1]} for e in val_errors],
        'training_errors': [{'translation_mm': e[0]*1000, 'rotation_deg': e[1]} for e in residuals(train_b, train_c, x, reference)],
        'methods': {m: value[2] for m, value in candidates.items()}, 'method_failures': failures,
        'method_disagreement': agreement, 'leave_one_out_transform_variation': statistics(jackknife),
        'leave_one_out_failures': jackknife_failures,
        'held_out_consistency_passed': None,
        'validation_policy': 'report_only',
        'calibration_complete': val_stats['complete'],
        'acceptance_criteria': dict(ACCEPTANCE_CRITERIA),
        'status': 'METRICS_REPORTED' if val_stats['complete'] else 'INCOMPLETE',
        'meaning': meaning,
        'warning': '板位置一致性不是绝对定位精度、TCP精度或实际抓取精度；不自动写 TF 或机器人配置。',
    }


