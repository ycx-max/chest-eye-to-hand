"""Explicit per-robot configuration. No machine discovery silently enables motion."""
import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from .geometry import check_transform
from .stable_capture import POLICY
from .workflow import hash_data

LEFT_NAMES = ['left_arm_' + suffix for suffix in (
    'shoulder_yaw', 'shoulder_pitch', 'upperarm_roll', 'elbow_pitch',
    'forearm_roll', 'wrist_pitch', 'wrist_yaw')]

def load(path):
    config = yaml.safe_load(Path(path).read_text())
    validate(config)
    return config

def finite(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('配置范围错误：' + name)

def validate(c):
    if not isinstance(c, dict) or c.get('schema') != 1:
        raise ValueError('配置 schema 必须为 1')
    r, b = c['robot'], c['board']
    if not isinstance(r['hostname'], str) or not r['hostname'] or r['hostname'] == 'SET_ROBOT_HOSTNAME':
        raise ValueError('先填写 robot.hostname，可在机器人终端运行 hostname 获取')
    if type(r['domain']) is not int or not 0 <= r['domain'] <= 232:
        raise ValueError('robot.domain 必须为 0..232 整数')
    if (r['reference'], r['camera_frame']) != ('waist_yaw_link', 'chest_camera_color_optical_frame'):
        raise ValueError('v0.1 仅支持腰部参考系和胸部相机光学坐标系')
    if c['tool']['arm'] != 'left' or c['tool']['attachment'] != 'gripper':
        raise ValueError('v0.1 自动标定仅支持左臂夹爪持板')
    expected_touch = {'left_gripper_left_finger_link', 'left_gripper_right_finger_link'}
    if set(c['tool']['touch_links']) != expected_touch:
        raise ValueError('只允许两侧夹指作为默认接触部件')
    if c['tool'].get('verified_fixed_pairs'):
        raise ValueError('公共配置不能继承现场碰撞例外；请修正夹具包络或安装')
    if (b['type'], b['columns'], b['rows'], b['square_m']) != ('checkerboard', 12, 9, .01):
        raise ValueError('v0.1 仅支持 Q12-150-10：12×9格、11×8内角点、10mm格长')
    if b['physical_size_m'] != [.15, .15] or b['min_corners'] != 88:
        raise ValueError('板外形必须150mm方板，采集完整88个角点')
    if (c['capture']['training'], c['capture']['validation']) != (30, 10):
        raise ValueError('v0.1 固定30个训练姿态和10个独立验证姿态')
    finite(c['capture']['pair_tolerance_seconds'], .001, .04, 'capture.pair_tolerance_seconds')
    for key, maximum in [('velocity_rad_s', .04), ('acceleration_rad_s2', .08), ('jerk_rad_s3', .3), ('path_step_rad', .004)]:
        finite(c['motion'][key], .0001, maximum, 'motion.' + key)
    finite(c['motion']['limit_margin_rad'], .03, .20, 'motion.limit_margin_rad')
    finite(c['motion']['tracking_error_rad'], .001, .025, 'motion.tracking_error_rad')
    finite(b['max_rms_px'], .01, 1., 'board.max_rms_px')
    finite(c['collision']['clearance_m'], .003, .03, 'collision.clearance_m')
    f = c['fixture']
    finite(f['padding_m'], .005, .05, 'fixture.padding_m')
    if not f['boxes_board']:
        raise ValueError('至少定义标定板和全部夹具的包络')
    for box in f['boxes_board']:
        for key in ('size_m', 'center_m', 'rpy_rad'):
            array = np.asarray(box[key], dtype=float)
            if array.shape != (3,) or not np.isfinite(array).all():
                raise ValueError('夹具包络三维向量错误：' + key)
        if any(x <= 0 for x in box['size_m']):
            raise ValueError('夹具尺寸必须为正')
    p = c['planning']
    finite(p['max_envelope_m'], .02, .10, 'planning.max_envelope_m')
    finite(p['plan_max_age_seconds'], 1, 1800, 'planning.plan_max_age_seconds')
    if p['camera_prior'] not in ('urdf', 'explicit'):
        raise ValueError('planning.camera_prior 应为 urdf 或 explicit')
    if p['camera_prior'] == 'explicit':
        check_transform(p['T_reference_camera'])
    for key in ('translation_rms_mm', 'rotation_rms_deg'):
        finite(c['quality'][key], .00001, 100, 'quality.' + key)
    return c

def require_setup(c):
    validate(c)
    if c['robot'].get('geometry_verified') is not True:
        raise ValueError('需核对该机器实际安装与URDF后设置 robot.geometry_verified')
    if c['fixture'].get('verified') is not True:
        raise ValueError('需测量全部夹具包络后设置 fixture.verified')
    if c['environment'].get('other_gripper_empty_confirmed') is not True:
        raise ValueError('v0.1 要求非标定侧空载，核对后设置 environment.other_gripper_empty_confirmed')
    if c['environment'].get('confirmed_clear') is not True:
        raise ValueError('需核对工位与障碍物后设置 environment.confirmed_clear')

def effective_config(source, T_ee_board):
    c = copy.deepcopy(source)
    T = check_transform(T_ee_board)
    boxes = []
    for item in source['fixture']['boxes_board']:
        local = np.eye(4)
        local[:3, :3] = Rotation.from_euler('xyz', item['rpy_rad']).as_matrix()
        local[:3, 3] = item['center_m']
        pose = T @ local
        boxes.append({'name': item['name'],
                      'size_m': (np.array(item['size_m']) + 2 * source['fixture']['padding_m']).tolist(),
                      'center_m': pose[:3, 3].tolist(),
                      'rpy_rad': Rotation.from_matrix(pose[:3, :3]).as_euler('xyz').tolist()})
    c['tool'].update(confirmed=True, boxes_ee=boxes, confirmation='operator_visual',
                     verified_fixed_pairs=[], visual_displacement_policy='warn')
    c['capture'].update(stable_burst=copy.deepcopy(POLICY), settle_seconds=1.5)
    return c

def geometry_preflight(model, names):
    if list(names) != LEFT_NAMES:
        raise ValueError('左臂关节名称/顺序与支持的接口不一致')
    if not model.rigidly_connected('chest_camera_color_optical_frame', 'waist_yaw_link'):
        raise ValueError('胸部相机必须与参考坐标系刚性连接')
    chain = []
    link = 'left_arm_ee'
    seen = set()
    while link != 'waist_yaw_link':
        if link in seen or link not in model.parents:
            raise ValueError('左末端没有有效连接到参考系')
        seen.add(link)
        joint = model.parents[link]
        if joint['type'] != 'fixed':
            chain.append(joint['name'])
        link = joint['parent']
    if chain[::-1] != LEFT_NAMES:
        raise ValueError('左末端FK链不一致')
    # Both grippers are collision obstacles, including the stationary other arm.
    for side in ('left', 'right'):
        base, wrist = side + '_gripper_base_link', side + '_arm_wrist_yaw_link'
        if base not in model.links or wrist not in model.links or not model.rigidly_connected(base, wrist):
            raise ValueError(side + ' 夹爪安装模型缺失或为占位坐标，不能验证整条轨迹')
        if np.linalg.norm(model.parents[base]['origin'][:3, 3]) > .5:
            raise ValueError(side + ' 夹爪安装距离异常')

def model_fingerprint(model, resolver=None):
    """Bind collision mesh content as well as URDF text."""
    if resolver is None:
        def resolver(uri):
            if uri.startswith('package://'):
                from ament_index_python.packages import get_package_share_directory
                package, relative = uri[10:].split('/', 1)
                return Path(get_package_share_directory(package)) / relative
            return Path(uri.removeprefix('file://'))
    assets = {}
    tree = ET.fromstring(model.xml)
    for mesh in tree.findall('./link/collision/geometry/mesh'):
        uri = mesh.get('filename')
        assets[uri] = hashlib.sha256(Path(resolver(uri)).read_bytes()).hexdigest()
    evidence = {'urdf_sha256': hashlib.sha256(model.xml.encode()).hexdigest(),
                'collision_assets_sha256': assets}
    return {'sha256': hash_data(evidence), **evidence}


def collision_asset_stamps(model):
    """Cheap runtime invalidation; preflight hashes the full contents."""
    records=[]
    for mesh in ET.fromstring(model.xml).findall('./link/collision/geometry/mesh'):
        uri=mesh.get('filename')
        if uri.startswith('package://'):
            from ament_index_python.packages import get_package_share_directory
            package,relative=uri[10:].split('/',1)
            path=Path(get_package_share_directory(package))/relative
        else:
            path=Path(uri.removeprefix('file://'))
        stat=path.stat()
        records.append((uri,stat.st_size,stat.st_mtime_ns,stat.st_ino))
    return tuple(records)
