"""Independent wrist-camera check for an explicitly confirmed manual mount."""
import collections
import hashlib
import json
import threading
import time

import cv2
import numpy as np

from .geometry import rotation_angle_deg
from .vision import Board


def displacement(reference, current):
    a, b = np.asarray(reference, float), np.asarray(current, float)
    if a.shape != (4, 4) or b.shape != (4, 4) or not np.isfinite([a, b]).all():
        raise ValueError('装夹视觉位姿无效')
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), rotation_angle_deg(a[:3, :3].T @ b[:3, :3])


class MountMonitor:
    def __init__(self, robot, board_config, arm, displacement_policy='stop'):
        from sensor_msgs.msg import Image, CameraInfo
        from rclpy.qos import qos_profile_sensor_data
        if displacement_policy not in ('stop', 'warn'):
            raise ValueError('装夹视觉位移策略无效')
        self.displacement_policy = displacement_policy
        self.robot, self.arm = robot, arm
        self.camera_frame = arm + '_wrist_camera_color_optical_frame'
        self.detector = Board(board_config)
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.image = self.info = self.latest = self.baseline = None
        self.history = collections.deque(maxlen=12)
        self.fault = None
        self.subscriptions = [
            robot.node.create_subscription(Image, '/' + arm + '_wrist_camera/color/image_raw',
                                           self.on_image, qos_profile_sensor_data),
            robot.node.create_subscription(CameraInfo, '/' + arm + '_wrist_camera/color/camera_info',
                                           self.on_info, qos_profile_sensor_data)]
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def on_image(self, message):
        self.image = (message, time.monotonic())

    def on_info(self, message):
        self.info = message

    def fresh(self, record):
        if record is None or time.monotonic() - record['received'] > .4:
            raise RuntimeError('所选侧腕部装夹监测图像过期')
        if not -.05 <= self.robot.frame_age(record['stamp']) < .4:
            raise RuntimeError('所选侧腕部装夹监测采样时间戳过期')
        if record.get('error'):
            raise RuntimeError('所选侧腕部装夹监测：' + record['error'])

    def compare(self, record, baseline):
        self.fresh(record)
        if record['camera_signature'] != baseline['camera_signature']:
            raise RuntimeError('所选侧腕部相机参数发生变化，请重新确认装夹')
        translation, angle = displacement(baseline['T_camera_board'], record['T_camera_board'])
        exceeded = translation > .002 or angle > 1.
        if exceeded and getattr(self, 'displacement_policy', 'stop') == 'stop':
            raise RuntimeError('标定板相对夹爪发生位移（%.2f mm / %.2f°）' % (translation * 1000, angle))
        return {'translation_mm': translation * 1000, 'rotation_deg': angle,
                'displacement_policy': getattr(self, 'displacement_policy', 'stop'),
                'warning': '视觉位移估计超阈值；按人工确认仅提示' if exceeded else None,
                'corner_count': record['corner_count'], 'reprojection_rms_px': record['reprojection_rms_px'],
                'image_stamp': record['stamp'], 'camera_frame': self.camera_frame}

    def check(self):
        with self.lock:
            if self.fault:
                raise RuntimeError(self.fault)
            if self.baseline is None:
                raise RuntimeError('本次人工装夹尚未确认')
            try:
                return self.compare(self.latest, self.baseline)
            except Exception as error:
                self.fault = str(error)
                raise

    def arm_baseline(self):
        # Only an explicit operator-confirmation action calls this.
        self.reset()
        deadline = time.monotonic() + 4.
        while time.monotonic() < deadline:
            with self.lock:
                records = list(self.history)[-5:]
                if len(records) == 5:
                    if len({r['stamp'] for r in records}) != 5:
                        raise RuntimeError('装夹基线需要五张不同的图像')
                    first = records[0]
                    # Only the newest image must still be fresh. Older samples
                    # must have arrived within this short baseline interval.
                    self.fresh(records[-1])
                    if records[-1]['stamp'] - first['stamp'] > 1.:
                        raise RuntimeError('装夹基线图像不连续')
                    for record in records:
                        if record.get('error') or record['camera_signature'] != first['camera_signature']:
                            raise RuntimeError('装夹基线识别不稳定')
                        distance, angle = displacement(first['T_camera_board'], record['T_camera_board'])
                        if distance > .002 or angle > 1.:
                            raise RuntimeError('建立基线时标定板未固定')
                    self.baseline = dict(first)
                    self.fault = None
                    return {**self.check(), 'T_wrist_camera_board': first['T_camera_board'],
                            'camera_signature': first['camera_signature'], 'distinct_frames': 5}
            if self.quit.wait(.025):
                raise RuntimeError('装夹监测已经关闭')
        raise RuntimeError('所选侧腕部相机未能建立稳定的装夹基线')

    def adopt_reference(self, saved):
        """Keep the original session reference after a user-authorized resume."""
        with self.lock:
            self.fresh(self.latest)
            if saved['camera_signature'] != self.latest['camera_signature'] or saved['camera_frame'] != self.camera_frame:
                raise RuntimeError('旧会话所选侧腕部相机参数不一致')
            reference = {'T_camera_board': saved['T_wrist_camera_board'],
                         'camera_signature': saved['camera_signature']}
            self.compare(self.latest, reference)
            self.baseline = reference
            return {**self.check(), 'T_wrist_camera_board': saved['T_wrist_camera_board'],
                    'camera_signature': saved['camera_signature'], 'distinct_frames': 5,
                    'reference_source': 'original_session'}

    def reset(self):
        with self.lock:
            self.baseline = None
            self.fault = None
            self.history.clear()

    def run(self):
        previous_stamp = None
        while not self.quit.is_set():
            started = time.monotonic()
            entry, info = self.image, self.info
            if entry is not None and info is not None:
                message, received = entry
                stamp = self.robot.stamp(message)
                if stamp != previous_stamp:
                    previous_stamp = stamp
                    result = {'stamp': stamp, 'received': received}
                    try:
                        self.fresh(result)
                        if message.header.frame_id != self.camera_frame or info.header.frame_id != self.camera_frame:
                            raise ValueError('所选侧腕部相机坐标系不匹配')
                        if message.encoding not in ('rgb8', 'bgr8') or info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
                            raise ValueError('所选侧腕部图像编码或畸变模型不支持')
                        image = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
                        image = image[:, :message.width * 3].reshape(message.height, message.width, 3).copy()
                        if message.encoding == 'rgb8':
                            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        camera = {'frame': info.header.frame_id, 'width': info.width, 'height': info.height,
                                  'k': list(info.k), 'd': list(info.d)}
                        result.update(self.detector.estimate(image, camera))
                        result['camera_signature'] = hashlib.sha256(json.dumps(camera, sort_keys=True).encode()).hexdigest()
                    except Exception as error:
                        result['error'] = str(error)
                    with self.lock:
                        self.latest = result
                        self.history.append(result)
                        if self.baseline is not None and self.fault is None:
                            try:
                                self.compare(result, self.baseline)
                            except Exception as error:
                                self.fault = str(error)
            self.quit.wait(max(.001, .1 - (time.monotonic() - started)))

    def close(self):
        self.quit.set()
        self.thread.join(timeout=2)
        for subscription in self.subscriptions:
            self.robot.node.destroy_subscription(subscription)
