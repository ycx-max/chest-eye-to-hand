"""Board-specific correspondence providers. Robot and calibration mode are independent."""
from abc import ABC, abstractmethod
import cv2
import numpy as np
from .geometry import board_size, counts


class Target(ABC):
    @abstractmethod
    def correspondences(self, image, camera_matrix, distortion, ids, corners, params, limits):
        """Return metric XYZ, original-resolution pixels and stable corner identities."""


class CharucoTarget(Target):
    def __init__(self, config):
        self.config = config
        cols, rows = counts(config)
        board_size(config)
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config["dictionary"]))
        start = config["first_marker_id"]
        self.ids = set(range(start, start+cols*rows//2))
        self.board = cv2.aruco.CharucoBoard((cols, rows), config["square_length_m"],
            config["marker_length_m"], self.dictionary, np.array(sorted(self.ids), dtype=np.int32))
        self.board.setLegacyPattern(config.get("legacy_pattern", False))
        self.border_bits = 1
        self.scale = 1
        self.label = f"ChArUco {cols}×{rows} · 方格 {config['square_length_m']*1000:g} mm"
        self.coordinate_convention = "原点为棋盘左上角，X向右，Y向下，Z按右手系"

    def correspondences(self, image, camera_matrix, distortion, ids, corners, params, limits):
        settings = cv2.aruco.CharucoParameters()
        settings.cameraMatrix, settings.distCoeffs = camera_matrix, distortion
        detector = cv2.aruco.CharucoDetector(self.board, settings, params)
        pixels, corner_ids, _, _ = detector.detectBoard(image, markerCorners=corners,
            markerIds=np.asarray(ids, dtype=np.int32).reshape(-1,1))
        count = 0 if corner_ids is None else len(corner_ids)
        if count < limits["min_charuco_corners"]:
            raise ValueError(f"有效棋盘交点只有 {count} 个，至少需要 {limits['min_charuco_corners']} 个")
        objects = self.board.getChessboardCorners()[corner_ids.ravel()].astype(np.float64)
        indices = corner_ids.ravel().tolist()
        return objects, pixels.reshape(-1,2).astype(np.float64), {"corner_ids":indices, "charuco_ids":indices}


class AprilGridTarget(Target):
    def __init__(self, config):
        self.config = config
        cols, rows = counts(config)
        board_size(config)
        if config.get("layout", "kalibr") != "kalibr":
            raise ValueError("AprilGrid当前支持Kalibr布局：编号从左下角向右、再向上递增")
        if config.get("dictionary") != "DICT_APRILTAG_36h11":
            raise ValueError("AprilGrid当前支持DICT_APRILTAG_36h11字典")
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        start = config.get("first_marker_id", 0)
        if isinstance(start, bool) or not isinstance(start, int) or start < 0 or start+cols*rows > len(self.dictionary.bytesList):
            raise ValueError("AprilGrid编号范围超出字典")
        self.ids = set(range(start, start+cols*rows))
        self.border_bits = config.get("marker_border_bits", 2)
        if self.border_bits not in (1, 2):
            raise ValueError("AprilGrid黑边宽度必须是1或2个编码单元")
        rotation = config.get("marker_rotation_degrees", 180)
        if rotation not in (0, 90, 180, 270):
            raise ValueError("AprilGrid码块旋转必须为0、90、180或270度")
        self.scale = config.get("detection_scale", 2)
        if self.scale not in (1, 2, 3):
            raise ValueError("AprilGrid识别倍率必须为1、2或3")
        self.board = None
        self.label = (f"AprilGrid {cols}×{rows} · 码块 {config['marker_length_m']*1000:g} mm"
                      f" · 间距 {config['marker_separation_m']*1000:g} mm")
        self.coordinate_convention = "原点为左下角首个码块的左下角，X向右，Y向上，Z朝板正面"
        size, gap = config["marker_length_m"], config["marker_separation_m"]
        self.objects = {}
        for marker_id in self.ids:
            row, col = divmod(marker_id-start, cols)
            x, y = col*(size+gap), row*(size+gap)
            # Canonical OpenCV order is TL,TR,BR,BL. A Kalibr printed tag is rotated 180°.
            points = np.array([[x,y+size,0], [x+size,y+size,0],
                               [x+size,y,0], [x,y,0]], dtype=np.float64)
            self.objects[marker_id] = np.roll(points, -(rotation//90), axis=0)

    def correspondences(self, image, camera_matrix, distortion, ids, corners, params, limits):
        objects = np.concatenate([self.objects[i] for i in ids])
        pixels = np.concatenate([c.reshape(4,2) for c in corners]).astype(np.float64)
        if len(pixels) < limits.get("min_marker_corners", 32):
            raise ValueError(f"有效码块角点只有 {len(pixels)} 个，至少需要 {limits.get('min_marker_corners',32)} 个")
        start = self.config.get("first_marker_id", 0)
        indices = [(i-start)*4+j for i in ids for j in range(4)]
        return objects, pixels, {"corner_ids":indices}


TARGETS = {"charuco": CharucoTarget, "aprilgrid": AprilGridTarget}


def create_target(config):
    family = config.get("family")
    if family not in TARGETS:
        raise ValueError("不支持的标定板类型：" + str(family))
    return TARGETS[family](config)
