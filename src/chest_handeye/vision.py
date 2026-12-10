"""ChArUco detection and planar pose estimation for the fixed camera."""
from pathlib import Path
import cv2
import numpy as np
from .geometry import make_transform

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

class Board:
    def __new__(cls, config):
        kind = config.get('type', 'charuco')
        if kind == 'checkerboard':
            from .checkerboard import Checkerboard
            return Checkerboard(config)
        if kind != 'charuco':
            raise ValueError('不支持的标定板类型：' + str(kind))
        return super().__new__(cls)

    def __init__(self, config):
        self.config = dict(config)
        columns, rows = int(config["columns"]), int(config["rows"])
        square, marker = float(config["square_m"]), float(config["marker_m"])
        if columns < 3 or rows < 3 or not np.isfinite([square, marker]).all() or not 0 < marker < square:
            raise ValueError("ChArUco 尺寸无效")
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config["dictionary"]))
        self.board = cv2.aruco.CharucoBoard((columns, rows), square, marker, self.dictionary)
        self.board.setLegacyPattern(False)
        parameters = cv2.aruco.DetectorParameters()
        # ChArUco refines chessboard intersections itself. Refining marker
        # edges first can bias them toward nearby chessboard boundaries.
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, parameters)
        self.ids = set(map(int, self.board.getIds().ravel()))

    def markers(self, image):
        corners, ids, _ = self.detector.detectMarkers(image)
        if ids is None:
            return [], None
        selected = [(c, int(i)) for c, i in zip(corners, ids.ravel()) if int(i) in self.ids]
        if not selected:
            return [], None
        values = [i for _, i in selected]
        if len(values) != len(set(values)):
            raise ValueError("画面中有重复标记，请只保留一块标定板")
        return [c for c, _ in selected], np.array(values, dtype=np.int32).reshape(-1, 1)

    def estimate(self, image, intrinsics):
        if image.shape[:2] != (intrinsics["height"], intrinsics["width"]):
            raise ValueError("图像尺寸与 CameraInfo 不一致")
        camera = np.asarray(intrinsics["k"], dtype=float).reshape(3, 3)
        distortion = np.asarray(intrinsics["d"], dtype=float)
        if not np.isfinite(camera).all() or not np.isfinite(distortion).all() or min(camera[0, 0], camera[1, 1]) <= 0:
            raise ValueError("相机内参无效")
        corners, ids = self.markers(image)
        if ids is None:
            raise ValueError("尚未看见 ChArUco 标定板")
        parameters = cv2.aruco.CharucoParameters()
        parameters.cameraMatrix = camera
        parameters.distCoeffs = distortion
        detector = cv2.aruco.CharucoDetector(self.board, parameters)
        points, identities, _, _ = detector.detectBoard(image, markerCorners=corners, markerIds=ids)
        if points is None or len(points) < self.config["min_corners"]:
            raise ValueError("有效 ChArUco 角点不足")
        objects, pixels = self.board.matchImagePoints(points, identities)
        objects = np.asarray(objects, dtype=np.float64).reshape(-1, 3)
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if np.linalg.matrix_rank(objects[:, :2] - objects[:, :2].mean(axis=0)) < 2:
            raise ValueError("角点共线，请让更多标定板进入画面")
        pose, rms = planar_pose(objects, pixels, camera, distortion, self.config["max_rms_px"])
        return {"T_camera_board": pose.tolist(), "corner_count": len(objects),
                "reprojection_rms_px": rms, "points_px": pixels.tolist(), "charuco_ids": identities.ravel().tolist()}

    def preview(self, image):
        output = image.copy()
        corners, ids = self.markers(image)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(output, corners, ids)
        return output

    def generate(self, path):
        width = round(self.config["columns"] * self.config["square_m"] * 8000)
        height = round(self.config["rows"] * self.config["square_m"] * 8000)
        pattern = self.board.generateImage((width, height), marginSize=0, borderBits=1)
        image = cv2.copyMakeBorder(pattern, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise OSError("无法写入标定板图案")
        return image
