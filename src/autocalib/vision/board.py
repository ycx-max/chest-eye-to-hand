import cv2
import numpy as np

from ..math3d import transform
from .geometry import board_outline
from .targets import create_target


class Board:
    def __new__(cls, config, limits):
        if config.get("family") == "checkerboard":
            from .checkerboard_adapter import CheckerboardAdapter
            return CheckerboardAdapter(config, limits)
        return super().__new__(cls)

    def __init__(self, config, limits):
        self.limits, self.config = limits, dict(config)
        self.family = config["family"]
        self.target = create_target(config)
        self.board, self.ids = self.target.board, self.target.ids
        self.label = self.target.label
        self.params = cv2.aruco.DetectorParameters()
        self.params.markerBorderBits = self.target.border_bits
        self.params.cornerRefinementMethod = (cv2.aruco.CORNER_REFINE_SUBPIX
            if self.family == "charuco" else cv2.aruco.CORNER_REFINE_NONE)
        self.detector = cv2.aruco.ArucoDetector(self.target.dictionary, self.params)

    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        scale = self.target.scale
        enlarged = (cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    if scale != 1 else gray)
        corners, ids, _ = self.detector.detectMarkers(enlarged)
        # Resize is for decoding only. Every observation and quality limit uses original pixels.
        if scale != 1:
            corners = [(c + .5)/scale - .5 for c in corners]
        if self.family == "aprilgrid" and corners:
            refined = []
            for corner in corners:
                c = np.asarray(corner, dtype=np.float32).reshape(-1,1,2).copy()
                cv2.cornerSubPix(gray, c, (3,3), (-1,-1),
                                (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.01))
                refined.append(c.reshape(1,4,2))
            corners = refined
        if ids is None:
            return [], []
        pairs = [(int(i), c) for c, i in zip(corners, ids.ravel()) if int(i) in self.ids]
        if len({i for i, _ in pairs}) != len(pairs):
            raise ValueError('同一编码出现多次，请让相机只看到当前标定板')
        return [i for i, _ in pairs], [c for _, c in pairs]

    def estimate(self, image, camera):
        ids, corners = self.detect(image)
        if not ids:
            raise ValueError(f"未识别到与当前板型匹配的编码（{self.label}）；请核对板型、编码字典及图像清晰度")
        min_edge = max(self.limits["min_tag_edge_pixels"], self.config.get("min_tag_edge_pixels", 0))
        edges = [np.linalg.norm(np.roll(c.reshape(4, 2), -1, axis=0)-c.reshape(4, 2), axis=1)
                 for c in corners]
        good = [(i, c) for i, c, edge in zip(ids, corners, edges)
                if min(edge) >= min_edge]
        if len(good) < self.limits['min_tags']:
            raise ValueError(f"已识别 {len(ids)} 个编码，其中原图边长至少 {min_edge:g} 像素的只有 {len(good)} 个，至少需要 {self.limits['min_tags']} 个；请靠近或改善清晰度")
        ids, corners = zip(*good)
        k = np.asarray(camera['k'], dtype=np.float64).reshape(3, 3)
        d = np.asarray(camera['d'], dtype=np.float64)
        objects, pixels, identities = self.target.correspondences(
            image, k, d, ids, corners, self.params, self.limits)
        height, width = image.shape[:2]
        hull_fraction = cv2.contourArea(cv2.convexHull(pixels.astype(np.float32))) / (height*width)
        if hull_fraction < self.limits['min_hull_fraction']:
            raise ValueError(f'标定板角点仅覆盖画面 {hull_fraction:.1%}，请靠近或让更多标定板入画')
        result = cv2.solvePnPGeneric(objects, pixels, k, d, flags=cv2.SOLVEPNP_IPPE)
        solutions = []
        for rvec, tvec in zip(result[1], result[2]):
            rotation = cv2.Rodrigues(rvec)[0]
            if np.min((objects @ rotation.T + tvec.reshape(3))[:, 2]) <= 0:
                continue
            projected = cv2.projectPoints(objects, rvec, tvec, k, d)[0].reshape(-1, 2)
            error = np.linalg.norm(projected-pixels, axis=1)
            solutions.append((float(np.sqrt(np.mean(error**2))), rvec, tvec))
        solutions.sort(key=lambda x: x[0])
        if not solutions:
            raise ValueError('无法得到有效板位姿')
        if len(solutions) > 1 and solutions[1][0]-solutions[0][0] < self.limits['min_planar_solution_gap_px']:
            raise ValueError('平面位姿有歧义，请稍改变手腕倾斜角度')
        _, rvec, tvec = solutions[0]
        rvec, tvec = cv2.solvePnPRefineLM(objects, pixels, k, d, rvec, tvec)
        rotation = cv2.Rodrigues(rvec)[0]
        if np.min((objects @ rotation.T + tvec.reshape(3))[:, 2]) <= 0:
            raise ValueError('优化后的板位姿无效')
        projected = cv2.projectPoints(objects, rvec, tvec, k, d)[0].reshape(-1, 2)
        error = np.linalg.norm(projected-pixels, axis=1)
        rms, maximum = float(np.sqrt(np.mean(error**2))), float(error.max())
        if rms > self.limits['max_reprojection_rms_px'] or maximum > self.limits['max_corner_error_px']:
            raise ValueError(f'板角点误差偏大：RMS {rms:.2f}px / 最大 {maximum:.2f}px；检查板尺寸、打印平整度、内参和清晰度')
        outline = cv2.projectPoints(board_outline(self.config), rvec, tvec, k, d)[0].reshape(-1,2)
        return {
            'family': self.family, 'ids': list(ids), **identities,
            'object_corners': objects.tolist(),
            'outline_image_corners': outline.tolist(),
            'board_coordinate_convention': self.target.coordinate_convention,
            'image_corners': pixels.tolist(),
            'T_camera_board': transform(rotation, tvec).tolist(),
            'reprojection_rms_px': rms, 'max_corner_error_px': maximum,
            'hull_fraction': hull_fraction,
        }

    def annotate(self, image):
        preview = image.copy()
        if preview.ndim == 2:
            preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        ids, corners = self.detect(image)
        if ids:
            cv2.aruco.drawDetectedMarkers(preview, corners, np.asarray(ids, dtype=np.int32))
        cv2.putText(preview, f'{"AprilGrid" if self.family == "aprilgrid" else "ChArUco"} markers: {len(ids)}', (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0), 2)
        return preview, ids
