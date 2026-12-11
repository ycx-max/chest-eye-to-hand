"""Bridge the physical DFOptix detector into the source workflow contract."""
import cv2
import numpy as np
from .checkerboard import Checkerboard
from .geometry import board_outline, board_size

class CheckerboardAdapter:
    def __init__(self, config, limits):
        board_size(config)
        self.config, self.limits = dict(config), limits
        self.family = "checkerboard"
        self.label = f"{config.get('model', '棋盘')} · {config['cols']-1}×{config['rows']-1} 内角点"
        self.core = Checkerboard({
            "columns":config["cols"], "rows":config["rows"],
            "square_m":config["square_length_m"],
            "max_rms_px":limits["max_reprojection_rms_px"],
            "min_square_px":config.get("min_square_px",7),
            "orientation_min_contrast":config.get("orientation_min_contrast",35)})
        self.ids = set(range(len(self.core.objects)))

    def estimate(self, image, camera):
        obs = self.core.estimate(image, camera)
        pixels = np.array(obs["points_px"])
        hull = cv2.contourArea(cv2.convexHull(pixels.astype(np.float32)))/(image.shape[0]*image.shape[1])
        if hull < self.limits["min_hull_fraction"]:
            raise ValueError("棋盘在画面中太小，请靠近")
        t = np.array(obs["T_camera_board"])
        k = np.array(camera["k"], dtype=float).reshape(3,3)
        d = np.array(camera["d"], dtype=float)
        rvec = cv2.Rodrigues(t[:3,:3])[0]
        outline = cv2.projectPoints(board_outline(self.config), rvec, t[:3,3], k, d)[0].reshape(-1,2)
        if np.any(outline < 2) or np.any(outline > [camera["width"]-3,camera["height"]-3]):
            raise ValueError("150 mm 标定板外缘需要完整入画")
        projected = cv2.projectPoints(self.core.objects,rvec,t[:3,3],k,d)[0].reshape(-1,2)
        maximum = float(np.linalg.norm(projected-pixels,axis=1).max())
        if maximum > self.limits["max_corner_error_px"]:
            raise ValueError("棋盘角点最大重投影误差超限")
        return {**obs,"family":self.family,"ids":obs["corner_ids"],
                "image_corners":obs["points_px"],"object_corners":self.core.objects.tolist(),
                "outline_image_corners":outline.tolist(),"hull_fraction":hull,
                "max_corner_error_px":maximum,
                "board_coordinate_convention":"正面黑色左上格对应的第一个内角点为原点；X沿12格方向，Y沿9格方向，Z按右手系"}

    def annotate(self, image):
        # Preview never performs expensive detection or changes acquisition state.
        return image.copy(), []
