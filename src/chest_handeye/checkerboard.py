"""Full-board checkerboard detection with a consistent, colour-defined origin."""
import cv2
import numpy as np


class Checkerboard:
    def __init__(self, config):
        self.config = dict(config)
        self.columns, self.rows = int(config['columns']), int(config['rows'])
        self.square = float(config['square_m'])
        if min(self.columns, self.rows) < 4 or not np.isfinite(self.square) or self.square <= 0:
            raise ValueError('棋盘格尺寸无效')
        # Without a coded marker, equal parity leaves a genuine 180-degree ambiguity.
        if self.columns % 2 == self.rows % 2:
            raise ValueError('无编码棋盘格需要一边奇数格、另一边偶数格，以固定角点方向')
        self.pattern = (self.columns - 1, self.rows - 1)
        self.grid = np.stack(np.meshgrid(np.arange(self.pattern[0]),
                                         np.arange(self.pattern[1])), axis=-1).reshape(-1, 2).astype(float)
        self.objects = np.column_stack((self.grid * self.square, np.zeros(len(self.grid))))

    def _find(self, gray):
        if int(gray.max()) - int(gray.min()) < self.config.get('orientation_min_contrast', 35):
            return False, None
        # Upsampling (ACCURACY) can miss small rotated cells on some OpenCV
        # versions; try the native-resolution SB result first.
        found, corners = cv2.findChessboardCornersSB(gray, self.pattern, flags=0)
        if found:
            return found, corners
        return cv2.findChessboardCornersSB(
            gray, self.pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_EXHAUSTIVE)

    @staticmethod
    def _project(points, homography):
        return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(-1, 1, 2),
                                       homography).reshape(-1, 2)

    def _sample(self, gray, homography, points):
        # Five interior samples avoid making the origin depend on one noisy pixel.
        offsets = np.array([[0, 0], [-.12, 0], [.12, 0], [0, -.12], [0, .12]])
        projected = self._project(np.asarray(points)[:, None, :] + offsets, homography)
        height, width = gray.shape
        if (not np.isfinite(projected).all() or np.any(projected[:, 0] < 1)
                or np.any(projected[:, 0] > width - 2) or np.any(projected[:, 1] < 1)
                or np.any(projected[:, 1] > height - 2)):
            raise ValueError('棋盘格图案及周围白边需要完整入画')
        values = cv2.remap(gray, projected[:, 0].astype(np.float32).reshape(-1, 1),
                           projected[:, 1].astype(np.float32).reshape(-1, 1),
                           cv2.INTER_LINEAR).reshape(-1, len(offsets))
        return np.median(values, axis=1)

    def canonicalize(self, gray, corners):
        grid = np.asarray(corners, float).reshape(self.pattern[1], self.pattern[0], 2).copy()
        dx, dy = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
        cross = dx[0] * dy[1] - dx[1] * dy[0]
        if not np.isfinite(cross) or abs(cross) < 1:
            raise ValueError('棋盘格方向退化')
        if cross < 0:
            grid = grid[::-1].copy()
        spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                      np.linalg.norm(np.diff(grid, axis=1), axis=2).min())
        if spacing < self.config.get('min_square_px', 6):
            raise ValueError('棋盘格在图像中过小或倾斜过大')

        cx, cy = np.meshgrid(np.arange(-1, self.pattern[0]), np.arange(-1, self.pattern[1]))
        cells = np.column_stack((cx.ravel() + .5, cy.ravel() + .5))
        black = (cx.ravel() + cy.ravel()) % 2 == 0

        def colours(value):
            h, _ = cv2.findHomography(self.grid, value.reshape(-1, 2), 0)
            if h is None or not np.isfinite(h).all():
                raise ValueError('无法核对棋盘格方向')
            levels = self._sample(gray, h, cells)
            dark, light = float(np.median(levels[black])), float(np.median(levels[~black]))
            return h, levels, dark, light

        homography, levels, dark, light = colours(grid)
        if light < dark:
            grid = grid[::-1, ::-1].copy()
            homography, levels, dark, light = colours(grid)
        if light - dark < self.config.get('orientation_min_contrast', 35):
            raise ValueError('棋盘格黑白对比不足，无法确定角点编号')
        middle = (light + dark) / 2
        agreement = (levels < middle) == black
        corner_cells = [0, self.columns - 1, -self.columns, -1]
        if agreement.mean() < .94 or not agreement[corner_cells].all():
            raise ValueError('棋盘格有遮挡、反光或黑白排列不匹配')

        # Verify the white surround too: do not accept an 11x8 sub-grid of a larger board.
        xs, ys = np.arange(self.columns) - .5, np.arange(self.rows) - .5
        borders = [
            np.column_stack((xs, np.full(len(xs), -1.30))),
            np.column_stack((xs, np.full(len(xs), self.pattern[1] + .30))),
            np.column_stack((np.full(len(ys), -1.30), ys)),
            np.column_stack((np.full(len(ys), self.pattern[0] + .30), ys)),
        ]
        for border in borders:
            if np.mean(self._sample(gray, homography, border) > middle) < .85:
                raise ValueError('棋盘格边界不完整或格数不匹配，请保留四周白边')
        return grid.reshape(-1, 2), {
            'origin': 'first_inner_corner_black_upper_left_front_face',
            'contrast': light - dark,
            'cell_agreement': float(agreement.mean()),
            'minimum_square_px': float(spacing),
        }, homography

    def _find_rectified(self, gray, hint):
        # The hint only defines a search warp. All returned corners are measured
        # again in THIS frame, mapped back, and checked on the original pixels.
        try:
            hint=np.asarray(hint,dtype=np.float64).reshape(-1,2)
            if hint.shape!=self.grid.shape or not np.isfinite(hint).all():return False,None
            h,_=cv2.findHomography(self.grid,hint,0)
            if h is None or np.linalg.cond(h)>1e8:return False,None
            normal=np.array([[20.,0.,40.],[0.,20.,40.],[0.,0.,1.]])
            warp=normal@np.linalg.inv(h)
            patch=cv2.warpPerspective(gray,warp,((self.pattern[0]+3)*20,(self.pattern[1]+3)*20),borderValue=255)
            found,corners=cv2.findChessboardCornersSB(patch,self.pattern,flags=0)
            if not found or corners is None:return False,None
            raw=cv2.perspectiveTransform(corners.astype(np.float64),np.linalg.inv(warp)).astype(np.float32)
            if np.any(raw[:,:,0]<3) or np.any(raw[:,:,0]>gray.shape[1]-4) or np.any(raw[:,:,1]<3) or np.any(raw[:,:,1]>gray.shape[0]-4):return False,None
            raw=cv2.cornerSubPix(gray,raw,(2,2),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,40,.001))
            return True,raw
        except (cv2.error,ValueError,np.linalg.LinAlgError):return False,None

    def estimate(self, image, intrinsics):
        return self._estimate(image,intrinsics,check_duplicates=True)

    def estimate_tracking(self, image, intrinsics):
        if getattr(self,'_last_points',None) is None:raise ValueError('实时跟踪缺少已验证角点')
        result=self._estimate(image,intrinsics,check_duplicates=False)
        result['purpose']='monitor_only'
        return result

    def _estimate(self, image, intrinsics, check_duplicates=True):
        from .vision import planar_pose
        if image.shape[:2] != (intrinsics['height'], intrinsics['width']):
            raise ValueError('图像尺寸与 CameraInfo 不一致')
        camera = np.asarray(intrinsics['k'], float).reshape(3, 3)
        distortion = np.asarray(intrinsics['d'], float)
        if not np.isfinite(camera).all() or not np.isfinite(distortion).all() or min(camera[0, 0], camera[1, 1]) <= 0:
            raise ValueError('相机内参无效')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        hint = getattr(self, '_last_points', None)
        found,corners=self._find_rectified(gray,hint) if hint is not None else (False,None)
        search_method='rectified_current_frame' if found else 'native_SB'
        if not found:found,corners=self._find(gray)
        if (not found or corners is None) and hint is not None:
            # Search the SAME raw frame locally, then validate on the full image.
            x0,y0=np.maximum(0,np.floor(hint.min(axis=0)).astype(int)-80)
            x1,y1=np.minimum([gray.shape[1],gray.shape[0]],np.ceil(hint.max(axis=0)).astype(int)+80)
            if x1>x0 and y1>y0:
                found,corners=self._find(gray[y0:y1,x0:x1])
                if found and corners is not None:corners=corners+np.array([x0,y0],dtype=corners.dtype)
        if not found or corners is None or len(corners) != len(self.grid):
            raise ValueError('尚未完整识别 11×8 内角点，请让整块棋盘格清晰入画'
                             if self.pattern == (11, 8) else '尚未完整识别棋盘格内角点')
        pixels, orientation, homography = self.canonicalize(gray, corners)

        if check_duplicates:
            masked = gray.copy()
            outline = self._project([[-1.8, -1.8], [self.pattern[0] + .8, -1.8],
                                     [self.pattern[0] + .8, self.pattern[1] + .8],
                                     [-1.8, self.pattern[1] + .8]], homography)
            cv2.fillConvexPoly(masked, np.rint(outline).astype(np.int32), 255)
            duplicate, _ = self._find(masked)
            if duplicate:
                raise ValueError('画面中有多块同规格棋盘格，请只保留本轮标定板')

        pose, rms = planar_pose(self.objects, pixels, camera, distortion, self.config['max_rms_px'])
        self._last_points=pixels.copy()
        return {'T_camera_board': pose.tolist(), 'corner_count': len(pixels),
                'reprojection_rms_px': rms, 'points_px': pixels.tolist(),
                'corner_ids': list(range(len(pixels))), 'pattern_type': 'checkerboard',
                'orientation': orientation, 'search_method': search_method}

    def preview(self, image):
        # Heavy full-board detection runs only for an observation. Keep the live
        # camera preview responsive even when the target is absent or occluded.
        return image.copy()

    def generate(self, path):
        raise ValueError('当前配置为 DFOptix 实物棋盘格；请使用实物板，不生成替代打印板')
