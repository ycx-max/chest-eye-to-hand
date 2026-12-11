"""Geometry for fixed-camera and wrist-camera calibration."""
import numpy as np
from ..contracts.calibration import CalibrationMode
from ..math3d import inverse, distance
from .solver import compute, validate_transform

class EyeInHand(CalibrationMode):
    name = "eye_in_hand"
    display_name = "眼在手上"
    setup_instructions = "将标定板固定在外部，保持空夹爪。用腕部相机把完整标定图案移入红框，再确认开始；采集期间保持板子、腰部和底盘不动。"
    camera_attachment = "end_effector"
    requires_held_board = False

    def __init__(self):
        self.initialized = False
        self.T_ee_camera = None
        self.T_reference_board = None

    def initialize(self, T_reference_ee, T_reference_camera_nominal, T_camera_board):
        b, c, o = map(validate_transform, (T_reference_ee, T_reference_camera_nominal, T_camera_board))
        self.T_ee_camera = inverse(b) @ c
        self.T_reference_board = c @ o
        self.initialized = True

    def _ready(self):
        if not self.initialized:
            raise ValueError("尚未建立相机安装与固定标定板的初始关系")

    def predict_board(self, T_reference_ee):
        self._ready()
        return inverse(validate_transform(T_reference_ee) @ self.T_ee_camera) @ self.T_reference_board

    def target_ee(self, T_camera_board_goal):
        self._ready()
        return self.T_reference_board @ inverse(validate_transform(T_camera_board_goal)) @ inverse(self.T_ee_camera)

    def solve(self, robot_poses, board_observations):
        return compute(robot_poses, board_observations, [], [], mode=self.name)

    def update(self, result):
        if result.get("mode") != self.name:
            raise ValueError("标定结果模式不匹配")
        x = validate_transform(result["T_ee_camera"])
        y = validate_transform(result["T_reference_board"])
        self.T_ee_camera, self.T_reference_board = x.copy(), y.copy()
        self.initialized = True

    def extrinsic_change(self, result):
        self._ready()
        return distance(self.T_ee_camera, validate_transform(result["T_ee_camera"]))

    def camera_parent(self, arm_config):
        return arm_config["end_effector_frame"]



class EyeToHand(CalibrationMode):
    name = "eye_to_hand"
    display_name = "眼在手外"
    setup_instructions = "固定相机观察右臂夹持的标定板。保持头部、腰部和另一臂固定；先确认装夹包络，将整块标定板移入红框后开始。"
    camera_attachment = "reference"
    requires_held_board = True

    def __init__(self):
        self.initialized = False
        self.T_reference_camera = None
        self.T_ee_board = None

    def initialize(self, T_reference_ee, T_reference_camera_nominal, T_camera_board):
        robot, camera, board = map(validate_transform,
                                  (T_reference_ee, T_reference_camera_nominal, T_camera_board))
        self.T_reference_camera = camera.copy()
        self.T_ee_board = inverse(robot) @ camera @ board
        self.initialized = True

    def _ready(self):
        if not self.initialized:
            raise ValueError("请先识别手腕上的标定板以建立初始关系")

    def predict_board(self, T_reference_ee):
        self._ready()
        return inverse(self.T_reference_camera) @ validate_transform(T_reference_ee) @ self.T_ee_board

    def target_ee(self, T_camera_board_goal):
        self._ready()
        return self.T_reference_camera @ validate_transform(T_camera_board_goal) @ inverse(self.T_ee_board)

    def solve(self, robot_poses, board_observations):
        return compute(robot_poses, board_observations, [], [], mode=self.name)

    def update(self, result):
        if result.get("mode") != self.name:
            raise ValueError("标定结果模式不匹配")
        camera = validate_transform(result["T_reference_camera"])
        board = validate_transform(result["T_ee_board"])
        self.T_reference_camera, self.T_ee_board = camera.copy(), board.copy()
        self.initialized = True

    def extrinsic_change(self, result):
        self._ready()
        return distance(self.T_reference_camera, validate_transform(result["T_reference_camera"]))

    def camera_parent(self, arm_config):
        return arm_config["reference_frame"]

    def held_board_transform(self):
        self._ready()
        return self.T_ee_board.copy()


MODE_REGISTRY = {"eye_in_hand": EyeInHand, "eye_to_hand": EyeToHand}
RESERVED_MODES = {}

def create_mode(name):
    if name in MODE_REGISTRY:
        return MODE_REGISTRY[name]()
    if name in RESERVED_MODES:
        raise ValueError("眼在手外为后续扩展入口，本轮暂未开放；请使用 eye_in_hand")
    raise ValueError("未知标定模式：" + str(name))
