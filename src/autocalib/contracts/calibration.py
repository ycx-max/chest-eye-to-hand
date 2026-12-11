"""A calibration mode owns geometry and estimation, never hardware transport."""
from abc import ABC, abstractmethod

class CalibrationMode(ABC):
    name: str
    display_name: str
    setup_instructions: str
    camera_attachment: str  # "end_effector" or "reference"
    requires_held_board: bool
    initialized: bool = False

    @abstractmethod
    def initialize(self, T_reference_ee, T_reference_camera_nominal, T_camera_board): ...

    @abstractmethod
    def predict_board(self, T_reference_ee): ...

    @abstractmethod
    def target_ee(self, T_camera_board_goal): ...

    @abstractmethod
    def solve(self, robot_poses, board_observations): ...

    @abstractmethod
    def update(self, result): ...

    @abstractmethod
    def extrinsic_change(self, result): ...

    @abstractmethod
    def camera_parent(self, arm_config): ...

    def held_board_transform(self):
        raise NotImplementedError("当前模式没有机械臂夹持的标定板")
