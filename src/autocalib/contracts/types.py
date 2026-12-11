from dataclasses import dataclass
from typing import Mapping
import numpy as np

@dataclass(frozen=True)
class Capabilities:
    timed_trajectory: bool
    quintic: bool
    cancel: bool
    stop_mode: str
    clock: str = "ROS_SYSTEM_TIME"

@dataclass(frozen=True)
class Snapshot:
    positions: Mapping[str,float]
    stamp: float
    received: float
    velocities: Mapping[str,float]

@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    intrinsics: dict
    stamp: float
    received: float

@dataclass(frozen=True)
class Trajectory:
    names: tuple[str,...]
    positions: np.ndarray
    times: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray

    def validate(self):
        shape=(len(self.times),len(self.names))
        if not self.names or len(set(self.names))!=len(self.names):raise ValueError("关节名称为空或重复")
        if len(self.times)<2 or self.times[0]!=0 or np.any(np.diff(self.times)<=0) or not np.isfinite(self.times).all():raise ValueError("轨迹时间无效")
        for a in (self.positions,self.velocities,self.accelerations):
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError("轨迹维度错误或含非有限值")
