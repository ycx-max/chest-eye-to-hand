"""Shared collision-checked motion primitives; workflows own their task policies."""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ..planning.planner import RRTConnect
from ..planning.trajectory import parameterize_scaled, validate
from ..planning.sampler import ik
from ..calibration.capture import settle

class ManualMotion:
    def move(self, q):
        self.guard()
        state = self.hw.motion.ready()
        start = np.array([state.positions[n] for n in self.names])
        settings = self.cfg["motion"]
        planner = RRTConnect(self.lower, self.upper, resolution=settings["collision_joint_step_rad"],
                             timeout=settings["planning_timeout_s"])
        valid = lambda x: self.check_q(x, state.positions, vision=True)
        path = planner.plan(start, q, valid, self.guard)
        trajectory = parameterize_scaled(self.names, path, settings,
                                         self.hw.model.velocity_limits(self.names))
        validate(trajectory, self.lower, self.upper, valid, self.guard, settings["collision_joint_step_rad"])
        if self.session:
            self.sequence += 1
            self.session.trajectory(self.sequence, trajectory, {
                "joint_step_rad": settings["collision_joint_step_rad"],
                "clearance_m": self.scene.margin, "scope": "robot_self",
                "method": "sampled_convex_hulls_with_exact_wrist_pairs",
                "joint_range": "hardware_limits", "speed_scale": settings.get("speed_scale",1.),
                "joint_lower_rad": self.lower, "joint_upper_rad": self.upper})
        try:
            self.hw.motion.execute(trajectory, self.guard)
        except Exception as error:
            raise RuntimeError("运动执行中断：" + str(error)) from error
        settle(self.hw, self.names, q, self.guard)

    def jog_loop(self):
        mapping = {"w": (0,1), "s": (0,-1), "a": (1,1), "d": (1,-1), "q": (2,1), "e": (2,-1),
                   "i": (3,1), "k": (3,-1), "j": (4,1), "l": (4,-1), "u": (5,1), "o": (5,-1)}
        while self.jog_key in mapping and time.monotonic() < self.jog_deadline:
            self.guard()
            axis, sign = mapping[self.jog_key]
            state = self.hw.state.snapshot()
            current = np.array([state.positions[n] for n in self.names])
            goal = self.hw.model.fk(state.positions, self.tip, self.reference)
            if axis < 3:
                goal[axis,3] += sign * .003
            else:
                rotation = np.zeros(3)
                rotation[axis-3] = sign * np.radians(1.)
                goal[:3,:3] = Rotation.from_rotvec(rotation).as_matrix() @ goal[:3,:3]
            candidates = ik(self.hw.model, state.positions, self.names, self.tip, self.reference,
                            goal, self.lower, self.upper, [current], self.guard)
            if not candidates:
                raise ValueError("当前方向无可达逆解")
            self.move(candidates[0])
