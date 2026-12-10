"""ROS 2 transport using the installed robot message and controller contracts."""
import collections
import os
import socket
import threading
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .model import Model


class Robot:
    def __init__(self, config):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import Image, CameraInfo, JointState
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage
        from anyverse_robot_msgs.msg import JointGroupState, GripperState, RobotInfo
        from control_msgs.msg import JointTrajectoryControllerState
        from action_msgs.msg import GoalStatusArray

        if socket.gethostname() != config["robot"]["hostname"]:
            raise RuntimeError("当前机器人主机名与配置不一致")
        if int(os.environ.get("ROS_DOMAIN_ID", -1)) != config["robot"]["domain"]:
            raise RuntimeError("ROS Domain 与配置不一致")
        self.config = config
        self.lock = threading.RLock()
        self.command_lock = threading.RLock()
        self.history = collections.deque(maxlen=1000)
        self.groups, self.controllers, self.grippers, self.actions = {}, {}, {}, {}
        self.image, self.intrinsics, self.description = None, None, None
        self.static = {}
        self.last_static_changed = time.monotonic()
        self.error = None
        self.closed = False
        self.goal = None
        self.pending = None
        self.motion_terminal = True
        self.terminal_goal_ids = collections.deque(maxlen=256)
        self.clients = {}
        self.gripper_controls, self.gripper_caps = {}, {}
        rclpy.init()
        self.ros = rclpy
        self.node = rclpy.create_node("chest_handeye")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(String, "/robot_description", self.on_description, durable)
        self.node.create_subscription(RobotInfo, "/robot_info", self.on_robot_info, durable)
        self.node.create_subscription(TFMessage, "/tf_static", self.on_tf, durable)
        self.node.create_subscription(JointState, config["robot"]["joint_topic"], self.on_joints, qos_profile_sensor_data)
        self.node.create_subscription(Image, config["robot"]["image_topic"], self.on_image, qos_profile_sensor_data)
        self.node.create_subscription(CameraInfo, config["robot"]["info_topic"], self.on_info, qos_profile_sensor_data)
        for group in ("left_arm", "right_arm", "waist", "head"):
            self.node.create_subscription(JointGroupState, "/" + group + "/joint_group_state",
                lambda msg, key=group: self.groups.update({key: (msg, time.monotonic())}), qos_profile_sensor_data)
        for arm in ("left", "right"):
            self.node.create_subscription(GripperState, "/" + arm + "_gripper/gripper_state",
                lambda msg, key=arm: self.grippers.update({key: (msg, time.monotonic())}), qos_profile_sensor_data)
            self.node.create_subscription(JointTrajectoryControllerState, "/" + arm + "_arm_trajectory_controller/controller_state",
                lambda msg, key=arm: self.controllers.update({key: (msg, time.monotonic())}), qos_profile_sensor_data)
            for action in ("/" + arm + "_arm_trajectory_controller/follow_joint_trajectory",
                           "/" + arm + "_gripper/gripper_command", "/" + arm + "_gripper/grasp"):
                self.node.create_subscription(GoalStatusArray, action + "/_action/status",
                    lambda msg, key=action: self.actions.update({key: [(bytes(s.goal_info.goal_id.uuid), s.status) for s in msg.status_list]}),
                    durable)
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 12
        camera_frame = config["robot"]["camera_frame"]
        while time.monotonic() < deadline:
            if (self.description and self.history and self.image is not None and camera_frame in self.static
                    and time.monotonic() - self.last_static_changed >= 1.5):
                break
            time.sleep(.05)
        try:
            if not self.description:
                raise RuntimeError("未收到机器人 URDF")
            tree = ET.fromstring(self.description)
            links = {x.get("name") for x in tree.findall("link")}
            pending = dict(self.static)
            for _ in range(len(pending) + 1):
                for child, (parent, matrix) in sorted(pending.items()):
                    if child in links:
                        del pending[child]
                    elif parent in links:
                        ET.SubElement(tree, "link", name=child)
                        joint = ET.SubElement(tree, "joint", name="eth_static_" + child, type="fixed")
                        ET.SubElement(joint, "parent", link=parent)
                        ET.SubElement(joint, "child", link=child)
                        ET.SubElement(joint, "origin", xyz=" ".join(map(str, matrix[:3, 3])),
                            rpy=" ".join(map(str, Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz"))))
                        links.add(child)
                        del pending[child]
            self.model = Model(ET.tostring(tree, encoding="unicode"))
            if camera_frame not in self.model.links or not self.model.rigidly_connected(camera_frame, config["robot"]["reference"]):
                raise RuntimeError("胸部相机与所选参考坐标系必须刚性连接")
        except Exception:
            self.close()
            raise

    def spin(self):
        try:
            self.executor.spin()
        except Exception as error:
            if not self.closed:
                self.error = str(error)

    def on_robot_info(self, msg):
        keys = ('min_width', 'max_width', 'min_speed', 'max_speed', 'min_force', 'max_force')
        for role in msg.roles:
            if role.kind == 'gripper' and role.role in ('left_gripper', 'right_gripper'):
                self.gripper_caps[role.role.removesuffix('_gripper')] = {
                    **{k: float(getattr(role, k)) for k in keys},
                    'features': list(role.features), 'model': role.model}

    def on_description(self, msg):
        self.description = msg.data

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_tf(self, msg):
        for item in msg.transforms:
            p, q = item.transform.translation, item.transform.rotation
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            matrix[:3, 3] = [p.x, p.y, p.z]
            previous=self.static.get(item.child_frame_id)
            if previous is None or previous[0]!=item.header.frame_id or not np.array_equal(previous[1],matrix):
                self.last_static_changed=time.monotonic()
            self.static[item.child_frame_id] = (item.header.frame_id, matrix)

    def on_joints(self, msg):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        record = {"positions": dict(zip(msg.name, msg.position)),
                  "velocities": dict(zip(msg.name, msg.velocity)),
                  "stamp": self.stamp(msg), "received": time.monotonic()}
        with self.lock:
            self.history.append(record)

    def on_info(self, msg):
        if msg.distortion_model not in ("plumb_bob", "rational_polynomial"):
            self.error = "相机畸变模型不受支持"
            return
        self.intrinsics = {"frame": msg.header.frame_id, "width": msg.width, "height": msg.height,
                           "k": list(msg.k), "d": list(msg.d)}

    def on_image(self, msg):
        if msg.header.frame_id != self.config["robot"]["camera_frame"]:
            self.error = "图像坐标系与胸部相机配置不一致"
            return
        if msg.encoding not in ("rgb8", "bgr8", "mono8"):
            self.error = "图像编码不受支持"
            return
        channels = 1 if msg.encoding == "mono8" else 3
        image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        image = image[:, :msg.width * channels].reshape(msg.height, msg.width, channels).copy()
        if channels == 1:
            image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif msg.encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        self.image = (image, self.stamp(msg), time.monotonic())

    def snapshot(self):
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            if not self.history:
                raise RuntimeError("等待机器人关节反馈")
            record = self.history[-1]
        now = time.monotonic()
        ros_now = self.node.get_clock().now().nanoseconds * 1e-9
        if now - record["received"] > .4 or not -.05 <= ros_now - record["stamp"] < .4:
            raise RuntimeError("机器人关节反馈过期")
        positions = dict(record["positions"])
        velocities = dict(record["velocities"])
        for key in ("left_arm", "right_arm", "waist", "head"):
            if key not in self.groups or now - self.groups[key][1] > .4:
                raise RuntimeError("关节组反馈过期 " + key)
            msg = self.groups[key][0]
            if len(msg.velocity) != len(msg.name) or not -.05 <= ros_now - self.stamp(msg) < .4:
                raise RuntimeError("关节组速度或时间戳无效 " + key)
            positions.update(zip(msg.name, msg.position))
            velocities.update(zip(msg.name, msg.velocity))
        if not np.isfinite(list(positions.values()) + list(velocities.values())).all():
            raise RuntimeError("反馈包含非有限数")
        return {**record, "positions": positions, "velocities": velocities}

    def paired_state(self, stamp):
        with self.lock:
            history = list(self.history)
        nearest = min(history, key=lambda item: abs(item["stamp"] - stamp))
        if abs(nearest["stamp"] - stamp) > self.config["capture"]["pair_tolerance_seconds"]:
            raise ValueError("图像与关节反馈时间差超过 40 ms")
        return nearest

    def frame(self):
        image, intrinsics = self.image, self.intrinsics
        if image is None or intrinsics is None or time.monotonic() - image[2] > .5:
            raise ValueError("等待新鲜的胸部相机图像")
        if intrinsics["frame"] != self.config["robot"]["camera_frame"]:
            raise ValueError("相机内参坐标系错误")
        return image[0].copy(), dict(intrinsics), image[1]

    def frame_age(self, stamp):
        return self.node.get_clock().now().nanoseconds * 1e-9 - stamp

    def names(self, arm):
        if arm + "_arm" not in self.groups:
            raise ValueError("等待机械臂关节名称")
        return list(self.groups[arm + "_arm"][0].name)

    def occupation(self):
        own = {bytes(self.goal.goal_id.uuid)} if self.goal is not None and self.goal.accepted else set()
        terminal = set(getattr(self, 'terminal_goal_ids', ()))
        for control in self.gripper_controls.values():
            identity = control.owned_goal_id()
            if identity is not None:
                own.add(identity)
        occupied = [name for name, states in list(self.actions.items())
                    if any(status in (1, 2, 3) and identity not in own and (name, identity) not in terminal for identity, status in states)]
        for arm in ("left", "right"):
            topic = "/" + arm + "_arm_trajectory_controller/joint_trajectory"
            if self.node.count_publishers(topic):
                occupied.append(topic)
        return occupied

    def gripper(self, arm):
        entry = self.grippers.get(arm)
        if entry is None or time.monotonic() - entry[1] > .5:
            raise RuntimeError("夹爪反馈过期")
        msg = entry[0]
        ros_now = self.node.get_clock().now().nanoseconds * 1e-9
        if not -.05 <= ros_now - self.stamp(msg) < .5:
            raise RuntimeError("夹爪采样时间戳过期")
        if not np.isfinite(msg.width) or msg.width < 0:
            raise RuntimeError("夹爪开度反馈无效")
        return {"width": float(msg.width), "moving": bool(msg.moving), "grasped": bool(msg.grasped)}

    def gripper_capabilities(self, arm):
        caps = self.gripper_caps.get(arm)
        if caps is None:
            raise RuntimeError("等待机器人发布夹爪能力范围")
        for quantity in ('width', 'speed', 'force'):
            lower, upper = caps['min_' + quantity], caps['max_' + quantity]
            if not np.isfinite([lower, upper]).all() or lower < 0 or upper <= lower:
                raise RuntimeError("夹爪能力范围无效：" + quantity)
        if caps['min_speed'] <= 0:
            raise RuntimeError("夹爪最小速度无效")
        settings = self.config.get('gripper_by_arm', {}).get(arm, self.config.get('gripper', {}))
        speed = float(settings.get('closing_speed_m_s', caps['min_speed']))
        force_limit = float(settings.get('force_limit_n', caps['min_force']))
        if not np.isfinite([speed, force_limit]).all() or not caps['min_speed'] <= speed <= caps['max_speed']:
            raise RuntimeError('配置的夹持速度超出硬件范围')
        if not caps['min_force'] <= force_limit <= caps['max_force']:
            raise RuntimeError('配置的夹持力上限超出硬件范围')
        return {**caps, 'default_force_n': caps['min_force'], 'command_max_force_n': force_limit,
                'closing_speed_m_s': speed}

    def gripper_control(self, arm):
        if arm not in self.gripper_controls:
            from .gripper import GripperControl
            self.gripper_controls[arm] = GripperControl(self.node, arm, self.gripper, self.gripper_capabilities, self.wait)
        return self.gripper_controls[arm]

    def gripper_pending(self):
        return any(not c.terminal for c in self.gripper_controls.values())

    def execute_gripper(self, arm, operation, width_m, force_n, guard):
        return self.gripper_control(arm).execute(operation, width_m, force_n, guard)

    def stop_gripper(self, arm):
        control = self.gripper_controls.get(arm)
        if control is not None:
            control.stop()

    def gripper_ready(self, arm):
        state = self.snapshot()
        occupied = self.occupation()
        if occupied:
            raise RuntimeError("控制器正在被占用 " + ", ".join(occupied))
        entry = self.controllers.get(arm)
        if entry is None or time.monotonic() - entry[1] > .4:
            raise RuntimeError("轨迹控制器反馈过期")
        msg = entry[0]
        names = self.names(arm)
        if list(msg.joint_names) != names:
            raise RuntimeError("控制器关节顺序与反馈不一致")
        reference = np.array(msg.reference.positions)
        actual = np.array([state["positions"][name] for name in names])
        if reference.shape != actual.shape or not np.isfinite(reference).all():
            raise RuntimeError("轨迹控制器目标无效")
        return {**state, "arm_reference": dict(zip(names, reference.tolist()))}

    def ready(self, arm):
        state = self.gripper_ready(arm)
        reference = np.array(self.controllers[arm][0].reference.positions)
        actual = np.array([state["positions"][name] for name in self.names(arm)])
        if np.max(abs(reference - actual)) > self.config["motion"]["tracking_error_rad"]:
            raise RuntimeError("机械臂跟踪误差超限")
        return state

    def controller_parameters(self, arm):
        from rcl_interfaces.srv import GetParameters
        from rclpy.parameter import parameter_value_to_python
        client = self.node.create_client(GetParameters, "/" + arm + "_arm_trajectory_controller/get_parameters")
        keys = ["joints", "interpolation_method", "interpolate_from_desired_state"]
        try:
            if not client.wait_for_service(timeout_sec=2):
                raise RuntimeError("控制器参数服务未就绪")
            response = self.wait(client.call_async(GetParameters.Request(names=keys)), 3)
            values = {key: parameter_value_to_python(value) for key, value in zip(keys, response.values)}
            if values["joints"] != self.names(arm) or values["interpolation_method"] != "splines" or values["interpolate_from_desired_state"]:
                raise RuntimeError("控制器需要使用实际反馈和 splines 插值")
        finally:
            self.node.destroy_client(client)

    def wait(self, future, timeout, guard=lambda: None):
        deadline = time.monotonic() + timeout
        while not future.done():
            guard()
            if time.monotonic() > deadline:
                raise RuntimeError("ROS 请求超时")
            time.sleep(.01)
        return future.result()

    def execute(self, arm, start, goal, duration, guard, preflight=None):
        self.last_motion_receipt = {'submitted': False, 'terminal_known': False, 'requested_at': time.time(),
                                    'arm': arm, 'start': start.tolist(), 'goal': goal.tolist(), 'duration_s': duration}
        from rclpy.action import ActionClient
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        state = self.ready(arm)
        names = self.names(arm)
        actual = np.array([state["positions"][name] for name in names])
        if np.max(abs(actual - start)) > .003 or max(abs(state["velocities"][n]) for n in names) > .01:
            raise RuntimeError("规划起点已改变或尚未停稳")
        if arm not in self.clients:
            self.clients[arm] = ActionClient(self.node, FollowJointTrajectory,
                "/" + arm + "_arm_trajectory_controller/follow_joint_trajectory")
        client = self.clients[arm]
        if not client.wait_for_server(timeout_sec=2):
            raise RuntimeError("轨迹控制器未就绪")
        request = FollowJointTrajectory.Goal()
        request.trajectory.joint_names = names
        for seconds, positions in ((0., start), (duration, goal)):
            nanoseconds = round(seconds * 1e9)
            request.trajectory.points.append(JointTrajectoryPoint(
                positions=positions.tolist(), velocities=[0.] * len(names), accelerations=[0.] * len(names),
                time_from_start=Duration(sec=nanoseconds // 10**9, nanosec=nanoseconds % 10**9)))
        # Serialize only publication/cancellation, never the IK solve or the trajectory wait.
        # A stop before publication is observed by guard; a stop after publication sees pending.
        with self.command_lock:
            guard()
            if preflight is not None:
                preflight(self.ready(arm))
            guard()
            self.pending = client.send_goal_async(request)
            self.motion_terminal = False
            self.last_motion_receipt['submitted'] = True
        try:
            self.goal = self.wait(self.pending, 3, guard)
            self.last_motion_receipt.update(accepted=bool(self.goal.accepted), goal_uuid=bytes(self.goal.goal_id.uuid).hex())
            if not self.goal.accepted:
                self.motion_terminal = True
                self.last_motion_receipt.update(terminal_known=True, rejected=True, finished_at=time.time())
                raise RuntimeError("控制器拒绝轨迹")
            response = self.wait(self.goal.get_result_async(), duration + 5, guard)
            self.motion_terminal = True
            if response.status in (4, 5, 6):
                self.terminal_goal_ids.append(('/' + arm + '_arm_trajectory_controller/follow_joint_trajectory', bytes(self.goal.goal_id.uuid)))
            self.last_motion_receipt.update(terminal_known=True, status=response.status, error_code=response.result.error_code,
                                            error_string=response.result.error_string, finished_at=time.time())
            if response.status != 4 or response.result.error_code != 0:
                raise RuntimeError("轨迹执行失败 " + response.result.error_string)
        except BaseException:
            self.stop()
            self.wait_for_stop()
            raise
        finally:
            if self.motion_terminal:
                self.pending = None
                self.goal = None

    def stop(self):
        with self.command_lock:
            for control in getattr(self, 'gripper_controls', {}).values():
                control.stop()
            handle = self.goal
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            pending = self.pending
            if pending is not None:
                def cancel_late(future):
                    handle = future.result()
                    if handle and handle.accepted:
                        handle.cancel_goal_async()
                pending.add_done_callback(cancel_late)

    def wait_for_stop(self):
        if not self.motion_terminal:
            if self.pending is not None:
                self.goal = self.wait(self.pending, 10)
            if self.goal is not None and self.goal.accepted:
                self.wait(self.goal.cancel_goal_async(), 5)
                response = self.wait(self.goal.get_result_async(), 10)
                receipt = getattr(self, 'last_motion_receipt', None)
                if receipt is not None:
                    receipt.update(terminal_known=True, status=response.status,
                        error_code=response.result.error_code, error_string=response.result.error_string,
                        finished_at=time.time(), cancellation_requested=True)
            self.motion_terminal = True
            self.pending, self.goal = None, None
        for control in getattr(self, 'gripper_controls', {}).values():
            control.wait_for_stop()

    def close(self):
        if self.closed:
            return
        self.stop()
        self.wait_for_stop()
        self.closed = True
        self.executor.shutdown(timeout_sec=2)
        self.thread.join(timeout=2)
        self.node.destroy_node()
        if self.ros.ok():
            self.ros.shutdown()
