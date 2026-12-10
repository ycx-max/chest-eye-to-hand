"""Independent acquisition, motion and frozen-validation workflow."""
import copy
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import secrets
import threading
import time

import cv2
import numpy as np

from .geometry import solve_hand_eye, validate_hand_eye, rotation_angle_deg
from .model import Scene, assembly_fingerprint
from .vision import Board
from . import cartesian


def encode(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encode(value))
    temporary.replace(path)


def hash_data(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def duration_for(delta, settings, hardware_limits):
    distance = np.abs(delta)
    velocity = np.minimum(hardware_limits, settings["velocity_rad_s"])
    # Exact peak coefficients of a zero-velocity/acceleration quintic segment.
    return float(max(1., np.max(1.875 * distance / velocity),
                     np.max(np.sqrt(5.774 * distance / settings["acceleration_rad_s2"])),
                     np.max(np.cbrt(60 * distance / settings["jerk_rad_s3"]))))


class Workflow:
    def __init__(self, robot, config, root, arm="left", allow_motion=False, allow_gripper=False, arm_profiles=None):
        self.robot, self.config, self.root = robot, copy.deepcopy(config), Path(root)
        from .profiles import validate_profiles
        self.arm_profiles = validate_profiles(config, arm, arm_profiles)
        self.arm, self.allow_motion = arm, allow_motion
        self.allow_gripper = bool(allow_gripper)
        self.reference = config["robot"]["reference"]
        self.board = Board(config["board"])
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = None
        self.motion_enabled = False
        self.scene, self.motion_lock = None, None
        self.state = "PREVIEW"
        self.message = ("空夹爪点动测试，等待启用运动。装板前须切换持板配置。" if self.empty_tool
                        else "胸部相机已连接。标定板尚未到位时可查看画面。")
        self.session, self.result = None, None
        self.samples = {"train": [], "validation": []}
        self.fixed, self.camera_signature, self.grip_width = None, None, None
        self.attempt = 0
        self.last_guard = 0.
        self.active_action = None
        self.gripper_changed = False
        self.gripper_changes_by_arm = {side: False for side in self.arm_profiles}
        self.session_invalid = False
        self.last_motion_timing = None
        self.last_cartesian_motion = None
        self.operator_confirmation = None
        self.mount_monitor = None
        self.resume_context = None
        self.session_invalid_reason = ''

    @property
    def can_control_gripper(self):
        return self.allow_motion or self.allow_gripper

    @property
    def empty_tool(self):
        return self.config["tool"]["attachment"] == "empty"

    @property
    def manual_mount(self):
        return self.config['tool'].get('confirmation') == 'operator_visual'

    def revoke_manual_mount(self, reason):
        self.operator_confirmation = None
        self.motion_enabled = False
        self.session_invalid = self.session is not None
        self.session_invalid_reason = reason
        self.stop_event.set()
        if self.scene is not None:
            self.scene.revoke_assembly()
        self.robot.stop()
        self.message = reason
        self.event('manual_mount_revoked', reason=reason)

    def check_manual_mount(self, snapshot=None):
        if not self.manual_mount:
            return None
        if self.operator_confirmation is None or self.mount_monitor is None:
            raise RuntimeError('请人工确认当前装夹并启用点动')
        try:
            metrics = self.mount_monitor.check()
            grip = self.robot.gripper(self.arm)
            if grip['moving'] or abs(grip['width'] - self.operator_confirmation['width_m']) > .0005:
                raise RuntimeError('夹爪开度变化，人工装夹确认已撤销')
            state = self.robot.snapshot() if snapshot is None else snapshot
            self.scene.validate_assembly(state['positions'])
            return metrics
        except Exception as error:
            self.revoke_manual_mount(str(error))
            raise

    def require_board(self):
        if self.empty_tool:
            raise ValueError("当前为空夹爪点动测试，装板并配置持板包络后重启才能采样")

    @property
    def names(self):
        return self.robot.names(self.arm)

    @property
    def tip(self):
        return self.arm + "_arm_ee"

    def status(self):
        # Keep side, configuration and displayed feedback from the same profile snapshot.
        with self.lock:
            return self._status()

    def _status(self):
        checks, joints, camera, gripper = {}, [], {}, {}
        try:
            snapshot = self.robot.snapshot()
            joints = [{"name": n, "position": snapshot["positions"][n]} for n in self.names]
            checks["feedback"] = {"ok": True, "message": "实际反馈已连接"}
            connected = True
        except Exception as error:
            checks["feedback"] = {"ok": False, "error": str(error)}
            connected = False
        try:
            _, camera, _ = self.robot.frame()
            checks["camera"] = {"ok": True, "message": "胸部相机图像新鲜"}
        except Exception as error:
            checks["camera"] = {"ok": False, "error": str(error)}
        try:
            gripper = {**self.robot.gripper(self.arm), 'ok': True,
                       'capabilities': self.robot.gripper_capabilities(self.arm)}
        except Exception as error:
            gripper = {'ok': False, 'error': str(error)}
        cartesian_state = {'ok': False, 'error': '等待实际关节反馈'}
        if connected:
            try:
                base = self.robot.model.root
                pose = self.robot.model.pose(snapshot['positions'], self.tip, base)
                cartesian_state = {'ok': True, 'base_frame': base, 'tip_frame': self.tip,
                                   'position_m': pose[:3, 3].tolist(),
                                   'rotation_matrix': pose[:3, :3].tolist()}
            except Exception as error:
                cartesian_state = {'ok': False, 'error': str(error)}
        occupied = self.robot.occupation()
        checks["controller"] = {"ok": not occupied, "message": "，".join(occupied) if occupied else "未检测到其他活动轨迹"}
        geometry_message = "空夹爪，使用机器人自身碰撞模型" if self.empty_tool else "已配置"
        checks["geometry"] = {"ok": self.config["tool"]["confirmed"], "message": geometry_message if self.config["tool"]["confirmed"] else "板到位后填写实际包络"}
        checks["environment"] = {"ok": self.config["environment"]["confirmed_clear"], "message": "已确认工位" if self.config["environment"]["confirmed_clear"] else "正式运动前确认工位空间"}
        checks["motion_mode"] = {"ok": self.allow_motion, "message": "可按配置启用" if self.allow_motion else "手臂运动关闭"}
        checks["gripper_control"] = {"ok": self.can_control_gripper, "message": "可控制夹爪" if self.can_control_gripper else "夹爪控制关闭"}
        if self.manual_mount:
            try:
                metrics = self.check_manual_mount()
                checks['mount_monitor'] = {'ok': True, 'message':
                    '人工确认 · 装夹估计 %.2f mm / %.2f°' % (metrics['translation_mm'], metrics['rotation_deg']) +
                    (' · 位移仅提示' if metrics.get('displacement_policy') == 'warn' else ''),
                    'warning': bool(metrics.get('warning'))}
            except Exception as error:
                checks['mount_monitor'] = {'ok': False, 'error': str(error)}
        with self.lock:
            return {"mode": "eye_to_hand", "connected": connected, "camera": camera,
                    "arm": self.arm, "available_arms": list(self.arm_profiles),
                    "state": self.state, "message": self.message,
                    "motion_enabled": self.motion_enabled, "busy": bool(self.worker and self.worker.is_alive()) or self.gripper_pending(),
                    "gripper": gripper, "gripper_changed": self.gripper_changed,
                    "session_invalid": self.session_invalid, "session_invalid_reason": self.session_invalid_reason, "last_motion_timing": self.last_motion_timing,
                    "counts": {k: len(v) for k, v in self.samples.items()},
                    "target": {"train": self.config["capture"]["training"], "validation": self.config["capture"]["validation"]},
                    "session": str(self.session) if self.session else None, "result": copy.deepcopy(self.result),
                    "joints": joints, "board": self.config["board"], "checks": checks,
                    "cartesian": cartesian_state, "last_cartesian_motion": self.last_cartesian_motion,
                    "configuration": {"reference": self.reference, "joint_step_rad": self.config["motion"]["joint_step_rad"],
                                      "tool_attachment": self.config["tool"]["attachment"], "manual_only": self.empty_tool or self.manual_mount,
                                      "cartesian_step_m": .002, "cartesian_max_step_m": cartesian.MAX_STEP_M,
                                      "manual_mount": self.manual_mount,
                                      "operator_confirmed": self.operator_confirmation is not None},
                    "attempt": self.attempt}

    def require_request_arm(self, parameters, required=False):
        requested = parameters.get('arm')
        if (required or 'arm' in parameters) and requested != self.arm:
            raise ValueError('页面侧别已变化，请刷新后确认要操作的左/右侧')

    def select_arm(self, arm):
        if arm not in ('left', 'right'):
            raise ValueError('机械臂名称无效')
        if self.session or self.motion_enabled:
            raise ValueError('当前侧已有会话或运动已启用，不能切换；请保留本轮数据后另开会话')
        if (self.worker and self.worker.is_alive()) or self.gripper_pending():
            raise ValueError('当前操作尚未确认结束，请等待或停止')
        if not getattr(self.robot, 'motion_terminal', True) or getattr(self.robot, 'pending', None) is not None:
            raise ValueError('手臂动作终态尚未确认，不能切换侧别')
        if arm == self.arm:
            return
        if arm not in self.arm_profiles:
            raise ValueError('未加载该侧独立配置，不能沿用另一侧装夹参数')
        for side in (self.arm, arm):
            if self.robot.gripper(side)['moving']:
                raise ValueError('请等待两侧夹爪停稳后切换')
        candidate = copy.deepcopy(self.arm_profiles[arm])
        if candidate['tool']['arm'] != arm:
            raise ValueError('夹爪侧别与独立配置不一致')
        board = Board(candidate['board'])
        if self.mount_monitor is not None:
            self.mount_monitor.close()
        if self.scene is not None and hasattr(self.scene, 'revoke_assembly'):
            self.scene.revoke_assembly()
        self.release_gripper_lock()
        self.arm, self.config = arm, candidate
        self.reference, self.board = candidate['robot']['reference'], board
        self.mount_monitor = self.operator_confirmation = self.scene = None
        self.fixed = self.grip_width = self.camera_signature = self.resume_context = None
        self.result = None
        self.samples = {'train': [], 'validation': []}
        self.gripper_changed = self.gripper_changes_by_arm.get(arm, False)
        self.session_invalid = False
        self.session_invalid_reason = ''
        self.last_motion_timing = self.last_cartesian_motion = None
        self.attempt = 0
        self.state = 'PREVIEW'
        self.message = '已切换到%s臂和%s夹爪；装夹需按本侧重新确认。' % (('左', '左') if arm == 'left' else ('右', '右'))

    def submit(self, action, **parameters):
        if action in ('stop', 'gripper_stop'):
            with self.lock:
                if action == 'gripper_stop':
                    self.require_request_arm(parameters, required=len(self.arm_profiles) > 1)
                is_gripper = self.active_action in ('gripper_open', 'gripper_grasp') or self.gripper_pending()
                if action == 'gripper_stop' and not is_gripper:
                    self.message = "本程序没有正在执行的夹爪动作。"
                    return
                self.stop_event.set()
                if action == 'gripper_stop':
                    self.robot.stop_gripper(self.arm)
                else:
                    self.robot.stop()
                self.message = "已请求停止，等待控制器取消并停稳。"
                if is_gripper and not (self.worker and self.worker.is_alive()):
                    self.worker = threading.Thread(target=self.perform,
                        args=('gripper_stop', self.finish_gripper_stop), daemon=True)
                    self.worker.start()
            return
        with self.lock:
            if (self.worker and self.worker.is_alive()) or self.gripper_pending():
                raise ValueError("当前操作尚未确认结束，请等待或停止")
            if action == "select_arm":
                self.select_arm(parameters.get('arm'))
                return
            self.require_request_arm(parameters, required=len(self.arm_profiles) > 1)
            functions = {
                "new_session": self.new_session,
                "confirm_session_continuity": lambda: self.confirm_session_continuity(parameters.get("confirmed") is True),
                "enable_motion": lambda: self.enable_motion(parameters.get("confirmed") is True),
                "gripper_open": lambda: self.command_gripper('open', parameters),
                "gripper_grasp": lambda: self.command_gripper('grasp', parameters),
                "capture": lambda: self.capture(parameters.get("split", "train")),
                "solve": self.solve,
                "auto": self.automatic,
                "jog": lambda: self.jog(int(parameters.get("joint", -1)), parameters.get("delta")),
                "cartesian_jog": lambda: self.cartesian_jog(parameters.get('axis'), parameters.get('delta'),
                                                           parameters.get('frame', 'base'), parameters.get('step_m', .002)),
            }
            if action not in functions:
                raise ValueError("未知操作")
            if action in ("auto", "jog", "cartesian_jog", "enable_motion") and not self.allow_motion:
                raise ValueError("当前手臂为只读模式，手臂运动未开启")
            if action in ("gripper_open", "gripper_grasp") and not self.can_control_gripper:
                raise ValueError("当前为只读模式，夹爪控制未开启")
            if action == 'auto' and self.manual_mount:
                raise ValueError('本轮人工确认持板仅允许手动点动与采样，自动采样已禁用')
            self.stop_event.clear()
            self.last_guard = 0.
            self.worker = threading.Thread(target=self.perform, args=(action, functions[action]), daemon=True)
            self.worker.start()

    def perform(self, action, function):
        self.active_action = action
        self.state = "AUTO" if action == "auto" else action.upper()
        try:
            function()
            self.state = "READY"
        except Exception as error:
            self.robot.stop()
            self.state = "PAUSED"
            self.message = str(error)
            self.event("error", action=action, detail=str(error))
        finally:
            self.active_action = None
            self.save_status()

    def event(self, kind, **values):
        if self.session:
            with (self.session / "events.jsonl").open("a") as stream:
                stream.write(json.dumps({"time": time.time(), "event": kind, **values}, ensure_ascii=False) + "\n")

    def save_status(self):
        if self.session:
            write_json(self.session / "progress.json", {"state": self.state, "message": self.message,
                       "counts": {k: len(v) for k, v in self.samples.items()},
                       "session_invalid": self.session_invalid})

    def guard(self):
        if self.stop_event.is_set():
            raise RuntimeError("操作已停止，数据已保留")
        if time.monotonic() - self.last_guard < .05:
            return
        self.last_guard = time.monotonic()
        current = self.robot.snapshot()
        if self.manual_mount and self.operator_confirmation is not None:
            self.check_manual_mount(current)
        elif self.manual_mount and self.motion_enabled:
            raise RuntimeError('人工装夹确认已失效')
        if self.fixed:
            for name, value in self.fixed.items():
                if abs(current["positions"][name] - value) > .006:
                    raise RuntimeError("固定关节发生变化 " + name)
        if self.grip_width is not None:
            grip = self.robot.gripper(self.arm)
            if self.empty_tool and grip["grasped"]:
                raise RuntimeError("空夹爪模式检测到夹持物，请停止并切换持板配置")
            if grip["moving"] or abs(grip["width"] - self.grip_width) > .002:
                raise RuntimeError("夹爪状态改变，请停止并重新确认装夹配置")
        if self.motion_enabled:
            self.robot.ready(self.arm)

    def stationary(self, settle_seconds=None):
        settling = self.config['capture']['settle_seconds'] if settle_seconds is None else float(settle_seconds)
        if not np.isfinite(settling) or not .05 <= settling <= 10:
            raise ValueError('停稳检查时长无效')
        deadline, stable_since, anchor = time.monotonic() + 10, None, None
        while time.monotonic() < deadline:
            self.guard()
            state = self.robot.snapshot()
            q = np.array([state["positions"][n] for n in self.names])
            moving = max(abs(state["velocities"][n]) for n in self.names) > .006
            changed = anchor is None or np.max(abs(q - anchor)) > .0015
            if moving or changed:
                stable_since = None
                anchor = q
            elif stable_since is None:
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= settling:
                return state
            time.sleep(.025)
        raise RuntimeError("机械臂未能停稳")

    def resume_session(self, path):
        from .recovery import load_training_session
        load_training_session(self, path)

    def confirm_session_continuity(self, confirmed=False):
        from .recovery import confirm_continuity
        confirm_continuity(self, confirmed)

    def new_session(self):
        self.require_board()
        if self.manual_mount:
            self.check_manual_mount()
        else:
            self.fixed, self.grip_width = None, None
        snapshot = self.stationary()
        _, camera, _ = self.robot.frame()
        identifier = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3)
        folder = self.root / "sessions" / self.arm / identifier
        folder.mkdir(parents=True)
        manifest = {"schema": 1, "mode": "eye_to_hand", "arm": self.arm, "config": self.config,
                    "camera": camera, "robot_model_sha256": hashlib.sha256(self.robot.model.xml.encode()).hexdigest(),
                    "frames": {"reference": self.reference, "ee": self.tip, "camera": camera["frame"]}}
        if self.manual_mount:
            manifest['manual_mount_confirmation'] = copy.deepcopy(self.operator_confirmation)
            manifest['manual_only'] = True
        write_json(folder / "session.json", manifest)
        (folder / "robot.urdf").write_text(self.robot.model.xml)
        self.session, self.result = folder, None
        self.resume_context = None
        self.session_invalid = False
        self.session_invalid_reason = ''
        self.samples = {"train": [], "validation": []}
        selected = set(self.names)
        self.fixed = {n: p for n, p in snapshot["positions"].items()
                      if n not in selected and n in self.robot.model.joints
                      and self.robot.model.joints[n]["type"] != "fixed"}
        self.camera_signature = hash_data(camera)
        self.grip_width = self.robot.gripper(self.arm)["width"]
        self.message = "独立会话已建立，等待标定板入画。"

    def capture(self, split):
        if self.config['capture'].get('stable_burst'):
            from .stable_capture import capture
            return capture(self, split)
        self.require_board()
        self.require_valid_mount()
        if split not in self.samples or self.session is None:
            raise ValueError("请先建立会话并选择样本用途")
        if split == "train" and self.result is not None:
            raise ValueError("训练结果已固定，追加训练需要新建会话")
        if split == "validation" and self.result is None:
            raise ValueError("先计算并固定训练结果，再采独立验证样本")
        self.stationary()
        image, camera, stamp = self.robot.frame()
        if hash_data(camera) != self.camera_signature:
            raise ValueError("相机内参或分辨率变化，请新建会话")
        paired = self.robot.paired_state(stamp)
        observation = self.board.estimate(image, camera)
        if observation.get('purpose')=='monitor_only':raise ValueError('实时跟踪观测不能作为标定样本')
        pose = self.robot.model.pose(paired["positions"], self.tip, self.reference)
        for previous in self.samples["train"] + self.samples["validation"]:
            old = np.asarray(previous["T_reference_ee"])
            if np.linalg.norm(pose[:3, 3] - old[:3, 3]) < .004 and rotation_angle_deg(pose[:3, :3].T @ old[:3, :3]) < 2.5:
                raise ValueError("该姿态与已有样本过近")
        number = len(self.samples[split]) + 1
        directory = self.session / "samples" / split
        directory.mkdir(parents=True, exist_ok=True)
        picture = directory / ("%03d.png" % number)
        success, raw = cv2.imencode(".png", image)
        if not success:
            raise RuntimeError("图像编码失败")
        temporary = picture.with_suffix(".tmp")
        temporary.write_bytes(raw.tobytes())
        temporary.replace(picture)
        record = {"index": number, "split": split, "T_reference_ee": pose.tolist(),
                  "observation": observation, "joints": paired["positions"], "image_stamp": stamp,
                  "joint_stamp": paired["stamp"], "pair_delta_seconds": abs(stamp - paired["stamp"]),
                  "image": str(picture.relative_to(self.session)),
                  "image_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                  "camera_sha256": self.camera_signature}
        if self.manual_mount:
            record['mount_monitor'] = self.check_manual_mount()
        write_json(directory / ("%03d.json" % number), record)
        self.samples[split].append(record)
        if split == "validation":
            self.validate()
        self.message = "已保存 %s 第 %d 组，角点误差 %.3f px" % (split, number, observation["reprojection_rms_px"])
        self.save_status()

    def poses(self, split):
        data = self.samples[split]
        return [s["T_reference_ee"] for s in data], [s["observation"]["T_camera_board"] for s in data]

    def solve(self):
        self.require_valid_mount()
        if self.session is None:
            raise ValueError("请先建立会话")
        if self.result is None:
            self.result = solve_hand_eye(*self.poses("train"))
            self.result["frames"] = {"reference": self.reference, "ee": self.tip, "camera": self.config["robot"]["camera_frame"]}
            self.result["training_sha256"] = hash_data(self.samples["train"])
            write_json(self.session / "frozen_training.json", self.result)
        self.validate()
        self.message = "训练结果已固定，请采集新的独立验证姿态。"

    def validate(self):
        if hash_data(self.samples["train"]) != self.result["training_sha256"]:
            raise RuntimeError("固定训练集校验失败")
        self.result["validation"] = validate_hand_eye(*self.poses("validation"), self.result)
        write_json(self.session / "result.json", self.result)

    def gripper_pending(self):
        return getattr(self.robot, 'gripper_pending', lambda: False)()

    def require_valid_mount(self):
        if self.manual_mount:
            self.check_manual_mount()
        if self.session_invalid:
            raise ValueError("装夹已改变，旧会话数据保留；请固定标定板后新建会话")

    def acquire_motion_lock(self):
        if self.motion_lock is not None:
            return
        path = self.root / 'motion.lock'
        lease = path.open('a+')
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lease.close()
            raise ValueError('本程序另一个实例正在控制运动')
        self.motion_lock = lease

    def release_gripper_lock(self):
        if not self.gripper_pending() and not self.motion_enabled and self.motion_lock:
            self.motion_lock.close()
            self.motion_lock = None

    def finish_gripper_stop(self):
        self.robot.wait_for_stop()
        self.release_gripper_lock()
        self.message = '夹爪已确认停稳；手臂点动保持关闭。'

    def command_gripper(self, operation, parameters):
        from .gripper import checked_request
        if not self.can_control_gripper:
            raise ValueError('当前为只读模式，不能控制夹爪')
        self.require_request_arm(parameters, required=len(self.arm_profiles) > 1)
        if self.arm != self.config['tool']['arm']:
            raise ValueError('夹爪侧别与本次配置不一致')
        arm = self.arm
        side_name = '左' if arm == 'left' else '右'
        caps = self.robot.gripper_capabilities(arm)
        width = caps['min_width'] if operation == 'grasp' else parameters.get('width_m', caps['max_width'])
        force = parameters.get('force_n', caps['default_force_n'])
        width, force, _ = checked_request(caps, operation, width, force)
        grip = self.robot.gripper(arm)
        if grip['moving']:
            raise ValueError('请先等待夹爪停稳')
        if operation == 'open' and width < grip['width'] - .001:
            raise ValueError('张开目标小于当前开度；夹物请使用低速夹持')
        snapshot = self.robot.gripper_ready(arm)
        arm_reference = snapshot.get("arm_reference", {})
        body = {n: p for n, p in snapshot['positions'].items()
                if not n.startswith(('left_gripper_', 'right_gripper_')) and n in snapshot['velocities']}
        if any(abs(snapshot['velocities'][n]) > .006 for n in body):
            raise ValueError('请等待手臂和身体停稳后操作夹爪')
        self.acquire_motion_lock()
        if self.manual_mount:
            self.operator_confirmation = None
            if self.mount_monitor is not None:
                self.mount_monitor.reset()
            if self.scene is not None:
                self.scene.revoke_assembly()
        self.motion_enabled = False
        self.scene = None
        self.gripper_changed = True
        self.gripper_changes_by_arm[arm] = True
        self.session_invalid = self.session is not None
        self.session_invalid_reason = '夹爪开合后不能继续原会话'
        self.event('mount_invalidated', action='gripper_' + operation, arm=arm)
        self.fixed = self.grip_width = None
        self.save_status()
        def stationary_body_guard():
            if self.stop_event.is_set():
                raise RuntimeError('夹爪操作已停止')
            state = self.robot.gripper_ready(arm)
            for name, position in arm_reference.items():
                current_reference = state.get("arm_reference", {}).get(name)
                if current_reference is None or abs(current_reference - position) > .003:
                    raise RuntimeError('夹爪操作期间手臂控制目标变化：' + name)
            for name, position in body.items():
                if abs(state['positions'][name] - position) > .006 or abs(state['velocities'][name]) > .006:
                    raise RuntimeError('夹爪操作期间身体或手臂发生运动：' + name)
            self.robot.gripper(arm)
        try:
            result = self.robot.execute_gripper(arm, operation, width, force, stationary_body_guard)
            actual_mm = result['width'] * 1000
            if operation == 'open':
                self.message = f'{side_name}夹爪已张开，当前开度 {actual_mm:.1f} mm；手臂点动已关闭。'
            elif result['grasped']:
                self.message = f'{side_name}夹爪反馈已检测到夹持物，开度 {actual_mm:.1f} mm。请检查固定情况并配置持板包络。'
            else:
                self.message = f'{side_name}夹爪已停稳，开度 {actual_mm:.1f} mm，未检测到夹持物。'
            self.event('gripper_finished', arm=arm, operation=operation, feedback=result)
        finally:
            self.release_gripper_lock()

    def enable_motion(self, confirmed=False):
        if not self.allow_motion:
            raise ValueError("当前手臂为只读模式，手臂运动未开启")
        if self.empty_tool and self.gripper_changed:
            raise ValueError("夹爪已操作；装夹可能改变，请切换实际持板配置后重启，不能继续空夹爪点动")
        if self.motion_enabled:
            raise ValueError("运动已经启用")
        tool = self.config["tool"]
        if not tool["confirmed"] or tool["arm"] != self.arm:
            raise ValueError("请核对当前侧 tool.arm 和 confirmed")
        if tool["attachment"] not in ("empty", "gripper", "bolted"):
            raise ValueError("tool.attachment 应为 empty、gripper 或 bolted")
        if self.empty_tool:
            if tool["boxes_ee"]:
                raise ValueError("空夹爪模式不得配置持板包络")
        elif not tool["boxes_ee"]:
            raise ValueError("请填写当前侧 tool.boxes_ee 持板包络")
        if not self.config["environment"]["confirmed_clear"]:
            raise ValueError("请核对工位空间及障碍盒，再设置 environment.confirmed_clear")
        grip = self.robot.gripper(self.arm)
        if grip["moving"]:
            raise ValueError("请等待夹爪停稳")
        if self.empty_tool and grip["grasped"]:
            raise ValueError("空夹爪模式检测到夹持物，请移除物体或切换持板配置")
        if tool["attachment"] == "gripper" and not grip["grasped"] and not self.manual_mount:
            raise ValueError("请先固定标定板，等待夹爪停稳")
        self.robot.ready(self.arm)
        self.robot.controller_parameters(self.arm)
        confirmation = None
        if self.manual_mount:
            if not confirmed:
                raise ValueError('本轮需要明确人工确认当前装夹')
            self.stationary(self.config['motion'].get('jog_settle_seconds', .2))
            if self.mount_monitor is None:
                from .mount import MountMonitor
                self.mount_monitor = MountMonitor(self.robot, self.config['board'], self.arm,
                    displacement_policy=tool.get('visual_displacement_policy', 'stop'))
            baseline = self.mount_monitor.arm_baseline()
            if self.resume_context is not None:
                baseline = self.mount_monitor.adopt_reference(self.resume_context['manifest']['manual_mount_confirmation']['visual_baseline'])
            actual = self.robot.gripper(self.arm)
            if actual['moving'] or abs(actual['width'] - grip['width']) > .0005:
                raise ValueError('建立视觉基线期间夹爪开度发生变化')
            confirmation = {'confirmed_at': time.time(), 'mode': 'operator_visual',
                            'width_m': actual['width'], 'raw_grasped': actual['grasped'],
                            'visual_baseline': baseline,
                            'config_sha256': assembly_fingerprint(self.config, self.arm)}
        self.scene = (Scene(self.robot.model, self.config, self.arm, self.reference, verified_assembly=confirmation)
                      if self.manual_mount else Scene(self.robot.model, self.config, self.arm, self.reference))
        snapshot = self.robot.snapshot()
        if self.resume_context is not None:
            self.scene.validate_assembly(self.samples['train'][0]['joints'])
        self.scene.check(snapshot["positions"])
        if self.manual_mount:
            self.mount_monitor.check()
        self.acquire_motion_lock()
        self.motion_enabled = True
        self.operator_confirmation = confirmation
        if self.resume_context is None:
            self.grip_width = grip["width"]
        if (self.empty_tool or self.manual_mount) and self.fixed is None:
            selected = set(self.names)
            self.fixed = {n: p for n, p in snapshot["positions"].items()
                          if n not in selected and n in self.robot.model.joints
                          and self.robot.model.joints[n]["type"] != "fixed"}
        step_degrees = float(np.rad2deg(self.config["motion"]["joint_step_rad"]))
        self.message = (f"空夹爪低速点动已启用，每次 {step_degrees:.2f}°；装板前须切换持板配置。"
                        if self.empty_tool else
                        f"人工确认持板点动已启用，每次 {step_degrees:.2f}°；装夹监测，胸相机采样，自动采样禁用。"
                        if self.manual_mount else "已启用低速关节点动和自动采样。")

    def move(self, goal, settle_seconds=None, expected_start=None, cartesian_path=None):
        started = time.perf_counter()
        if not self.motion_enabled:
            raise ValueError("请先启用运动")
        self.guard()
        current = self.robot.ready(self.arm)
        names = self.names
        start = np.array([current["positions"][n] for n in names])
        if expected_start is not None and np.max(abs(start - expected_start)) > .0001:
            raise ValueError('逆解求解期间机械臂位置变化，请重新点动')
        settings = self.config["motion"]
        lower, upper, speed = self.robot.model.bounds(names, settings["limit_margin_rad"])
        if np.any(goal < lower) or np.any(goal > upper):
            raise ValueError("目标超出关节限位保护范围")
        path_step = min(settings['path_step_rad'], .004) if cartesian_path else settings['path_step_rad']
        steps = max(8 if cartesian_path else 1, int(np.ceil(np.max(abs(goal - start)) / path_step)))
        for fraction in np.linspace(0., 1., steps + 1):
            self.guard()
            positions = dict(current["positions"])
            positions.update(zip(names, start + fraction * (goal - start)))
            self.scene.check(positions)
            if cartesian_path:
                start_pose, target, base = cartesian_path
                pose = self.robot.model.pose(positions, self.tip, base)
                cartesian.check_path_pose(pose, start_pose, target, fraction)
        duration = duration_for(goal - start, settings, speed)
        self.event("trajectory", start=start.tolist(), goal=goal.tolist(), duration_seconds=duration)
        planned = time.perf_counter()
        self.message = f'正在执行关节轨迹，计划用时 {duration:.2f} 秒。'
        try:
            if cartesian_path:
                def preflight(state):
                    actual = np.array([state['positions'][n] for n in names])
                    if np.max(abs(actual - start)) > .0001:
                        raise RuntimeError('发送前关节起点变化；未发送笛卡尔运动')
                    pose = self.robot.model.pose(state['positions'], self.tip, base)
                    distance, angle = cartesian.pose_error(pose, start_pose)
                    if distance > cartesian.POSITION_TOLERANCE_M or angle > cartesian.ORIENTATION_TOLERANCE_RAD:
                        raise RuntimeError('发送前末端起点变化；未发送笛卡尔运动')
                    self.scene.check(state['positions'])
                self.robot.execute(self.arm, start, goal, duration, self.guard, preflight=preflight)
            else:
                self.robot.execute(self.arm, start, goal, duration, self.guard)
        except Exception as error:
            raise RuntimeError("轨迹执行中断 " + str(error)) from error
        executed = time.perf_counter()
        self.message = '轨迹已返回，正在确认实际停稳。'
        self.stationary(settle_seconds)
        self.last_motion_timing = {
            'planning_ms': (planned - started) * 1000,
            'planned_trajectory_seconds': duration,
            'controller_elapsed_ms': (executed - planned) * 1000,
            'post_settle_ms': (time.perf_counter() - executed) * 1000}

    def jog(self, joint, direction):
        if self.manual_mount:
            self.check_manual_mount()
        if not 0 <= joint < len(self.names) or direction not in (-1, 1):
            raise ValueError("关节点动参数无效")
        started = time.perf_counter()
        settling = self.config['motion'].get('jog_settle_seconds', .2)
        self.message = '正在检查关节停稳和点动路径。'
        state = self.stationary(settling)
        settled = time.perf_counter()
        selected = set(self.names)
        old_fixed = self.fixed
        if self.fixed is None:
            self.fixed = {n: p for n, p in state["positions"].items() if n not in selected}
        try:
            q = np.array([state["positions"][n] for n in self.names])
            q[joint] += direction * self.config["motion"]["joint_step_rad"]
            self.move(q, settle_seconds=settling)
            self.last_motion_timing.update(pre_settle_ms=(settled - started) * 1000,
                                           total_ms=(time.perf_counter() - started) * 1000)
            self.message = "小步点动已完成。"
        finally:
            self.fixed = old_fixed

    def cartesian_jog(self, axis, direction, frame='base', step_m=.002):
        if not self.allow_motion or not self.motion_enabled:
            raise ValueError('请先启用手臂运动')
        # Validate untrusted HTTP parameters before waiting for feedback or solving.
        cartesian.target_pose(np.eye(4), axis, direction, frame, step_m)
        if self.manual_mount:
            self.check_manual_mount()
        started = time.perf_counter()
        settling = self.config['motion'].get('jog_settle_seconds', .2)
        self.message = '正在确认停稳并求解末端小步逆运动学。'
        state = self.stationary(settling)
        settled = time.perf_counter()
        selected = set(self.names)
        old_fixed = self.fixed
        if self.fixed is None:
            self.fixed = {n: p for n, p in state['positions'].items() if n not in selected}
        try:
            self.guard()
            base = self.robot.model.root
            start_pose = self.robot.model.pose(state['positions'], self.tip, base)
            target = cartesian.target_pose(start_pose, axis, direction, frame, step_m)
            goal, metrics = cartesian.solve_local(self.robot.model, state['positions'], self.names,
                self.tip, base, target, self.config['motion']['limit_margin_rad'], self.guard)
            solved = time.perf_counter()
            start = np.array([state['positions'][n] for n in self.names])
            self.guard()
            self.move(goal, settle_seconds=settling, expected_start=start,
                      cartesian_path=(start_pose, target, base))
            actual = self.robot.snapshot()
            pose = self.robot.model.pose(actual['positions'], self.tip, base)
            distance, angle = cartesian.pose_error(pose, target)
            self.last_cartesian_motion = {
                'axis': 'XYZ'[axis], 'direction': direction, 'frame': frame, 'step_m': step_m,
                'base_frame': base, 'tip_frame': self.tip,
                'target_position_m': target[:3, 3].tolist(), 'actual_position_m': pose[:3, 3].tolist(),
                'feedback_position_error_m': distance, 'feedback_orientation_error_rad': angle,
                'ik': metrics}
            self.event('cartesian_jog', **self.last_cartesian_motion)
            self.last_motion_timing.update(pre_settle_ms=(settled-started)*1000,
                ik_ms=(solved-settled)*1000, total_ms=(time.perf_counter()-started)*1000)
            if distance > .001 or angle > np.deg2rad(.3):
                raise RuntimeError('笛卡尔到位误差超限，已停止；请查看实际反馈')
            self.message = ('末端 %s%s 点动 %.1f mm 完成，保持朝向；反馈到位误差 %.3f mm。' %
                            ('XYZ'[axis], '+' if direction > 0 else '−', step_m*1000, distance*1000))
        finally:
            self.fixed = old_fixed

    def automatic(self):
        if self.manual_mount:
            raise ValueError('本轮人工确认持板仅允许手动点动与采样，自动采样已禁用')
        self.require_board()
        self.require_valid_mount()
        if not self.motion_enabled or self.session is None:
            raise ValueError("请先新建会话并启用运动")
        state = self.stationary()
        anchor = np.array([state["positions"][n] for n in self.names])
        if not self.samples["train"]:
            self.capture("train")
        random = np.random.default_rng(secrets.randbits(64))
        limit = self.config["motion"]["max_attempts"]
        for attempt in range(limit):
            self.guard()
            if self.result is None and len(self.samples["train"]) >= self.config["capture"]["training"]:
                self.solve()
                random = np.random.default_rng(secrets.randbits(64))
            split = "train" if self.result is None else "validation"
            target = self.config["capture"]["training" if split == "train" else "validation"]
            if len(self.samples[split]) >= target:
                self.message = "自动采样完成。独立验证" + ("通过。" if self.result["validation"]["passed"] else "未通过，请检查结果。")
                return
            self.attempt += 1
            span = self.config["motion"]["auto_span_rad"]
            candidate = anchor + random.uniform(-span, span, len(anchor))
            self.message = "自动采样 %s，候选 %d/%d" % (split, attempt + 1, limit)
            try:
                self.move(candidate)
                self.capture(split)
            except ValueError as error:
                self.event("candidate_rejected", detail=str(error))
        raise ValueError("候选用尽，数据已保存。检查视野后可继续自动采样或手动补采。")

    def close(self):
        self.stop_event.set()
        self.robot.stop()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=20)
            if self.worker.is_alive():
                raise RuntimeError("运动线程未结束，继续保留连接与控制锁")
        wait_for_stop = getattr(self.robot, "wait_for_stop", None)
        if wait_for_stop:
            wait_for_stop()
        pending = self.robot.pending
        if pending is not None and not pending.done():
            raise RuntimeError("控制器请求尚未完成，继续保留连接")
        self.save_status()
        if self.mount_monitor is not None:
            self.mount_monitor.close()
            self.mount_monitor = None
        if self.motion_lock:
            self.motion_lock.close()
            self.motion_lock = None
