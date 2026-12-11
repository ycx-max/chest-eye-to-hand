"""Shared state machine: mode-specific geometry lives in calibration/modes.py."""
import threading
from copy import deepcopy
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .math3d import distance
from .vision.board import Board
from .planning.scene import CollisionScene
from .planning.planner import RRTConnect
from .planning.trajectory import parameterize_scaled, validate
from .planning.sampler import goals, ik, visible
from .calibration.capture import capture, settle, start_roi
from .calibration.modes import create_mode
from .calibration.validation import evaluate, attach_validation, metrics_text
from .storage import Session, atomic, digest
from .tool_geometry import collision_boxes, check_board_inside


class Stopped(RuntimeError):
    pass


from .control.manual import ManualMotion

class Workflow(ManualMotion):
    def __init__(self, hw, config, arm, root, dry_run=False):
        config=deepcopy(config)
        self.hw, self.cfg, self.arm, self.root, self.dry_run = hw, config, arm, root, dry_run
        self.a = config["arms"][arm]
        self.names = tuple(self.a["joints"])
        self.reference, self.tip = self.a["reference_frame"], self.a["end_effector_frame"]
        self.mode = create_mode(config["calibration"]["mode"])
        self.lower, self.upper = hw.model.bounds(self.names, config["motion"]["joint_margin_rad"])
        self.detector = Board(config["board"], config["capture"])
        self.scene = CollisionScene(hw.model, self.names, config["collision"], hw.resolve_mesh)
        if config.get("run_grasp"):
            from .fixed_grasp import FixedGrasp
            self.scene.fixed_grasp=FixedGrasp(hw.model,config,arm)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.state = "MANUAL"
        self.message = self.mode.setup_instructions
        self.session, self.frozen = None, None
        self.training, self.validation = [], []
        self.fixed, self.grip_width, self.camera_signature = None, None, None
        self.sequence = 0
        self.attempts = {"train": 0, "validation": 0}
        self.candidate_iter = None
        self.candidate_batches = {"train":0, "validation":0}
        self.refills_remaining = 0
        self.stage, self.bootstrapped = "train", False
        self.grip_released = False
        self.jog_key, self.jog_deadline = None, 0.
        self.last_health, self.last_collision_health = 0., 0.

    def status(self):
        with self.lock:
            return {
                "state": self.state, "message": self.message, "arm": self.arm,
                "mode": self.mode.name, "mode_label": self.mode.display_name,
                "camera_frame": self.cfg["camera"]["frame"],
                "board_label": self.detector.label,
                "board_family": self.cfg["board"]["family"],
                "camera_label": self.cfg["camera"].get("label", self.cfg["camera"]["frame"]),
                "setup_instructions": self.mode.setup_instructions,
                "dry_run": self.dry_run, "training": len(self.training),
                "validation": len(self.validation),
                "training_target": self.cfg["calibration"]["training_samples"],
                "validation_target": self.cfg["calibration"]["validation_samples"],
                "busy": bool(self.thread and self.thread.is_alive()),
                "session": str(self.session.path) if self.session else None,
                "result": self.frozen, "attempts": dict(self.attempts),
                "requires_held_board": self.mode.requires_held_board,
                "browser_heartbeat_required": False,
                "speed_scale": self.cfg["motion"].get("speed_scale",1.),
                "planning_joint_range": "bounded_around_start",
                "geometry_ready": bool(self.cfg.get("tool",{}).get("geometry_confirmed") and self.cfg.get("tool",{}).get("ee_collision_boxes")),
                "mount_confirmed": bool(self.cfg.get("tool",{}).get("mount_confirmed")),
                "reference_frame": self.reference,
                "can_gripper": self.state=="MANUAL" and self.session is None and not bool(self.thread and self.thread.is_alive()),
                "can_confirm_mount": self.state=="MANUAL" and self.session is None and not bool(self.thread and self.thread.is_alive()),
                "gripper_default_force_n": self.cfg.get("gripper",{}).get("default_force_n",80.),
                "tool_profile": self.cfg.get("tool",{}).get("profile_id","custom"),
            }

    def guard(self):
        if self.stop_event.is_set():
            raise Stopped("操作已停止")
        now = time.monotonic()
        # Only a held manual key needs renewal. Automatic runs do not depend on a browser.
        if self.state == "MANUAL" and self.jog_key is not None and now > self.jog_deadline:
            raise Stopped("键盘控制已中断，手动移动停止")
        if now - self.last_health < .04:
            return
        self.last_health = now
        state = self.hw.state.snapshot()
        if self.fixed is not None:
            for name, q in self.fixed.items():
                if abs(state.positions[name] - q) > .008:
                    raise Stopped("固定侧/腰部/头部发生变化：" + name)
        if self.state == "RUNNING" and now - self.last_collision_health > .15:
            self.last_collision_health = now
            try:
                self.scene.check(state.positions)
            except ValueError as error:
                raise Stopped(str(error)) from error
        if self.grip_width is not None:
            grip = self.hw.gripper.gripper_state()
            if grip["moving"] or abs(grip["width"] - self.grip_width) > .003:
                raise Stopped("夹爪状态改变，暂停并重新检查")

    def stop(self, reason="人工停止"):
        self.stop_event.set()
        self.jog_key = None
        self.hw.motion.stop()
        with self.lock:
            self.message = reason

    def submit(self, command, **args):
        if command == "stop":
            self.stop()
            return
        if command == "jog_release":
            # A delayed key-up from an old/manual page must not cancel automatic capture.
            if self.state != "MANUAL" or self.session is not None:
                return
            # A key-up must never resume or generate a new target.
            self.jog_key = None
            self.hw.motion.stop()
            self.stop_event.set()
            return
        if command in ("jog", "jog_hold") and (self.state != "MANUAL" or self.session is not None):
            raise ValueError("已有采集会话时不能重新手动就位；请恢复本轮或重启新一轮")
        if command == "jog_hold":
            if self.state != "MANUAL":
                raise ValueError("当前阶段不允许手动移动")
            self.jog_key = args["key"]
            self.jog_deadline = time.monotonic() + .25
            if self.thread and self.thread.is_alive():
                return
            command = "jog"
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise ValueError("上一个操作尚未结束")
            if self.dry_run and command in ("start", "resume", "jog", "gripper", "gripper_open", "gripper_grasp", "confirm_mount"):
                raise ValueError("无运动模式只允许查看与预检")
            if command == "resume" and self.state != "PAUSED":
                raise ValueError("当前没有可恢复的任务")
            if command == "start" and self.session is not None:
                raise ValueError("本轮已经建立，请恢复任务或重启新一轮")
            if command == "gripper" and self.session is not None:
                if self.state not in ("DONE", "PAUSED"):
                    raise ValueError("采集期间不允许开合夹爪")
                if self.mode.requires_held_board:
                    self.grip_released = True
            if command in ("gripper","gripper_open","gripper_grasp","confirm_mount") and self.mode.requires_held_board:
                if self.state!="MANUAL" or self.session is not None:
                    raise ValueError("本轮已开始采集；请结束本轮并新建一轮后重新装夹")
            action = {"start": self.run, "resume": self.run, "jog": self.jog,
                      "gripper": self.toggle_gripper, "preflight": self.preflight,
                      "gripper_open": lambda:self.control_gripper(True,args.get("force_n")),
                      "gripper_grasp": lambda:self.control_gripper(False,args.get("force_n")),
                      "confirm_mount": lambda:self.confirm_mount(args.get("confirmed") is True)}.get(command)
            if action is None:
                raise ValueError("未知操作")
            if command in ("resume", "start", "jog", "gripper", "gripper_open", "gripper_grasp", "confirm_mount"):
                wait_stopped = getattr(self.hw.motion, "wait_stopped", None)
                if wait_stopped:wait_stopped()
            self.stop_event.clear()
            self.last_health = 0.
            self.thread = threading.Thread(target=self._task, args=(action,), daemon=True)
            self.thread.start()

    def _task(self, action):
        try:
            action()
        except Exception as error:
            self.hw.motion.stop()
            with self.lock:
                self.message = str(error)
                self.state = "PAUSED" if self.session else "MANUAL"
            if self.session:
                self.session.event("paused", reason=str(error))
                self.save_progress()
        finally:
            if self.session is None:
                self.fixed, self.grip_width = None, None

    def say(self, state, message):
        with self.lock:
            self.state, self.message = state, message
        self.save_progress()

    def save_progress(self):
        if self.session:
            self.session.progress(mode=self.mode.name, state=self.state, message=self.message,
                                  train=len(self.training), validation=len(self.validation), stage=self.stage,
                                  candidate_batches=dict(self.candidate_batches))

    def require_geometry(self):
        # Eye-in-hand has no robot-held board and never depends on tool dimensions.
        if self.mode.requires_held_board:
            tool=self.cfg["tool"]
            collision_boxes(tool)
            if tool.get("arm",self.arm)!=self.arm or tool.get("end_effector_frame",self.tip)!=self.tip:
                raise ValueError("默认包络属于另一机械臂/末端坐标系；请通过 --tool-geometry 选择对应配置")

    def initialize_mode(self, record):
        nominal = self.hw.model.fk(record["joints"], self.cfg["camera"]["frame"], self.reference)
        self.mode.initialize(np.array(record["T_reference_ee"]), nominal,
                             np.array(record["board"]["T_camera_board"]))
        self.refresh_scene()

    def refresh_scene(self):
        self.scene.clear_board()
        if self.mode.requires_held_board:
            self.require_geometry()
            boxes = collision_boxes(self.cfg["tool"])
            check_board_inside(self.mode.held_board_transform(), self.cfg["board"], boxes)
            self.scene.attach_board(self.tip, np.eye(4), boxes, self.a["board_touch_links"])

    def check_q(self, q, snapshot, vision=True):
        bound = self.cfg["motion"].get("max_anchor_joint_delta_rad")
        if bound is not None and hasattr(self, "anchor_q") and np.max(np.abs(q-self.anchor_q)) > bound:
            raise ValueError("候选姿态超出本轮起始关节范围")
        if np.any(q < self.lower) or np.any(q > self.upper):
            bad = np.flatnonzero((q < self.lower) | (q > self.upper))
            raise ValueError("接近关节限位：" + ", ".join(
                f"第 {i+1} 关节（{self.names[i]}）" for i in bad))
        state = dict(snapshot)
        state.update(zip(self.names, q))
        self.scene.check(state)
        if vision and self.mode.initialized:
            board = self.mode.predict_board(self.hw.model.fk(state, self.tip, self.reference))
            if not visible(board, self.hw.camera.frame().intrinsics, self.cfg["board"]):
                raise ValueError("路径预测标定板离开视野")

    def check_gripper_for_mode(self):
        grip = self.hw.gripper.gripper_state()
        if grip["moving"]:
            raise ValueError("等待夹爪停稳")
        if self.mode.requires_held_board and not self.cfg["tool"].get("mount_confirmed"):
            raise ValueError("请在网页确认标定板已牢固夹住，再点击自动采集")
        # grasped is reported, but is not a calibrated force/slip sensor.
        # Stable width, fixed joints, physical envelope and vision remain monitored.
        if not self.mode.requires_held_board and grip["grasped"]:
            raise ValueError("眼在手上模式请把标定板固定在外部，机械臂使用空夹爪")
        return grip

    def prepare(self):
        self.guard()
        self.require_geometry()
        self.hw.motion.ready()
        if self.mode.requires_held_board and self.grip_released:
            raise ValueError("本轮夹持关系已改变，请重新启动新会话")
        self.check_gripper_for_mode()
        self.check_other_gripper()
        record, image = capture(self.hw, self.detector, self.names, self.reference, self.tip, None, self.guard)
        state = self.hw.state.snapshot()
        if self.session is None:
            if not start_roi(record["board"], record["camera"], self.cfg["capture"]["start_roi"]):
                raise ValueError("请把完整标定图案移入红框")
            self.initialize_mode(record)
        else:
            if digest(record["camera"]) != self.camera_signature:
                raise ValueError("相机内参或分辨率改变，请建立新会话")
            predicted = self.mode.predict_board(np.array(record["T_reference_ee"]))
            t, a = distance(predicted, np.array(record["board"]["T_camera_board"]))
            if t > .020 or a > 5:
                raise ValueError("恢复前板位姿不一致；检查固定标定板、相机安装及机器人是否移动")
        self.check_q(np.array([state.positions[n] for n in self.names]), state.positions)
        return state, record, image

    def preflight(self):
        self.guard()
        state = self.hw.motion.ready()
        # Before initialization only self-collision/limits are required.
        self.check_q(np.array([state.positions[n] for n in self.names]), state.positions, vision=False)
        frame = self.hw.camera.frame()
        board = self.detector.estimate(frame.image, frame.intrinsics)
        self.say(self.state, f"相机和本体预检通过；{self.mode.display_name}，识别 {len(board.get('corner_ids', board['ids']))} 个角点。开始前还会检查装夹包络、当前夹持及完整路径。")

    def sample(self, split, q):
        record, image = capture(self.hw, self.detector, self.names, self.reference, self.tip, q, self.guard)
        if digest(record["camera"]) != self.camera_signature:
            raise RuntimeError("相机内参或分辨率改变")
        observed = np.array(record["board"]["T_camera_board"])
        predicted = self.mode.predict_board(np.array(record["T_reference_ee"]))
        t, a = distance(predicted, observed)
        if t > .020 or a > 5:
            raise RuntimeError("板位姿与预测明显不同，检查固定标定板、模型和相机安装")
        previous = self.training + self.validation
        if any(t < .005 and a < 2 for t, a in (
            distance(np.array(x["T_reference_ee"]), np.array(record["T_reference_ee"])) for x in previous
        )):
            raise ValueError("采样姿势与已有样本过近")
        target = self.training if split == "train" else self.validation
        record["mode"] = self.mode.name
        target.append(self.session.save_sample(split, len(target) + 1, record, image))
        self.save_progress()

    def solve(self):
        return self.mode.solve([np.array(x["T_reference_ee"]) for x in self.training],
                               [np.array(x["board"]["T_camera_board"]) for x in self.training])

    def reset_candidates(self, split):
        self.candidate_iter = iter(goals(self.anchor_board,self.cfg["board"],split,
            self.cfg["calibration"]["max_candidates"],batch=self.candidate_batches[split],
            wide=self.bootstrapped or split=="validation",
            rotation_deg=self.cfg["calibration"].get("sampling_rotation_deg"),
            translation_m=self.cfg["calibration"].get("sampling_translation_m")))

    def next_candidate(self, split, wanted):
        while True:
            try:
                return next(self.candidate_iter)
            except StopIteration:
                if self.refills_remaining <= 0:
                    raise RuntimeError(f"{split}候选暂时耗尽，已采 {len(self.training if split=='train' else self.validation)}/{wanted} 组；点击继续可生成新一批候选")
                self.refills_remaining -= 1
                self.candidate_batches[split] += 1
                self.reset_candidates(split)
                if self.session:
                    self.session.event("candidate_batch",split=split,batch=self.candidate_batches[split])

    def run(self):
        state, record, image = self.prepare()
        self.refills_remaining = self.cfg["calibration"].get("candidate_refills_per_run",3)
        self.grip_width = self.hw.gripper.gripper_state()["width"]
        if self.session is None:
            config = {**self.cfg, "selected_arm": self.arm, "model_sha256": digest(self.hw.model.xml)}
            self.session = Session(self.root, self.cfg["id"], self.arm, config, mode=self.mode.name)
            (self.session.path / "robot.urdf").write_text(self.hw.model.xml)
            self.anchor_q = np.array([state.positions[n] for n in self.names])
            self.fixed = {n: state.positions[n] for n in self.cfg["fixed_joints"][self.arm]}
            self.camera_signature = digest(record["camera"])
            self.anchor_board = np.array(record["board"]["T_camera_board"])
            record["mode"] = self.mode.name
            self.training.append(self.session.save_sample("train", 1, record, image))
            self.reset_candidates("train")
        self.say("RUNNING", self.mode.display_name + "自动标定运行中")
        while True:
            split = self.stage
            target = self.training if split == "train" else self.validation
            wanted = self.cfg["calibration"]["training_samples" if split == "train" else "validation_samples"]
            if len(target) >= wanted:
                if split == "validation":
                    break
                self.frozen = self.solve()
                self.frozen.update(
                    frames={"reference": self.reference, "ee": self.tip, "camera": self.cfg["camera"]["frame"]},
                    model_sha256=digest(self.hw.model.xml), training_samples_sha256=digest(self.training))
                atomic(self.session.path / "results" / "frozen_training.json", self.frozen)
                self.mode.update(self.frozen)
                self.refresh_scene()
                self.stage = "validation"
                self.refills_remaining = self.cfg["calibration"].get("candidate_refills_per_run",3)
                self.reset_candidates("validation")
                continue
            self.guard()
            if split == "train" and len(self.training) >= 12 and not self.bootstrapped:
                coarse = self.solve()
                t, a = self.mode.extrinsic_change(coarse)
                if t > .08 or a > 15:
                    raise RuntimeError("初算与名义相机安装位置差距过大，暂停检查")
                self.mode.update(coarse)
                self.refresh_scene()
                self.session.event("bootstrap", result=coarse)
                self.bootstrapped = True
                self.reset_candidates("train")
            goal = self.next_candidate(split,wanted)
            self.attempts[split] += 1
            try:
                if not visible(goal, record["camera"], self.cfg["board"]):
                    self.session.event("candidate_rejected",split=split,reason="采样目标超出相机视野")
                    continue
                state = self.hw.state.snapshot()
                current = np.array([state.positions[n] for n in self.names])
                desired = self.mode.target_ee(goal)
                solutions = ik(self.hw.model, state.positions, self.names, self.tip, self.reference,
                               desired, self.lower, self.upper, [current, self.anchor_q], self.guard)
                if not solutions:
                    raise ValueError("目标逆解不可达")
                moved = False
                for candidate in solutions:
                    try:
                        self.say("RUNNING", f"{'训练' if split == 'train' else '验证'} {len(target)+1}/{wanted}：规划并移动")
                        self.move(candidate)
                        moved = True
                        break
                    except ValueError as error:
                        self.session.event("path_rejected", reason=str(error))
                if not moved:
                    continue
                self.sample(split, candidate)
            except ValueError as error:
                self.session.event("candidate_rejected", split=split, reason=str(error))
                continue
        result = dict(self.frozen)
        result["validation"] = evaluate(self.validation, self.frozen, self.cfg["calibration"]["acceptance"])
        attach_validation(result, result["validation"], len(self.training) == self.cfg["calibration"]["training_samples"])
        result["validation_indices"] = [x["index"] for x in self.validation]
        result["training_indices"] = [x["index"] for x in self.training]
        result.update(robot=self.cfg["id"], arm=self.arm, camera_intrinsics=self.training[0]["camera"])
        result["board_config"] = dict(self.cfg["board"])
        result["board_dimensions_measured"] = bool(self.cfg["board"]["dimensions_measured"])
        from .report import write_report
        write_report(self.session.path, result)
        self.frozen = result
        self.say("DONE", "标定完成；" + metrics_text(result) + "结果已保存。")

    def invalidate_mount(self):
        self.cfg["tool"]["mount_confirmed"]=False
        self.cfg.pop("run_grasp",None)
        self.scene.fixed_grasp=None
        self.scene.clear_board()
        self.mode=create_mode(self.cfg["calibration"]["mode"])
        self.fixed=self.grip_width=self.camera_signature=None

    def control_gripper(self,opened,force_n=None):
        if self.session is not None or self.state!="MANUAL":
            raise ValueError("仅在新一轮准备阶段允许开合夹爪")
        self.hw.motion.ready()
        self.invalidate_mount()
        result=self.hw.gripper.set_gripper(opened,self.guard,force_n=force_n)
        self.say("MANUAL","夹爪已张开；放入标定板后点击夹紧。" if opened else
                 "夹紧指令已完成；请检查实际夹持，再确认装夹。")
        return result

    def check_other_gripper(self):
        if hasattr(self.hw.gripper,"gripper_capabilities"):
            other="left" if self.arm=="right" else "right"
            grip=self.hw.gripper.gripper_state(other)
            if grip["moving"] or grip["grasped"]:
                raise ValueError("标定时非标定臂须空载并停稳；请先切到"+("左臂" if other=="left" else "右臂")+"，托住物体并张开夹爪")

    def confirm_mount(self,confirmed):
        if not confirmed:raise ValueError("请确认板已夹牢、位于默认包络内、与夹爪底座及连杆无实物干涉，且运动范围已清空")
        if self.session is not None or self.state!="MANUAL":raise ValueError("仅能在新一轮准备阶段确认装夹")
        from .fixed_grasp import record_operator_mount,FixedGrasp
        self.invalidate_mount()
        self.check_other_gripper()
        self.require_geometry()
        state=self.hw.motion.ready()
        grip=self.hw.gripper.gripper_state()
        if grip["moving"]:raise ValueError("请等待夹爪停稳")
        from .calibration.capture import settle
        settle(self.hw,self.names,None,self.guard,seconds=.3,timeout=5)
        state=self.hw.motion.ready()
        grip=self.hw.gripper.gripper_state()
        prepared=record_operator_mount(self.hw.model,self.cfg,self.arm,state.positions,grip)
        scene=CollisionScene(self.hw.model,self.names,prepared["collision"],self.hw.resolve_mesh)
        if prepared.get("run_grasp"):scene.fixed_grasp=FixedGrasp(self.hw.model,prepared,self.arm)
        scene.attach_board(self.tip,np.eye(4),collision_boxes(prepared["tool"]),self.a["board_touch_links"])
        scene.check(state.positions)
        prepared["tool"]["mount_confirmed"]=True
        self.cfg=prepared;self.scene=scene
        self.say("MANUAL","装夹已确认。将完整标定图案置于红框后，点击“自动采集”开始。")

    def toggle_gripper(self):
        grip = self.hw.gripper.gripper_state()
        opened = bool(grip["grasped"] or grip["width"] < .005)
        if self.mode.requires_held_board:return self.control_gripper(opened)
        self.grip_width = None
        self.hw.gripper.set_gripper(opened, self.guard)
        # Fixed external target is unaffected by opening an empty gripper.
        if self.mode.requires_held_board:
            self.scene.clear_board()
        self.say("MANUAL" if self.session is None else "PAUSED", "夹爪已" + ("张开" if opened else "闭合"))

    def jog(self):
        state = self.hw.motion.ready()
        grip = self.check_gripper_for_mode()
        self.require_geometry()
        self.scene.clear_board()
        # Manual initialization must work before the fixed board is visible.
        # A fresh mode discards the previous tentative visual anchor.
        self.mode = create_mode(self.cfg["calibration"]["mode"])
        if self.mode.requires_held_board:
            record, _ = capture(self.hw, self.detector, self.names, self.reference, self.tip, None, self.guard, seconds=.2)
            self.initialize_mode(record)
        self.anchor_q = np.array([state.positions[n] for n in self.names])
        self.fixed = {n: state.positions[n] for n in self.cfg["fixed_joints"][self.arm]}
        self.grip_width = grip["width"]
        self.jog_loop()
        self.say("MANUAL", "键盘移动已停止")

    def close(self):
        self.stop("程序退出")
        if self.thread:
            self.thread.join(timeout=5)
