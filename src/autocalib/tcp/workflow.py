"""Manual, position-only TCP workflow. Never sends automatic approach motions."""
import threading
import time
import numpy as np
from ..workflow import Workflow
from ..calibration.capture import capture, settle
from ..storage import Session, atomic, digest
from .config import probe_points, load_handeye, tool_frame
from .solver import reference_points, solve
from .storage import write_result

class TcpWorkflow(Workflow):
    def __init__(self, hw, config, arm, root, fixture, tool, handeye, dry_run=False):
        super().__init__(hw, config, arm, root, dry_run)
        self.fixture, self.tool, self.handeye_path = fixture, tool, handeye
        self.grasps, self.observation = [], None
        self.selected_probe = str(fixture.get("probes", [{"id":"P1"}])[0]["id"])
        self.grasp_epoch, self.recorded_epoch = 0, -1
        self.message = "先点击视觉识别，锁定三个探针配置的抓取位置，再手动抓取并记录。"
        self.flange = None
        self.points = {}
        self.identity = {}

    def status(self):
        s = super().status()
        s.update(task="tcp", mode_label="TCP 偏移标定", requires_held_board=False,
                 setup_instructions="标定板、腰部和底盘保持固定。选择探针，夹爪同一定位部位对准配置高度，闭合后停稳记录。",
                 probes=[{"id":str(p["id"]), "grasp_height_mm":p.get("grasp_height_mm",100),
                          "count":sum(g["probe_id"]==str(p["id"]) and not g.get("excluded") for g in self.grasps)}
                         for p in self.fixture.get("probes",[])],
                 selected_probe=self.selected_probe, observation_ready=self.observation is not None,
                 grasp_count=sum(not g.get("excluded",False) for g in self.grasps),
                 flange_frame=self.flange, tool_id=self.tool.get("id"),
                 handeye_path=str(self.handeye_path or ""),
                 can_jog=self.observation is not None and self.state in ("MANUAL","PAUSED") and self.state!="FINISHED",
                 result=self.frozen)
        return s

    def configure(self):
        self.points = probe_points(self.fixture)
        self.flange = tool_frame(self.tool, self.arm, self.hw.model, self.tip)
        camera = self.hw.camera.frame().intrinsics
        self.x, handeye = load_handeye(self.handeye_path, self.cfg, self.arm, camera)
        self.identity = {"robot":self.cfg["id"], "arm":self.arm, "tool_id":self.tool["id"],
                         "flange_frame":self.flange, "reference_frame":self.reference,
                         "handeye":handeye, "fixture_sha256":digest(self.fixture),
                         "tool_config_sha256":digest(self.tool)}
        geometry = self.tool.get("collision", {"source":"urdf"})
        if geometry.get("source") == "boxes":
            self.scene.attach_board(self.flange, np.eye(4), geometry["boxes"], geometry.get("touch_links",[]))
        elif geometry.get("source") != "urdf":
            raise ValueError("工具碰撞模型 source 必须为 urdf 或 boxes")

    def preflight(self):
        self.configure()
        self.hw.motion.ready()
        self.check_q(np.array([self.hw.state.snapshot().positions[n] for n in self.names]),
                     self.hw.state.snapshot().positions, vision=False)
        self.say(self.state, "配置与反馈检查通过；可以点击视觉识别。")

    def detect(self):
        if self.grasps:
            raise ValueError("本轮已有抓取记录；请结束本轮后重新识别，避免混用移动前后的工装")
        self.configure()
        self.hw.motion.ready()
        record, image = capture(self.hw, self.detector, self.names, self.reference, self.tip, None, self.guard)
        state = self.hw.state.snapshot()
        self.fixed = {n:state.positions[n] for n in self.cfg["fixed_joints"][self.arm]}
        targets = reference_points(record["T_reference_ee"], self.x, record["board"]["T_camera_board"], self.points)
        if self.session is None:
            cfg = {**self.cfg, "fixture":self.fixture, "tcp_tool":self.tool, "tcp_identity":self.identity}
            self.session = Session(self.root, self.cfg["id"], self.arm, cfg, mode="tcp", variant=self.tool["id"])
        saved = self.session.save_sample("observation", int(time.time_ns()), record, image)
        self.observation = {"record":saved, "targets_reference_m":targets, "points_board_m":self.points,
                            "fixed_joints":self.fixed}
        atomic(self.session.path/"observation.json", self.observation)
        self.say("MANUAL", "三个探针位置已记录，可以启用键盘移动。先选择探针，再对准指定高度、闭合夹爪并记录。")

    def submit(self, command, **args):
        if command == "stop":
            self.stop("已暂停；数据保留。")
            return
        if command == "jog_release":
            self.jog_key = None
            if self.thread and self.thread.is_alive() and getattr(self, "action_name", "") == "jog":
                self.hw.motion.stop()
                self.stop_event.set()
            return
        if self.state == "FINISHED":
            raise ValueError("本轮已结束，请切换任务或新建一轮")
        if command == "jog_hold":
            if self.dry_run:
                raise ValueError("无运动模式只允许查看与预检")
            if not self.observation:
                raise ValueError("请先视觉识别三个探针")
            key = args.get("key")
            if key not in ("w","s","a","d","q","e","i","k","j","l","u","o"):
                raise ValueError("无效移动按键")
            self.jog_key, self.jog_deadline = key, time.monotonic()+.25
            if self.thread and self.thread.is_alive() and getattr(self, "action_name", "") == "jog":
                return
            command = "jog"
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise ValueError("上一个操作尚未结束")
            if self.dry_run and command in ("jog","gripper","record_grasp"):
                raise ValueError("无运动模式只允许查看与预检")
            if command == "select_probe":
                if args.get("probe_id") not in [str(p["id"]) for p in self.fixture.get("probes",[])]:
                    raise ValueError("未知探针")
                if self.hw.gripper.gripper_state()["grasped"]:
                    raise ValueError("请先张开夹爪，再选择下一个探针")
                self.selected_probe = args["probe_id"]
                return
            action = {"preflight":self.preflight, "detect":self.detect, "jog":self.jog,
                      "gripper":self.toggle_gripper, "record_grasp":self.record_grasp,
                      "exclude_last":self.exclude_last, "calculate_tcp":self.calculate}.get(command)
            if action is None:
                raise ValueError("未知TCP操作")
            self.stop_event.clear()
            self.last_health = 0
            if command != "jog":
                self.jog_key = None
            self.action_name = command
            if command == "jog":
                self.state = "MANUAL"
            self.thread = threading.Thread(target=self._task, args=(action,), daemon=True)
            self.thread.start()

    def jog(self):
        if not self.observation:
            raise ValueError("请先视觉识别")
        grip = self.hw.gripper.gripper_state()
        if grip["moving"] or grip["grasped"]:
            raise ValueError("请先张开夹爪再移动，避免拉动固定探针和标定板")
        self.grip_width = grip["width"]
        self.guard()
        self.jog_loop()
        self.say("MANUAL", "键盘移动已停止；对准后可闭合夹爪。")

    def toggle_gripper(self):
        if not self.observation:
            raise ValueError("请先视觉识别")
        grip = self.hw.gripper.gripper_state()
        opened = bool(grip["grasped"] or grip["width"] < .005)
        self.grip_width = None
        self.hw.gripper.set_gripper(opened, self.guard)
        if not opened:
            self.grasp_epoch += 1
        self.say("MANUAL", "夹爪已张开，可以移动。" if opened else "夹爪已闭合；确认位于指定高度后点击记录抓取。")

    def record_grasp(self):
        if not self.observation:
            raise ValueError("请先视觉识别")
        if self.recorded_epoch == self.grasp_epoch:
            raise ValueError("此次夹持已记录；重复测量请张开、重新定位并闭合")
        grip = self.hw.gripper.gripper_state()
        if grip["moving"] or not grip["grasped"]:
            raise ValueError("请先闭合夹爪，确认抓住探针并停稳")
        self.grip_width = grip["width"]
        s = settle(self.hw, self.names, None, self.guard)
        final_grip = self.hw.gripper.gripper_state()
        if final_grip["moving"] or not final_grip["grasped"]:
            raise ValueError("夹持状态改变，未保存")
        self.guard()
        record = {"index":len(self.grasps)+1, "probe_id":self.selected_probe,
                  "observation_image":self.observation["record"]["image"],
                  "observation_sha256":digest(self.observation),
                  "target_reference_m":self.observation["targets_reference_m"][self.selected_probe],
                  "T_reference_flange":self.hw.model.fk(s.positions, self.flange, self.reference).tolist(),
                  "joints":dict(s.positions), "joint_stamp":s.stamp, "gripper":final_grip,
                  "excluded":False, "handeye_sha256":self.identity["handeye"]["sha256"]}
        atomic(self.session.path/"grasps"/f'{record["index"]:03d}.json', record)
        self.grasps.append(record)
        self.recorded_epoch = self.grasp_epoch
        self.frozen = None
        self.say("MANUAL", f"已保存 {self.selected_probe} 的抓取位置，共 {len(self.grasps)} 组。张开夹爪后可重复或换点。")

    def exclude_last(self):
        records = [r for r in self.grasps if not r["excluded"]]
        if not records:
            raise ValueError("没有可撤销的抓取记录")
        r = records[-1]
        r["excluded"] = True
        atomic(self.session.path/"grasps"/f'{r["index"]:03d}.json', r)
        self.session.event("excluded_grasp", index=r["index"])
        self.frozen = None
        self.say("MANUAL", "最后一组已标记排除，原始记录保留。")

    def calculate(self):
        result = solve(self.grasps, self.points)
        result.update(self.identity)
        write_result(self.session, result)
        self.frozen = result
        self.say(self.state, "TCP位置偏移已计算并保存。")

    def save_progress(self):
        if self.session:
            self.session.progress(state=self.state, message=self.message, task="tcp",
                                  selected_probe=self.selected_probe, grasps=len(self.grasps))

    def annotate_probes(self, image, raw_image, camera):
        if not self.points:
            return image
        import cv2
        try:
            detected=self.detector.estimate(raw_image,camera)
        except ValueError:
            return image
        t = np.array(detected["T_camera_board"], dtype=float)
        for name, point in self.points.items():
            if (t @ np.r_[point,1])[2] <= 0:
                continue
            pixels,_ = cv2.projectPoints(np.array([point]),cv2.Rodrigues(t[:3,:3])[0],t[:3,3],
                                         np.array(camera["k"],dtype=float).reshape(3,3),np.array(camera["d"],dtype=float))
            x,y=np.rint(pixels.reshape(2)).astype(int)
            if 0<=x<image.shape[1] and 0<=y<image.shape[0]:
                cv2.circle(image,(int(x),int(y)),8,(90,220,180),2)
                cv2.putText(image,name+" "+str(self.fixture["probes"][list(self.points).index(name)].get("grasp_height_mm",100))+"mm",
                            (int(x)+10,int(y)-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(90,220,180),2)
        return image
