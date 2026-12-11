"""One robot owner, one active task; stop/save/solve is serialized with switching."""
import threading
import time
from .calibration.capture import settle
from .storage import atomic
from .report import solve_session
from .calibration.validation import validation_complete

class Workbench:
    def __init__(self, flow, builders, task="handeye"):
        self.flow, self.builders, self.task = flow, builders, task
        self.lock = threading.RLock()
        self.admin = None
        self.closing = False
        self.exit_ready = threading.Event()
        self.message = None
        self.generation = 0
        self.latest_handeye = None

    @property
    def hw(self): return self.flow.hw
    @property
    def cfg(self): return self.flow.cfg
    @property
    def detector(self): return self.flow.detector

    def status(self):
        with self.lock:
            s = self.flow.status()
            busy = bool(self.admin and self.admin.is_alive())
            s.update(task=self.task, task_generation=self.generation, busy=s["busy"] or busy,
                     can_switch=not busy and not s["busy"] and (not s["session"] or s["state"] in ("DONE","FINISHED")),
                     can_jog=s.get("can_jog", s["state"]=="MANUAL" and not s["session"]) and not self.closing,
                     finishing=self.closing)
            if self.message: s["message"] = self.message
            activity = getattr(self.hw.motion, "activity", lambda:{"external":[]})()
            s["controller_occupation"] = activity
            return s

    def assert_external_idle(self):
        occupation = getattr(self.hw.motion, "activity", lambda:{"external":[]})()
        if occupation["external"]:
            raise ValueError("机器人正被其他程序占用：" + "，".join(occupation["external"]))

    def submit(self, command, **args):
        with self.lock:
            expected=args.pop("expected_generation",None)
            if command!="stop" and expected is not None and expected!=self.generation:
                raise ValueError("页面任务已切换，请等待状态刷新后重试")
            if command == "stop":
                self.flow.stop("人工暂停，数据已保留。")
                return
            if self.admin and self.admin.is_alive() or self.closing:
                raise ValueError("正在停止、保存或切换任务，请等待")
            if command in ("finish_exit","finish_task"):
                self.closing = True
                self.message = "正在停止运动、保存数据并计算，请等待…"
                self.admin = threading.Thread(target=self._finish, args=(command=="finish_exit",), daemon=True)
                self.admin.start()
                return
            if command == "switch_arm":
                arm=args.get("arm")
                if arm not in self.cfg["arms"]:raise ValueError("未知机械臂")
                if arm==self.flow.arm:return
                if not self.status()["can_switch"]:raise ValueError("请先结束并保存本轮，再切换机械臂")
                self.assert_external_idle()
                from .factory import arm_config
                from .workflow import Workflow
                old=self.flow;old_cfg=self.hw.motion.cfg;old_arm=old.arm
                cfg=arm_config(old_cfg,arm)
                # Build first; no command is sent during workflow construction.
                new_flow=Workflow(self.hw,cfg,arm,old.root,old.dry_run)
                self.quiesce()
                try:
                    self.hw.motion.select_arm(cfg,arm)
                except BaseException:
                    self.message="切换未完成，仍保留原机械臂。"
                    raise
                self.flow=new_flow;self.message="已切换到"+("左臂" if arm=="left" else "右臂")+"，请重新装夹确认。"
                self.generation+=1
                return
            if command == "switch_task":
                target = args.get("task")
                if target not in self.builders:
                    raise ValueError("未知任务")
                if target == self.task:
                    return
                if not self.status()["can_switch"]:
                    raise ValueError("当前任务仍占用机器人，请先结束并保存本轮；暂停后不能直接切换")
                self.assert_external_idle()
                # Construct before discarding the old task; configuration errors preserve the old session.
                new_flow = self.builders[target]()
                if self.task=="handeye" and self.flow.session and getattr(self.flow,"frozen",None) and validation_complete(self.flow.frozen.get("validation")):
                    self.latest_handeye=self.flow.session.path/"results"/"handeye.yaml"
                if target=="tcp" and getattr(new_flow,"handeye_path",None) is None and self.latest_handeye is not None:
                    new_flow.handeye_path=self.latest_handeye
                self.flow.close()
                self.flow, self.task, self.message = new_flow, target, None
                self.generation += 1
                return
            if self.flow.state == "FINISHED":
                if command != "new_task":
                    raise ValueError("本轮已结束，请新建一轮或切换任务")
            if command == "new_task":
                if not self.status()["can_switch"]:
                    raise ValueError("请先结束当前任务")
                self.assert_external_idle()
                new_flow = self.builders[self.task]()
                if self.task=="tcp" and getattr(new_flow,"handeye_path",None) is None:
                    new_flow.handeye_path=getattr(self.flow,"handeye_path",None) or self.latest_handeye
                if getattr(new_flow,"mode",None) and new_flow.mode.requires_held_board:
                    new_flow.invalidate_mount()
                self.flow.close()
                self.flow, self.message = new_flow, None
                self.generation += 1
                return
            if command in ("start","resume","jog","jog_hold","gripper","gripper_open","gripper_grasp","confirm_mount","detect","record_grasp"):
                renewal=command=="jog_hold" and self.flow.thread and self.flow.thread.is_alive() and self.flow.jog_key is not None
                if not renewal:self.assert_external_idle()
            self.message = None
            self.flow.submit(command, **args)

    def quiesce(self):
        self.flow.stop("正在停止运动")
        worker = self.flow.thread
        if worker and worker.is_alive():
            worker.join(timeout=15)
            if worker.is_alive():
                raise RuntimeError("执行线程尚未结束，保留占用锁；请检查机器人停止状态")
        if not self.flow.dry_run:
            wait_stopped=getattr(self.hw.motion,"wait_stopped",None)
            if wait_stopped:wait_stopped()
            settle(self.hw, self.flow.names, None, lambda:None, seconds=.3, timeout=8)
            until = time.monotonic()+5
            while self.hw.gripper.gripper_state()["moving"]:
                if time.monotonic()>until:
                    raise RuntimeError("夹爪尚未停止，保留服务和占用锁")
                time.sleep(.05)
            activity = getattr(self.hw.motion, "activity", lambda:{"external":[]})()
            if activity["external"]:
                raise RuntimeError("控制器仍有活动目标或外部发布者，保留占用锁："+"，".join(activity["external"]))

    def _finish(self, exit_process):
        try:
            self.quiesce()
            flow = self.flow
            flow.save_progress()
            outcome = {"status":"SAVED_ONLY", "reason":"尚未建立采集会话"}
            if flow.session:
                try:
                    if self.task=="tcp":
                        flow.calculate()
                        outcome = {"status":"CALCULATED", "result":flow.frozen}
                    else:
                        result = solve_session(flow.session.path)
                        flow.frozen = result
                        outcome = {"status":"CALCULATED", "result":result}
                except Exception as error:
                    outcome = {"status":"SAVED_ONLY", "reason":str(error)}
                atomic(flow.session.path/"finish.json", outcome)
            flow.state = "FINISHED"
            text = "数据已保存并完成计算。" if outcome["status"]=="CALCULATED" else "已有数据已保存；未计算："+outcome["reason"]
            flow.message = text
            flow.save_progress()
            self.message = text+(" 服务即将退出。" if exit_process else " 可以新建一轮或切换任务。")
            print(self.message, flush=True)
            if flow.session: print("会话："+str(flow.session.path), flush=True)
            if exit_process:
                self.exit_ready.set()
            else:
                self.closing = False
        except Exception as error:
            self.message = "结束操作未完成："+str(error)+"。数据保留，可检查后重试。"
            if self.flow.session:
                atomic(self.flow.session.path/"finish_error.json", {"error":str(error)})
            self.closing = False

    def close(self):
        self.flow.close()
        if self.admin and self.admin.is_alive():
            self.admin.join(timeout=20)
