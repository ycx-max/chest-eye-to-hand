"""Only this module imports ROS. Shared Kitt hardware adapter; identity comes from robot configuration."""
import collections,os,socket,threading,time,xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
from ..contracts import Snapshot,CameraFrame,Capabilities
from ..math3d import from_pose
from ..planning.model import URDFModel
from ..calibration.modes import create_mode

class Kitt58:
    def __init__(self,config,arm,*,dry_run=True):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy,qos_profile_sensor_data
        from sensor_msgs.msg import JointState,Image,CameraInfo
        from action_msgs.msg import GoalStatusArray
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage
        from control_msgs.msg import JointTrajectoryControllerState
        from anyverse_robot_msgs.msg import JointGroupState,GripperState,RobotInfo
        self.cfg,self.arm,self.armcfg,self.dry_run=config,arm,config["arms"][arm],dry_run
        if socket.gethostname()!=config["expected_hostname"]:raise RuntimeError("机器人主机名不匹配，配置要求："+config["expected_hostname"])
        if os.environ.get("ROS_DOMAIN_ID")!=str(config["ros_domain_id"]):raise RuntimeError("ROS_DOMAIN_ID应为"+str(config["ros_domain_id"]))
        self.names=tuple(self.armcfg["joints"]);self.lock=threading.RLock()
        self.history=collections.deque(maxlen=1200);self.groups={};self.image=None;self.camera=None;self.grip=None
        self.grips={};self.controllers={};self.arm_resources={}
        self.description=None;self.tf={};self.ctrl=None;self.roles={};self.goal=None;self.grip_goal=None
        self.closed=False;self.fault=None;self.action_status={};self.late_goals=[]
        from ..control.transaction import MotionTransaction
        self.transaction = MotionTransaction(config["motion"]["unresolved_path"],
            self.armcfg["controller"]+"/follow_joint_trajectory")
        rclpy.init();self.rclpy=rclpy;self.node=rclpy.create_node("ycx_eth_"+str(config["ros_domain_id"])+"_"+arm+"_"+str(os.getpid()))
        latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        n=self.node
        n.create_subscription(String,"/robot_description",lambda m:setattr(self,"description",m.data),latched)
        n.create_subscription(TFMessage,"/tf_static",self._tf,latched)
        n.create_subscription(RobotInfo,"/robot_info",lambda m:setattr(self,"roles",{r.role:r for r in m.roles}),latched)
        n.create_subscription(JointState,config["joint_state_topic"],self._state,qos_profile_sensor_data)
        for topic in config["monitored_groups"]:
            n.create_subscription(JointGroupState,topic,lambda m,t=topic:self._group(t,m),qos_profile_sensor_data)
        n.create_subscription(Image,config["camera"]["image_topic"],self._image,qos_profile_sensor_data)
        n.create_subscription(CameraInfo,config["camera"]["info_topic"],self._camera,qos_profile_sensor_data)
        for side,a in config["arms"].items():
            n.create_subscription(GripperState,a["gripper"]+"/gripper_state",lambda m,side=side:self._gripper(m,side),qos_profile_sensor_data)
            n.create_subscription(JointTrajectoryControllerState,a["controller"]+"/controller_state",lambda m,side=side:self._controller(m,side),qos_profile_sensor_data)
        self.command_topics=[a["controller"]+"/joint_trajectory" for a in config["arms"].values()]
        action_names=[]
        for a in config["arms"].values():
            action_names += [a["controller"]+"/follow_joint_trajectory", a["gripper"]+"/gripper_command", a["gripper"]+"/grasp"]
        for action in action_names:
            n.create_subscription(GoalStatusArray,action+"/_action/status",
                lambda m,a=action:self._action_status(a,m),latched)
        self.executor=SingleThreadedExecutor();self.executor.add_node(n)
        self.thread=threading.Thread(target=self._spin,daemon=True);self.thread.start()
        deadline=time.monotonic()+8
        while time.monotonic()<deadline and (not self.description or not self.history or self.image is None or not self.camera or config["camera"]["frame"] not in self.tf):
            time.sleep(.05)
        if not self.description: self.close();raise RuntimeError("未收到robot_description")
        if config["camera"]["frame"] not in self.tf: self.close();raise RuntimeError("未收到相机光学坐标系的静态TF")
        tree=ET.fromstring(self.description);links={x.get("name") for x in tree.findall("link")}
        # Camera optical frames are supplied by the camera driver's static TF.
        pending=dict(self.tf)
        for _ in range(len(pending)+1):
            for child,(parent,t) in list(pending.items()):
                if child in links:pending.pop(child);continue
                if parent not in links:continue
                from scipy.spatial.transform import Rotation
                ET.SubElement(tree,"link",name=child)
                j=ET.SubElement(tree,"joint",name="autocalib_static_"+child,type="fixed")
                ET.SubElement(j,"parent",link=parent);ET.SubElement(j,"child",link=child)
                ET.SubElement(j,"origin",xyz=" ".join(map(str,t[:3,3])),rpy=" ".join(map(str,Rotation.from_matrix(t[:3,:3]).as_euler("xyz"))))
                links.add(child);pending.pop(child)
        self.model=URDFModel(ET.tostring(tree,encoding="unicode"))
        mode=create_mode(config["calibration"]["mode"])
        reference=mode.camera_parent(self.armcfg)
        camera_chain=self.model.chain(config["camera"]["frame"]);reference_chain=self.model.chain(reference)
        common=0
        while common<min(len(camera_chain),len(reference_chain)) and camera_chain[common]["name"]==reference_chain[common]["name"]:common+=1
        if any(j["kind"]!="fixed" for j in camera_chain[common:]+reference_chain[common:]):raise RuntimeError("相机与当前标定模式要求的安装坐标系不构成刚性连接："+reference)
        self.parameters=self._parameters()
        self.capabilities=Capabilities(True,self.parameters.get("interpolation_method")=="splines",True,
            "controller_deceleration" if self.parameters.get("constraints.decelerate_on_cancel") else "controller_hold_on_cancel")
        if tuple(self.parameters.get("joints",[]))!=self.names:raise RuntimeError("控制器关节名称/顺序与配置不同")
        self.motion_client=None;self.open_client=None;self.close_client=None
        self.gripper_controller=None
        self.gripper_transaction=MotionTransaction(config["motion"]["gripper_unresolved_path"], self.armcfg["gripper"])

    def _spin(self):
        try:self.executor.spin()
        except Exception as e:
            if not self.closed:self.fault=str(e)
    @staticmethod
    def stamp(m):return m.header.stamp.sec+m.header.stamp.nanosec*1e-9
    def _tf(self,m):
        for x in m.transforms:
            p,q=x.transform.translation,x.transform.rotation
            self.tf[x.child_frame_id]=(x.header.frame_id,from_pose([p.x,p.y,p.z],[q.x,q.y,q.z,q.w]))
    def _state(self,m):
        if len(m.name)!=len(m.position) or len(set(m.name))!=len(m.name):return
        s=Snapshot(dict(zip(m.name,m.position)),self.stamp(m),time.monotonic(),dict(zip(m.name,m.velocity)))
        with self.lock:self.history.append(s)
    def _group(self,topic,m):
        with self.lock:self.groups[topic]=(m,time.monotonic())
    def _camera(self,m):
        self.camera={"frame":m.header.frame_id,"width":m.width,"height":m.height,"k":list(m.k),"d":list(m.d),"distortion_model":m.distortion_model}
    def _image(self,m):
        if m.header.frame_id!=self.cfg["camera"]["frame"]:
            self.fault="图像来源坐标系与所选相机不一致："+m.header.frame_id;return
        if m.encoding not in ("rgb8","bgr8","mono8"):self.fault="不支持图像编码："+m.encoding;return
        c=1 if m.encoding=="mono8" else 3
        a=np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*c].reshape(m.height,m.width,c).copy()
        if m.encoding=="rgb8":a=cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
        if c==1:a=cv2.cvtColor(a[:,:,0],cv2.COLOR_GRAY2BGR)
        self.image=(a,self.stamp(m),time.monotonic())
    def _gripper(self,m,arm=None):
        arm=arm or self.arm
        with self.lock:
            self.grips[arm]=(m,time.monotonic())
            if arm==self.arm:self.grip=self.grips[arm]
    def _controller(self,m,arm):
        with self.lock:
            self.controllers[arm]=(m,time.monotonic())
            if arm==self.arm:self.ctrl=self.controllers[arm]
    def snapshot(self):
        if self.fault:raise RuntimeError(self.fault)
        now=time.monotonic();rosnow=self.node.get_clock().now().nanoseconds*1e-9
        with self.lock:
            if not self.history:raise RuntimeError("无关节反馈")
            s=self.history[-1];groups=dict(self.groups)
        if now-s.received>.4 or not -.05<rosnow-s.stamp<.4:raise RuntimeError("全身关节反馈过期")
        positions=dict(s.positions);vel=dict(s.velocities)
        for topic in self.cfg["monitored_groups"]:
            if topic not in groups:raise RuntimeError("缺少反馈："+topic)
            m,received=groups[topic]
            if now-received>.3 or not -.05<rosnow-self.stamp(m)<.3:raise RuntimeError("关节组反馈过期："+topic)
            if len(m.name)!=len(m.position) or len(m.velocity)!=len(m.name):raise RuntimeError("实际位置/速度字段缺失")
            positions.update(zip(m.name,m.position));vel.update(zip(m.name,m.velocity))
        if not np.isfinite(list(positions.values())).all() or not np.isfinite(list(vel.values())).all():raise RuntimeError("反馈含NaN/Inf")
        return Snapshot(positions,s.stamp,s.received,vel)
    def state_at(self,stamp,max_delta):
        with self.lock:hist=list(self.history)
        if not hist:raise ValueError("无同步反馈")
        s=min(hist,key=lambda x:abs(x.stamp-stamp))
        if abs(s.stamp-stamp)>max_delta:raise ValueError("图像与关节反馈不同步")
        return s
    def frame(self):
        image=self.image;camera=self.camera
        if image is None or camera is None:raise ValueError("等待所选相机："+self.cfg["camera"]["frame"])
        if time.monotonic()-image[2]>.5:raise ValueError("相机图像过期")
        age=self.node.get_clock().now().nanoseconds*1e-9-image[1]
        if not -.05 < age < .5:raise ValueError("相机源时间戳过期")
        if image[0].shape[:2] != (camera["height"],camera["width"]):
            raise ValueError("图像和CameraInfo尺寸不一致")
        if camera["frame"]!=self.cfg["camera"]["frame"]:raise ValueError("相机光学坐标系不匹配")
        if camera["distortion_model"] not in ("plumb_bob","rational_polynomial"):raise ValueError("不支持的畸变模型")
        return CameraFrame(image[0].copy(),dict(camera),image[1],image[2])
    def _wait(self,future,timeout,guard=lambda:None):
        end=time.monotonic()+timeout
        while not future.done():
            guard()
            if time.monotonic()>end:raise RuntimeError("控制器请求超时")
            if self.fault:raise RuntimeError(self.fault)
            time.sleep(.015)
        return future.result()
    def _parameters(self,armcfg=None):
        from rcl_interfaces.srv import GetParameters
        from rclpy.parameter import parameter_value_to_python
        keys=["joints","interpolation_method","interpolate_from_desired_state","constraints.decelerate_on_cancel","command_interfaces"]
        c=self.node.create_client(GetParameters,(armcfg or self.armcfg)["controller"]+"/get_parameters")
        if not c.wait_for_service(timeout_sec=3):raise RuntimeError("控制器参数服务不可用")
        response=self._wait(c.call_async(GetParameters.Request(names=keys)),3)
        self.node.destroy_client(c)
        return {k:parameter_value_to_python(v) for k,v in zip(keys,response.values)}
    def _action_status(self,action,message):
        with self.lock:
            self.action_status[action]=[(bytes(x.goal_info.goal_id.uuid),x.status) for x in message.status_list]
    def activity(self):
        own=set()
        for handle in (self.goal,self.grip_goal):
            if handle is not None and handle.accepted:
                own.add(bytes(handle.goal_id.uuid))
        tx=getattr(self,"transaction",None)
        if tx and tx.pending is not None and tx.receipt:
            own.add(bytes.fromhex(tx.receipt["goal_uuid"]))
        grip_tx=getattr(self,"gripper_transaction",None)
        if grip_tx and grip_tx.pending is not None and grip_tx.receipt:
            own.add(bytes.fromhex(grip_tx.receipt["goal_uuid"]))
        with self.lock: statuses=dict(self.action_status)
        external=[action for action,items in statuses.items() if any(status in (1,2,3) and identity not in own for identity,status in items)]
        publishers=[topic for topic in self.command_topics if self.node.count_publishers(topic)>0]
        return {"external":external+publishers,"action_status_observed":len(statuses),
                "scope":"ROS action目标及直接轨迹发布者；不仲裁绕过本控制器的命令"}
    def ready(self):
        tx=getattr(self,"transaction",None)
        if tx and (tx.failed or (tx.path.exists() and tx.pending is None)):
            raise RuntimeError("前一个运动终态未知，禁止开始新运动")
        for path in self.cfg["motion"].get("external_pending_paths",[]):
            if Path(path).exists():
                raise RuntimeError("已有程序存在未决运动："+path)
        gtx=getattr(self,"gripper_transaction",None)
        if gtx and (gtx.failed or gtx.path.exists()):raise RuntimeError("夹爪动作尚未确认结束，禁止移动手臂")
        s=self.snapshot()
        if hasattr(self,"action_status"):
            activity=self.activity()
            if activity["external"]:raise RuntimeError("机器人被其他程序占用："+",".join(activity["external"]))
        if not self.capabilities.quintic or self.parameters.get("interpolate_from_desired_state"):raise RuntimeError("控制器必须从实际反馈进行splines插值")
        # Snapshot remains the fresh hardware state for start/settle checks.
        # Tracking uses one controller update, never two asynchronous topic samples.
        controller = self.ctrl
        if controller is None:raise RuntimeError("等待轨迹控制器：未收到状态")
        self.check_tracking(*controller)
        return s
    def check_tracking(self, m, received):
        now = self.node.get_clock().now().nanoseconds / 1e9
        source_age = now - self.stamp(m)
        if time.monotonic() - received > .3 or not -.05 < source_age < .3:
            raise RuntimeError("等待轨迹控制器：状态时间戳或接收时间过期")
        if tuple(m.joint_names) != self.names:
            raise RuntimeError("控制器关节顺序改变")
        reference = np.asarray(m.reference.positions, dtype=float)
        actual = np.asarray(m.feedback.positions, dtype=float)
        expected = (len(self.names),)
        if reference.shape != expected or actual.shape != expected or not np.isfinite(reference).all() or not np.isfinite(actual).all():
            raise RuntimeError("控制器同帧目标/反馈无效；拒绝使用异步关节反馈替代")
        limit = float(self.cfg["motion"]["tracking_error_rad"])
        if not np.isfinite(limit) or limit <= 0:
            raise RuntimeError("跟踪误差阈值无效")
        delta = np.abs(reference - actual)
        if delta.max() > limit:
            i = int(delta.argmax())
            side = "右" if self.arm == "right" else "左"
            raise RuntimeError(
                f"{side}臂第 {i+1} 关节（{self.names[i]}）跟踪误差 {np.degrees(delta[i]):.3f}°"
                f" > 阈值 {np.degrees(limit):.3f}°；同帧目标 {np.degrees(reference[i]):.3f}°，"
                f"实际 {np.degrees(actual[i]):.3f}°，状态时间 {self.stamp(m):.6f}")

    def execute(self,traj,guard):
        if self.dry_run:raise RuntimeError("dry-run禁止发送运动")
        from rclpy.action import ActionClient
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        traj.validate();s=self.ready()
        if tuple(traj.names)!=self.names:raise RuntimeError("轨迹关节名称不匹配")
        if max(abs(s.positions[n]-traj.positions[0,i]) for i,n in enumerate(self.names))>.003:raise RuntimeError("轨迹起点与实际位置不一致，请重规划")
        if max(abs(s.velocities[n]) for n in self.names)>.01:raise RuntimeError("起点尚未静止")
        if self.motion_client is None:self.motion_client=ActionClient(self.node,FollowJointTrajectory,self.armcfg["controller"]+"/follow_joint_trajectory")
        if not self.motion_client.wait_for_server(timeout_sec=1):raise RuntimeError("轨迹动作服务不可用")
        goal=FollowJointTrajectory.Goal();goal.trajectory.joint_names=list(traj.names)
        # Point zero matches measured stopped state; every waypoint has q,v,a.
        for t,p,v,a in zip(traj.times,traj.positions,traj.velocities,traj.accelerations):
            ns=int(round(float(t)*1e9))
            goal.trajectory.points.append(JointTrajectoryPoint(positions=p.tolist(),velocities=v.tolist(),accelerations=a.tolist(),time_from_start=Duration(sec=ns//10**9,nanosec=ns%10**9)))
        from unique_identifier_msgs.msg import UUID
        from ..storage import digest
        tx=self.transaction
        pending=tx.send(lambda identity:self.motion_client.send_goal_async(
            goal,goal_uuid=UUID(uuid=list(identity))),guard,digest(traj))
        try:
            self.goal=self._wait(pending,3,guard)
            if not self.goal.accepted:
                tx.finish("REJECTED")
                raise RuntimeError("控制器拒绝轨迹")
            def monitor():guard();self.ready()
            result=self._wait(self.goal.get_result_async(),float(traj.times[-1])+5,monitor)
            tx.finish(result.status)
            if result.status!=4 or result.result.error_code!=0:
                raise RuntimeError("轨迹执行失败："+result.result.error_string)
        except BaseException:
            tx.fail()
            raise
        finally:self.goal=None

    def stop(self):
        tx=getattr(self,"transaction",None)
        if tx:tx.stop()
        gripper=getattr(self,"gripper_controller",None)
        if gripper:gripper.stop()

    def wait_stopped(self,timeout=10):
        gripper=getattr(self,"gripper_controller",None)
        if gripper:gripper.wait_for_stop()
        gtx=getattr(self,"gripper_transaction",None)
        if gtx:gtx.assert_idle()
        tx=self.transaction
        tx.stop()
        pending=tx.pending
        if pending is None:
            if tx.path.exists():raise RuntimeError("运动接受状态未知，记录已保留")
            return
        deadline=time.monotonic()+timeout
        remaining=lambda:max(.01,deadline-time.monotonic())
        try:
            handle=self._wait(pending,remaining())
            if not handle.accepted:
                tx.finish("REJECTED")
                return
            self._wait(handle.cancel_goal_async(),remaining())
            result=self._wait(handle.get_result_async(),remaining())
            tx.finish(result.status)
        except BaseException:
            tx.fail()
            raise

    def gripper_state(self,arm=None):
        grip=self.grips.get(arm or self.arm)
        if grip is None or time.monotonic()-grip[1]>.5:raise RuntimeError("夹爪反馈过期")
        m=grip[0]
        if not np.isfinite(m.width) or m.width<0:raise RuntimeError("夹爪开度反馈无效")
        now=self.node.get_clock().now().nanoseconds*1e-9
        if not -.05 <= now-self.stamp(m)<.5:raise RuntimeError("夹爪采样时间戳过期")
        return {"width":float(m.width),"moving":bool(m.moving),"grasped":bool(m.grasped)}
    def select_arm(self,config,arm):
        if arm not in config["arms"]:raise ValueError("未知机械臂")
        if arm==self.arm:return
        self.wait_stopped()
        self.transaction.assert_idle();self.gripper_transaction.assert_idle()
        if self.activity()["external"]:raise RuntimeError("其他控制程序正在使用机器人")
        snapshot=self.snapshot()
        if any(self.gripper_state(side)["moving"] for side in config["arms"]):raise RuntimeError("请等待两侧夹爪停稳")
        a=config["arms"][arm]
        if max(abs(snapshot.velocities[n]) for n in a["joints"])>.01:raise RuntimeError("目标机械臂尚未停稳")
        if config["camera"]!=self.cfg["camera"]:raise ValueError("本网页切换仅支持同一头部相机")
        parameters=self._parameters(a)
        if tuple(parameters.get("joints",[]))!=tuple(a["joints"]):raise RuntimeError("目标侧控制器关节顺序不匹配")
        if parameters.get("interpolation_method")!="splines" or parameters.get("interpolate_from_desired_state"):
            raise RuntimeError("目标侧控制器插值配置不支持")
        controller=self.controllers.get(arm)
        if controller is None or time.monotonic()-controller[1]>.3:raise RuntimeError("目标侧控制器反馈未就绪")
        from ..control.transaction import MotionTransaction
        old={k:getattr(self,k) for k in ("cfg","arm","armcfg","names","parameters","capabilities","ctrl","grip","motion_client","gripper_controller","transaction","gripper_transaction")}
        self.arm_resources[self.arm]={k:old[k] for k in ("motion_client","gripper_controller","transaction","gripper_transaction")}
        resources=self.arm_resources.get(arm) or {
            "motion_client":None,"gripper_controller":None,
            "transaction":MotionTransaction(config["motion"]["unresolved_path"],a["controller"]+"/follow_joint_trajectory"),
            "gripper_transaction":MotionTransaction(config["motion"]["gripper_unresolved_path"],a["gripper"])}
        try:
            with self.lock:
                self.cfg,self.arm,self.armcfg=config,arm,a
                self.names=tuple(a["joints"]);self.parameters=parameters
                self.capabilities=Capabilities(True,True,True,"controller_deceleration" if parameters.get("constraints.decelerate_on_cancel") else "controller_hold_on_cancel")
                self.ctrl=controller;self.grip=self.grips.get(arm)
                for k,v in resources.items():setattr(self,k,v)
            self.ready()
        except BaseException:
            with self.lock:
                for k,v in old.items():setattr(self,k,v)
            raise

    def gripper_capabilities(self):
        role=self.roles.get(self.arm+"_gripper")
        if role is None:raise RuntimeError("等待机器人发布夹爪能力")
        caps={k:float(getattr(role,k)) for k in ("min_width","max_width","min_speed","max_speed","min_force","max_force")}
        for quantity in ("width","speed","force"):
            lo,hi=caps["min_"+quantity],caps["max_"+quantity]
            if not np.isfinite([lo,hi]).all() or lo<0 or hi<=lo:raise RuntimeError("夹爪能力范围无效："+quantity)
        if caps["min_speed"]<=0:raise RuntimeError("夹爪最小速度无效")
        settings=self.cfg.get("gripper",{})
        speed=float(settings.get("closing_speed_m_s",caps["min_speed"]))
        if not caps["min_speed"]<=speed<=caps["max_speed"]:raise RuntimeError("夹爪速度配置超出硬件范围")
        return {**caps,"features":list(role.features),"model":role.model,
            "default_force_n":float(settings.get("default_force_n",80.)),
            "closing_speed_m_s":speed,"command_max_force_n":caps["max_force"]}

    def set_gripper(self,opened,guard,force_n=None):
        if self.dry_run:raise RuntimeError("dry-run禁止夹爪动作")
        self.ready()
        caps=self.gripper_capabilities()
        if self.gripper_controller is None:
            from ..control.gripper import GripperControl
            self.gripper_controller=GripperControl(self.node,self.arm,lambda arm:self.gripper_state(),
                lambda arm:self.gripper_capabilities(),self._wait,self.gripper_transaction)
        force=caps["default_force_n"] if force_n is None else float(force_n)
        width=caps["max_width"] if opened else caps["min_width"]
        return self.gripper_controller.execute("open" if opened else "grasp",width,force,guard)

    def resolve_mesh(self,uri):
        if uri.startswith("package://"):
            from ament_index_python.packages import get_package_share_directory
            package,relative=uri[len("package://"):].split("/",1)
            return Path(get_package_share_directory(package))/relative
        return Path(uri.removeprefix("file://"))
    def close(self):
        if self.closed:return
        self.stop()
        tx=getattr(self,"transaction",None)
        if tx and tx.pending is not None:
            try:self.wait_stopped(timeout=10)
            except Exception as error:print("运动终态未确认，记录保留："+str(error),flush=True)
        gripper=getattr(self,"gripper_controller",None)
        if gripper:
            try:gripper.wait_for_stop()
            except Exception as error:print("夹爪终态未确认，记录保留："+str(error),flush=True)
        self.closed=True
        self.executor.shutdown(timeout_sec=2);self.thread.join(timeout=2);self.node.destroy_node()
        if self.rclpy.ok():self.rclpy.shutdown()
