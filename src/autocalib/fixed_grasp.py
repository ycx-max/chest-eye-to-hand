"""Audited contact pairs for ONE unchanged grasp; never a generic collision whitelist."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .calibration.solver import validate_transform
from .math3d import distance
from .tool_geometry import box_transform

LINKS={"right_gripper_base_link","right_gripper_left_bar_link","right_gripper_right_bar_link",
       "right_gripper_left_parallel_bar_link","right_gripper_right_parallel_bar_link"}

def corners(boxes):
    points=[]
    for box in boxes:
        t=box_transform(box);half=np.asarray(box["size_m"])/2
        for sign in itertools.product([-1,1],repeat=3):
            points.append(t[:3,3]+t[:3,:3]@(np.asarray(sign)*half))
    return np.asarray(points)

def import_plan(cfg,path,arm):
    raw=Path(path).read_bytes();plan=json.loads(raw);source=cfg["tool"].get("source",{})
    if hashlib.sha256(raw).hexdigest()!=source.get("plan_sha256"):
        raise ValueError("接触基线来源与默认包络记录不一致")
    a=cfg["arms"][arm]
    if (arm!="right" or a["end_effector_frame"]!="right_arm_ee" or plan["arm"]!=arm
        or plan["config"]["robot"]["hostname"]!=cfg["id"]
        or plan["config"]["robot"]["reference"]!=a["reference_frame"]):
        raise ValueError("固定装夹基线的机器人/坐标系不匹配")
    if plan["config"]["tool"]["boxes_ee"]!=cfg["tool"]["ee_collision_boxes"]:
        raise ValueError("包络尺寸、方向或顺序已改变，不能继承接触配对")
    fixed={n:plan["all_anchor_positions"][n] for n in cfg["fixed_joints"][arm]}
    cfg["run_grasp"]={"source_plan":str(Path(path).resolve()),"source_sha256":hashlib.sha256(raw).hexdigest(),
        "baseline":plan["invariant_assembly"],"fixed_positions":fixed,
        "gripper_width_m":plan["gripper_anchor"]["width"],
        "anchor_tool_points":plan["anchor_tool_corners_reference"],
        "maximum_tool_displacement_m":min(.08,float(plan["max_envelope_m"])),
        "wrist_limits":plan["wrist_operating_limits"]}
    # Use the already exercised loaded-arm speed, preserving all geometric checks.
    for key in ("velocity_rad_s","acceleration_rad_s2","jerk_rad_s3"):
        cfg["motion"][key]=min(cfg["motion"][key],plan["config"]["motion"][key])
    cfg["motion"]["collision_joint_step_rad"]=min(cfg["motion"]["collision_joint_step_rad"],.004)
    return cfg

class FixedGrasp:
    def __init__(self,model,cfg,arm):
        self.model=model;self.arm=arm;self.a=cfg["arms"][arm];self.tip=self.a["end_effector_frame"]
        self.reference=self.a["reference_frame"];self.data=cfg["run_grasp"]
        evidence=self.data["baseline"]
        self.pairs={(int(i),link) for i,link in evidence["pairs"]}
        self.baselines={link:validate_transform(m).copy() for link,m in evidence["relative"].items()}
        boxes=cfg["tool"]["ee_collision_boxes"]
        if any(link not in {n.replace("right_",arm+"_") for n in LINKS} or i<0 or i>=len(boxes) for i,link in self.pairs):
            raise ValueError("固定装夹接触对越界")
        if set(self.baselines)!={link for _,link in self.pairs}:raise ValueError("接触基线不完整")
        self.points=corners(boxes)
        self.anchor=np.asarray(self.data["anchor_tool_points"],dtype=float)
        if self.anchor.shape!=self.points.shape or not np.isfinite(self.anchor).all():
            raise ValueError("旧工位范围数据无效")
        self.maximum=float(self.data["maximum_tool_displacement_m"])
        if not 0<self.maximum<=.08:raise ValueError("工位范围超限")
        if model.rigid_root(arm+"_gripper_base_link")!=model.rigid_root(self.tip):
            raise ValueError("夹爪底座与末端不是刚性连接")

    def check(self,positions):
        for name,old in self.data["fixed_positions"].items():
            if name not in positions or not np.isfinite(positions[name]) or abs(positions[name]-old)>.002:
                raise RuntimeError("原工位固定关节发生变化："+name)
        width=positions.get(self.arm+"_gripper_finger_joint",float("nan"))
        if not np.isfinite(width) or abs(width-self.data["gripper_width_m"])>.0015:
            raise RuntimeError("当前夹持宽度与已确认装夹不一致")
        for link,old in self.baselines.items():
            if link!=self.arm+"_gripper_base_link":
                joint=self.model.by_child[link]["name"]
                if joint not in positions or not np.isfinite(positions[joint]):
                    raise RuntimeError("缺少实测夹爪连杆反馈："+joint)
            try:t,a=distance(self.model.fk(positions,link,self.tip),old)
            except (ValueError,KeyError) as error:raise RuntimeError("装夹基线反馈无效："+str(error)) from error
            if t>.0002 or a>.2:
                raise RuntimeError("夹爪连杆相对末端的安装关系改变："+link)
        q=np.array([positions[n] for n in self.a["joints"]]);limits=self.data["wrist_limits"]
        pitch,yaw=np.abs(np.degrees(q[-2:]))
        if (pitch>limits["maximum_abs_pitch_deg"] or yaw>limits["maximum_abs_yaw_deg"]
            or pitch+yaw>limits["maximum_sum_abs_pitch_yaw_deg"]):
            raise ValueError("超出保守腕部操作范围")
        t=self.model.fk(positions,self.tip,self.reference)
        points=self.points@t[:3,:3].T+t[:3,3]
        if np.linalg.norm(points-self.anchor,axis=1).max()>self.maximum:
            raise ValueError("夹持物超出已确认工位80mm运动范围")

def record_operator_mount(model,cfg,arm,positions,grip):
    """Rebind the exact audited contact profile to a newly operator-confirmed grasp."""
    from copy import deepcopy
    new=deepcopy(cfg)
    new.pop("run_grasp",None)
    path=new.get("operator_mount_plan") or new["tool"].get("source",{}).get("plan")
    if not path:
        # Public configuration is self-contained; contact exceptions are opt-in.
        profile=new["tool"].get("contact_profile",{})
        pairs=profile.get("pairs",[]) if profile.get("enabled") is True else []
        reference_arm=profile.get("reference_arm",arm)
        if reference_arm not in ("left","right"):raise ValueError("接触模板参考侧无效")
        if arm!=reference_arm and (pairs or new["tool"].get("profile_id")=="example_held_board"):
            t,a=distance(model.fk(positions,arm+"_gripper_base_link",arm+"_arm_ee"),
                         model.fk(positions,reference_arm+"_gripper_base_link",reference_arm+"_arm_ee"))
            if t>1e-5 or a>.01:raise ValueError("左右夹爪安装坐标不同，不能直接复用默认包络")
        allowed={n.replace("right_",reference_arm+"_",1) for n in LINKS}
        for pair in pairs:
            if (not isinstance(pair,(list,tuple)) or len(pair)!=2 or type(pair[0]) is not int
                or not 0<=pair[0]<len(new["tool"]["ee_collision_boxes"]) or pair[1] not in allowed):
                raise ValueError("固定装夹接触对越界")
        pairs=[[i,link.replace(reference_arm+"_",arm+"_",1)] for i,link in pairs]
        new["run_grasp"]={"baseline":{"pairs":pairs,"relative":{}},
            "maximum_tool_displacement_m":float(new["motion"].get("tool_workspace_radius_m",.08)),
            "wrist_limits":new["motion"].get("wrist_operating_limits",{
                "maximum_abs_pitch_deg":56.282,"maximum_abs_yaw_deg":46.,
                "maximum_sum_abs_pitch_yaw_deg":100.}),
            "contact_policy":"operator_configured" if pairs else "no_exemptions"}
        for key,limit in (("velocity_rad_s",.025),("acceleration_rad_s2",.08),("jerk_rad_s3",.3)):
            new["motion"][key]=min(float(new["motion"].get(key,limit)),limit)
        new["motion"]["collision_joint_step_rad"]=min(float(new["motion"].get("collision_joint_step_rad",.004)),.004)
    else:
        if arm=="left":
            source=deepcopy(new)
            source["tool"].update(arm="right",end_effector_frame="right_arm_ee")
            import_plan(source,path,"right")
            left=model.fk(positions,"left_gripper_base_link","left_arm_ee")
            right=model.fk(positions,"right_gripper_base_link","right_arm_ee")
            t,a=distance(left,right)
            if t>1e-5 or a>.01:raise ValueError("左右夹爪安装坐标不同，不能直接复用默认包络")
            new["motion"]=source["motion"]
            new["run_grasp"]=source["run_grasp"]
            new["run_grasp"]["baseline"]["pairs"]=[[i,link.replace("right_","left_",1)] for i,link in new["run_grasp"]["baseline"]["pairs"]]
            new["run_grasp"]["contact_profile_mapped_from"]="right"
        else:
            import_plan(new,path,arm)
    data=new["run_grasp"];a=new["arms"][arm];tip=a["end_effector_frame"]
    pairs=data["baseline"]["pairs"]
    links={link for _,link in pairs}
    for link in links:
        if link!=arm+"_gripper_base_link":
            joint=model.by_child[link]["name"]
            if joint not in positions or not np.isfinite(positions[joint]):
                raise ValueError("缺少实测夹爪连杆反馈："+joint)
    width=float(grip["width"])
    joint_width=float(positions.get(arm+"_gripper_finger_joint",float("nan")))
    if grip["moving"] or not np.isfinite([width,joint_width]).all() or abs(width-joint_width)>.001:
        raise ValueError("夹爪尚未停稳或开度反馈不同步")
    t=model.fk(positions,tip,a["reference_frame"])
    points=corners(new["tool"]["ee_collision_boxes"])
    data.update(
        baseline={"pairs":pairs,"relative":{link:model.fk(positions,link,tip).tolist() for link in links}},
        fixed_positions={n:float(positions[n]) for n in new["fixed_joints"][arm]},
        gripper_width_m=width,anchor_tool_points=(points@t[:3,:3].T+t[:3,3]).tolist(),
        operator_confirmed=True,baseline_kind="current_operator_mount")
    FixedGrasp(model,new,arm).check(positions)
    return new
