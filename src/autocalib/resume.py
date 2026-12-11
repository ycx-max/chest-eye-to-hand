"""Resume incomplete training by copying verified samples into a new audited session."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from .storage import read_samples, digest, Session, atomic
import shutil
from .math3d import distance
from .calibration.solver import validate_transform


def canonical_model(xml):
    root=ET.fromstring(xml)
    root[:]=sorted(root,key=lambda e:(e.tag,e.get("name","")))
    return ET.canonicalize(ET.tostring(root,encoding="unicode"),strip_text=True)


def mechanical_model(xml):
    # Driver-added optical/depth frames are nominal extrinsics, not the FK used in samples.
    # Calibrated camera-to-ee is recovered from the samples and checked against a live board observation.
    root=ET.fromstring(xml)
    links={e.get("name"):e for e in root.findall("link")}
    for joint in list(root.findall("joint")):
        if not joint.get("name","").startswith("autocalib_static_"):continue
        child=joint.find("child").get("link")
        link=links.get(child)
        if joint.get("type")!="fixed" or link is None or len(link):
            raise ValueError("自动补充的相机TF包含运动或实体几何，不能忽略")
        root.remove(joint);root.remove(link)
    return canonical_model(ET.tostring(root,encoding="unicode"))


def verified_training(path,cfg,arm,model_xml):
    path=Path(path).resolve()
    meta,samples=read_samples(path)
    old=meta["config"]
    if digest(old)!=meta["config_sha256"]:
        raise ValueError("原会话配置校验失败")
    mode=cfg["calibration"]["mode"]
    if meta["robot"]!=cfg["id"] or meta["arm"]!=arm or meta.get("calibration_mode")!=mode:
        raise ValueError("恢复会话的机器人、侧别或模式不匹配")
    if mode not in ("eye_in_hand","eye_to_hand"):raise ValueError("未知模式")
    if mode=="eye_to_hand":
        for key in ("tool","run_grasp","motion","expected_hostname","ros_domain_id","joint_state_topic","monitored_groups"):
            if old.get(key)!=cfg.get(key):raise ValueError("恢复时装夹或运动设置改变："+key)
        allowed={"sampling_rotation_deg","sampling_translation_m"}
        if {k:v for k,v in old["calibration"].items() if k not in allowed}!={k:v for k,v in cfg["calibration"].items() if k not in allowed}:
            raise ValueError("恢复时只允许改变采样器角度和平移范围")
        finished=path/"finish.json"
        if not finished.exists() or json.loads(finished.read_text()).get("status") not in ("CALCULATED","SAVED_ONLY"):
            raise ValueError("原会话尚未确认停止并保存")
    for key in ("board","camera","capture","collision"):
        if old[key]!=cfg[key]:
            raise ValueError("恢复会话配置不匹配："+key)
    if old["arms"][arm]!=cfg["arms"][arm] or old["fixed_joints"][arm]!=cfg["fixed_joints"][arm]:
        raise ValueError("恢复会话的机械臂/固定侧定义不匹配")
    for key in ("training_samples","validation_samples","acceptance"):
        if old["calibration"][key]!=cfg["calibration"][key]:
            raise ValueError("恢复会话的采样/验收设置不匹配")
    if mechanical_model((path/"robot.urdf").read_text())!=mechanical_model(model_xml):
        raise ValueError("机器人机械模型已改变，不能复用原训练组")
    train=sorted((s for s in samples if s["split"]=="train"),key=lambda s:s["index"])
    if any(s["split"]=="validation" for s in samples) or not 1<=len(train)<cfg["calibration"]["training_samples"]:
        raise ValueError("仅支持恢复尚未采满且没有验证组的训练会话")
    if [s["index"] for s in train]!=list(range(1,len(train)+1)):
        raise ValueError("原训练组编号不连续")
    a=cfg["arms"][arm]
    frames={"reference":a["reference_frame"],"ee":a["end_effector_frame"],"camera":cfg["camera"]["frame"]}
    camera=train[0]["camera"]
    for s in train:
        if s.get("mode")!=mode or s["frames"]!=frames or s["camera"]!=camera:
            raise ValueError("原训练数据混入不同模式、相机或坐标系")
        validate_transform(s["T_reference_ee"])
        validate_transform(s["board"]["T_camera_board"])
    return meta,train


def restore_training(flow,path):
    path=Path(path).resolve()
    meta,train=verified_training(path,flow.cfg,flow.arm,flow.hw.model.xml)
    wait_stopped=getattr(flow.hw.motion,"wait_stopped",None)
    if wait_stopped:wait_stopped()
    state=flow.hw.motion.ready()
    grip=flow.check_gripper_for_mode()
    fixed={n:train[0]["joints"][n] for n in flow.cfg["fixed_joints"][flow.arm]}
    for name,value in fixed.items():
        if abs(state.positions[name]-value)>.008:
            raise ValueError("恢复前固定侧/腰部/头部已移动："+name)
    flow.training=list(train)
    flow.initialize_mode(train[0])
    if len(train)>=12:
        coarse=flow.solve()
        t,a=flow.mode.extrinsic_change(coarse)
        if t>.08 or a>15:
            raise ValueError("恢复初算与名义相机安装位置差距过大")
        flow.mode.update(coarse)
        flow.bootstrapped=True
        if flow.mode.name=="eye_to_hand":flow.refresh_scene()
    frame=flow.hw.camera.frame()
    if flow.mode.name=="eye_to_hand":
        from .calibration.capture import capture
        fresh_after=frame.stamp
        record,_=capture(flow.hw,flow.detector,flow.names,flow.reference,flow.tip,None,flow.guard)
        if record["image_stamp"]<=fresh_after:raise ValueError("恢复前图像不是新的采集帧")
        camera=record["camera"]
        observed=record["board"]
        predicted=flow.mode.predict_board(np.array(record["T_reference_ee"]))
        state=flow.hw.motion.ready()
    else:
        camera=frame.intrinsics
        observed=flow.detector.estimate(frame.image,frame.intrinsics)
        predicted=flow.mode.predict_board(flow.hw.model.fk(state.positions,flow.tip,flow.reference))
    if digest(camera)!=digest(train[0]["camera"]):
        raise ValueError("恢复前相机内参或分辨率已改变")
    t,a=distance(predicted,np.array(observed["T_camera_board"]))
    position_limit,angle_limit=(.020,5.) if flow.mode.name=="eye_to_hand" else (.005,1.)
    if t>position_limit or a>angle_limit:
        raise ValueError(f"恢复前板位姿不一致（{t*1000:.1f} mm / {a:.2f}°），检查板子/机器人安装是否移动")
    flow.anchor_q=np.array([train[0]["joints"][n] for n in flow.names])
    flow.check_q(np.array([state.positions[n] for n in flow.names]),state.positions,vision=False)
    config={**flow.cfg,"selected_arm":flow.arm,"model_sha256":digest(flow.hw.model.xml),
            "resume_source":str(path),"source_config_sha256":meta["config_sha256"]}
    new=Session(flow.root,flow.cfg["id"],flow.arm,config,mode=flow.mode.name)
    (new.path/"robot.urdf").write_text(flow.hw.model.xml)
    copied=[]
    for record in train:
        image=path/record["image"]
        if cv2.imread(str(image)) is None:raise ValueError("原训练图像损坏")
        rel=Path("samples")/"train"/f"{record['index']:03d}.png"
        target=new.path/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(image,target)
        saved={**record,"source_session":str(path),"source_index":record["index"],
               "source_record_sha256":digest(record),"source_config_sha256":record["config_sha256"],
               "config_sha256":new.config_hash,"image":str(rel)}
        atomic(target.with_suffix(".json"),saved)
        copied.append(saved)
    flow.session=new
    flow.training=copied
    flow.validation=[];flow.frozen=None;flow.stage="train"
    flow.anchor_q=np.array([train[0]["joints"][n] for n in flow.names])
    flow.anchor_board=np.array(train[0]["board"]["T_camera_board"])
    flow.fixed=fixed;flow.grip_width=grip["width"]
    flow.camera_signature=digest(camera)
    progress=json.loads((path/"progress.json").read_text()) if (path/"progress.json").exists() else {}
    flow.candidate_batches["train"]=progress.get("candidate_batches",{}).get("train",0)+1
    flow.reset_candidates("train")
    new.event("restored_training",source=str(path),count=len(copied),source_records_sha256=digest(train),
              board_position_difference_m=t,board_rotation_difference_deg=a,
              nominal_camera_tf_changed=canonical_model((path/"robot.urdf").read_text())!=canonical_model(flow.hw.model.xml),
              planning_joint_range="hardware_limits",speed_scale=flow.cfg["motion"].get("speed_scale",1.))
    flow.say("PAUSED",f"已恢复 {len(copied)} 组训练数据；确认板子保持固定后，点击“重新检查并继续”")
