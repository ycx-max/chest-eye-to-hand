import time
import numpy as np

def settle(hw,names,target,guard,seconds=1.,timeout=8.):
    end=time.monotonic()+timeout;since=None;anchor=None
    while time.monotonic()<end:
        guard();s=hw.state.snapshot();q=np.array([s.positions[n] for n in names])
        v=np.array([s.velocities[n] for n in names])
        good=np.max(np.abs(v))<.006 and (target is None or np.max(np.abs(q-target))<.003)
        if anchor is None or np.max(np.abs(q-anchor))>.0015:since=None;anchor=q
        if not good:since=None;anchor=q
        elif since is None:since=time.monotonic();anchor=q
        elif time.monotonic()-since>=seconds:return s
        time.sleep(.03)
    raise RuntimeError("机械臂未在规定时间内停稳")

def capture(hw,detector,names,reference,tip,target,guard,seconds=None):
    from ..math3d import distance
    limits = getattr(detector, "limits", {})
    seconds = limits.get("stable_seconds", 2.) if seconds is None else seconds
    settle(hw,names,target,guard,seconds,timeout=max(8.,seconds+5.))
    count = limits.get("burst_frames", 1)
    if not isinstance(count,int) or not 1 <= count <= 15:
        raise ValueError("burst_frames必须为1～15的整数")
    burst, images = [], []
    previous_stamp = None
    for _ in range(count):
        deadline = time.monotonic()+4.
        while True:
            guard()
            frame=hw.camera.frame()
            if previous_stamp is None or frame.stamp-previous_stamp >= limits.get("burst_interval_s",.2):
                break
            if time.monotonic() >= deadline:raise ValueError("连续采集未收到新的相机帧")
            time.sleep(.015)
        if time.monotonic()-frame.received > limits.get("max_age_seconds",.4):
            raise ValueError("相机画面过期")
        paired=hw.state.state_at(frame.stamp,limits.get("max_pair_delta_seconds",.04))
        if target is not None and max(abs(paired.positions[n]-target[i]) for i,n in enumerate(names))>.003:
            raise ValueError("图像对应时刻的关节未到位")
        board=detector.estimate(frame.image,frame.intrinsics)
        guard()
        record={"T_reference_ee":hw.model.fk(paired.positions,tip,reference).tolist(),
            "board":board,"camera":frame.intrinsics,"image_stamp":frame.stamp,
            "joint_stamp":paired.stamp,"sync_delta_seconds":abs(frame.stamp-paired.stamp),
            "joints":dict(paired.positions),"frames":{"reference":reference,"ee":tip,"camera":frame.intrinsics["frame"]}}
        burst.append(record);images.append(frame.image);previous_stamp=frame.stamp
    first=burst[0]
    for row in burst:
        if row["camera"] != first["camera"]:raise ValueError("连续采集期间内参改变")
        if row["board"].get("corner_ids") != first["board"].get("corner_ids"):
            raise ValueError("连续帧角点编号不一致")
        if set(row["joints"]) != set(first["joints"]):raise ValueError("连续帧关节集合改变")
        if max(abs(row["joints"][n]-first["joints"][n]) for n in first["joints"]) > limits.get("max_joint_range_rad",.0015):
            raise ValueError("连续采集期间机器人尚未稳定")
        t,a=distance(np.array(row["board"]["T_camera_board"]),np.array(first["board"]["T_camera_board"]))
        if t > limits.get("burst_max_pose_m",.001) or a > limits.get("burst_max_pose_deg",.3):
            raise ValueError("连续帧标定板位姿未稳定")
        p=np.array(row["board"]["image_corners"]);p0=np.array(first["board"]["image_corners"])
        if p.shape!=p0.shape or np.linalg.norm(p-p0,axis=1).max()>limits.get("burst_max_pixel_range",1.):
            raise ValueError("连续帧角点抖动过大")
    chosen=min(range(len(burst)),key=lambda i:burst[i]["board"]["reprojection_rms_px"])
    record=dict(burst[chosen])
    record["stable_burst"]={"frame_count":len(burst),"representative_index":chosen,
        "observations":[{"image_stamp":b["image_stamp"],"joint_stamp":b["joint_stamp"],
        "joints":b["joints"],"T_reference_ee":b["T_reference_ee"],"board":b["board"]} for b in burst],
        "note":"保留全部观测数字和代表帧原图；不把同姿态多帧当成多个训练姿态"}
    return record,images[chosen]

def start_roi(board,camera,roi):
    p=np.asarray(board.get("outline_image_corners",board["image_corners"]))/[camera["width"],camera["height"]]
    x0,y0,x1,y1=roi
    return bool(np.all(p>=[x0,y0]) and np.all(p<=[x1,y1]))
