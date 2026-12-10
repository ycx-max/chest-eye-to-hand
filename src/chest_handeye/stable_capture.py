"""Auditable stable bursts: seven frames count as ONE physical pose."""
import copy,hashlib,threading,time
from collections import deque
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import rotation_angle_deg,make_transform
from .vision import planar_pose
from .workflow import hash_data,write_json

POLICY={'minimum_dwell_seconds':4.,'joint_window_seconds':1.5,
        'maximum_joint_speed_rad_s':.003,'maximum_joint_range_rad':.0005,
        'maximum_feedback_gap_seconds':.15,'frame_count':7,'frame_interval_seconds':.20,
        'maximum_image_age_seconds':.40,'corner_rms_motion_px':.25,
        'corner_max_motion_px':.75,'first_last_drift_rms_px':.25,
        'minimum_square_px':8.5,'maximum_view_tilt_deg':40.,
        'attempt_timeout_seconds':25.,'maximum_attempts':3}

class UnstableBurst(ValueError):pass

def image_geometry(obs):
    C=np.asarray(obs['T_camera_board']);p=C[:3,:3]@np.array([.05,.035,0])+C[:3,3]
    tilt=float(np.degrees(np.arccos(np.clip(abs(np.dot(C[:3,2],p)/np.linalg.norm(p)),0,1))))
    g=np.asarray(obs['points_px']).reshape(8,11,2)
    h=np.diff(g,axis=1);v=np.diff(g,axis=0)
    spacing=float(min(np.linalg.norm(h,axis=2).min(),np.linalg.norm(v,axis=2).min()))
    a,b=h[:-1],v[:,:-1];area=np.abs(a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0])
    altitude=float(np.min(area/np.maximum(np.linalg.norm(a,axis=2),np.linalg.norm(b,axis=2))))
    return {'tilt_to_center_view_deg':tilt,'minimum_square_px':spacing,'minimum_cell_altitude_px':altitude}

def joint_evidence(rows,names,policy,required_seconds=0.):
    if len(rows)<2:raise UnstableBurst('反馈窗口不足')
    times=np.array([r['monotonic'] for r in rows]);stamps=np.array([r['stamp'] for r in rows])
    if times[-1]-times[0]<required_seconds:raise UnstableBurst('反馈稳定窗口尚未完整')
    if np.max(np.diff(times))>policy['maximum_feedback_gap_seconds']:raise UnstableBurst('反馈采样间隙过大')
    if np.min(np.diff(stamps))<0 or stamps[-1]-stamps[0]<required_seconds-.1:raise UnstableBurst('反馈源时间戳未连续推进')
    q=np.array([[r['positions'][n] for n in names] for r in rows])
    v=np.array([[r['velocities'][n] for n in names] for r in rows])
    if not np.isfinite(q).all() or not np.isfinite(v).all():raise UnstableBurst('反馈存在非有限值')
    span=np.ptp(q,axis=0);speed=np.max(np.abs(v))
    if speed>=policy['maximum_joint_speed_rad_s']:raise UnstableBurst('实际关节速度超过拍照门槛')
    if span.max()>=policy['maximum_joint_range_rad']:raise UnstableBurst('实际关节在拍照窗口内仍有移动')
    return {'duration_seconds':float(times[-1]-times[0]),'source_duration_seconds':float(stamps[-1]-stamps[0]),
            'maximum_speed_rad_s':float(speed),'joint_ranges_rad':span.tolist(),
            'maximum_poll_gap_seconds':float(np.diff(times).max()),'sample_count':len(rows)}

def image_evidence(frames,policy):
    stamps=np.array([f['image_stamp'] for f in frames])
    if len(frames)!=policy['frame_count'] or np.min(np.diff(stamps))<policy['frame_interval_seconds']-.015:
        raise UnstableBurst('需要间隔足够的七张独立源图像')
    ids=[f['observation']['corner_ids'] for f in frames]
    if any(i!=list(range(88)) for i in ids):raise UnstableBurst('棋盘角点编号不一致')
    points=np.array([f['observation']['points_px'] for f in frames])
    median=np.median(points,axis=0);norm=np.linalg.norm(points-median,axis=2)
    rms=np.sqrt(np.mean(norm**2,axis=1));drift=float(np.sqrt(np.mean(np.sum((points[-1]-points[0])**2,axis=1))))
    if rms.max()>policy['corner_rms_motion_px'] or norm.max()>policy['corner_max_motion_px'] or drift>policy['first_last_drift_rms_px']:
        raise UnstableBurst('图像角点仍在晃动，整组照片不计入标定')
    return {'frame_rms_vs_median_px':rms.tolist(),'maximum_corner_motion_px':float(norm.max()),
            'first_last_drift_rms_px':drift,'image_span_seconds':float(stamps[-1]-stamps[0])}

class FeedbackSampler:
    def __init__(self,robot):
        self.robot=robot;self.rows=deque();self.error=None;self.end=threading.Event();self.lock=threading.Lock()
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def run(self):
        try:
            while not self.end.is_set():
                s=self.robot.snapshot()
                row={k:copy.deepcopy(s[k]) for k in ('stamp','positions','velocities')}
                row['monotonic']=time.monotonic()
                with self.lock:self.rows.append(row)
                self.end.wait(.025)
        except Exception as e:self.error=e
    def read(self):
        if self.error:raise RuntimeError('拍照反馈监测失败：'+str(self.error))
        with self.lock:return list(self.rows)
    def close(self):
        self.end.set();self.thread.join(timeout=1.)

def wait_ready(flow,sampler,policy,started,deadline):
    while time.monotonic()<deadline:
        flow.guard();rows=sampler.read();now=time.monotonic()
        # Include the sample immediately before the window boundary.
        boundary=now-policy['joint_window_seconds']
        start=max(0,next((i for i,r in enumerate(rows) if r['monotonic']>=boundary),len(rows))-1)
        window=rows[start:]
        if now-started>=policy['minimum_dwell_seconds']:
            try:
                proof=joint_evidence(window,flow.names,policy,policy['joint_window_seconds'])
                return window[0]['monotonic'],proof
            except UnstableBurst:pass
        time.sleep(.025)
    raise UnstableBurst('25秒内未满足停稳拍照条件')

def capture(flow,split):
    policy=copy.deepcopy(flow.config['capture']['stable_burst'])
    flow.require_board();flow.require_valid_mount()
    if flow.session is None or split not in flow.samples:raise ValueError('请先建立会话并选择样本用途')
    if split=='train' and flow.result is not None:raise ValueError('训练结果已经冻结')
    if split=='validation' and flow.result is None:raise ValueError('验证前必须冻结训练')
    number=len(flow.samples[split])+1
    attempt_root=flow.session/'capture_bursts'/split/('%03d'%number)
    attempt_root.mkdir(parents=True,exist_ok=True)
    for attempt in range(policy['maximum_attempts']):
        dest=attempt_root/('attempt_%d'%time.time_ns());dest.mkdir()
        started=time.monotonic();deadline=started+policy['attempt_timeout_seconds']
        sampler=FeedbackSampler(flow.robot);frames=[];raws=[];summary={'policy':policy,'accepted':False,'split':split,'index':number}
        try:
            stable_start,pre=wait_ready(flow,sampler,policy,started,deadline)
            ready_ros=flow.robot.node.get_clock().now().nanoseconds*1e-9
            last_stamp=None
            first_dwell=None
            while len(frames)<policy['frame_count']:
                if time.monotonic()>deadline:raise UnstableBurst('稳定拍摄超时')
                flow.guard()
                image,camera,stamp=flow.robot.frame()
                if hash_data(camera)!=flow.camera_signature:raise RuntimeError('拍照期间相机内参变化')
                if stamp<ready_ros or (last_stamp is not None and stamp-last_stamp<policy['frame_interval_seconds']):
                    time.sleep(.025);continue
                if not -.05<=flow.robot.frame_age(stamp)<=policy['maximum_image_age_seconds']:raise UnstableBurst('图像源时间戳过期')
                if first_dwell is None:first_dwell=time.monotonic()-started-flow.robot.frame_age(stamp)
                paired=flow.robot.paired_state(stamp)
                success,raw=cv2.imencode('.png',image)
                if not success:raise RuntimeError('图像编码失败')
                raw=raw.tobytes();picture=dest/('%02d.png'%(len(frames)+1));picture.write_bytes(raw)
                obs=flow.board.estimate(image,camera)
                if obs.get('purpose')=='monitor_only':raise ValueError('监控帧不可代替标定检测')
                geometry=image_geometry(obs)
                if geometry['minimum_square_px']<policy['minimum_square_px'] or geometry['tilt_to_center_view_deg']>policy['maximum_view_tilt_deg']:
                    raise ValueError('实际姿态不满足本轮成像质量限制')
                row={'image':str(picture.relative_to(flow.session)),'image_sha256':hashlib.sha256(raw).hexdigest(),
                     'image_stamp':stamp,'joint_stamp':paired['stamp'],'pair_delta_seconds':abs(stamp-paired['stamp']),
                     'joints':paired['positions'],'joint_velocities':paired['velocities'],
                     'T_reference_ee':flow.robot.model.pose(paired['positions'],flow.tip,flow.reference).tolist(),
                     'observation':obs,'image_geometry':geometry}
                frames.append(row);raws.append(raw);last_stamp=stamp
                write_json(dest/('%02d.json'%len(frames)),row)
                evidence_rows=[r for r in sampler.read() if r['monotonic']>=stable_start]
                joint_evidence(evidence_rows,flow.names,policy,policy['joint_window_seconds'])
            # Include feedback through completion of the final detection.
            flow.guard();time.sleep(.03)
            feedback=[r for r in sampler.read() if r['monotonic']>=stable_start]
            joint=joint_evidence(feedback,flow.names,policy,policy['joint_window_seconds'])
            visual=image_evidence(frames,policy)
            points=np.mean([f['observation']['points_px'] for f in frames],axis=0)
            K=np.asarray(camera['k']).reshape(3,3);D=np.asarray(camera['d'])
            C,rms=planar_pose(flow.board.objects,points,K,D,flow.config['board']['max_rms_px'])
            As=np.asarray([f['T_reference_ee'] for f in frames])
            A=make_transform(Rotation.from_matrix(As[:,:3,:3]).mean().as_matrix(),np.mean(As[:,:3,3],axis=0))
            representative=frames[len(frames)//2]
            observation=copy.deepcopy(representative['observation'])
            observation.update(T_camera_board=C.tolist(),points_px=points.tolist(),reprojection_rms_px=rms,
                               measurement_source='mean_of_7_independently_detected_corner_sets')
            projected=cv2.projectPoints(flow.board.objects,cv2.Rodrigues(C[:3,:3])[0],C[:3,3],K,D)[0].reshape(-1,2)
            all_error=np.linalg.norm(np.array([f['observation']['points_px'] for f in frames])-projected,axis=2)
            summary.update(accepted=True,pre_capture_joint_evidence=pre,joint_evidence=joint,image_evidence=visual,
                dwell_before_first_image_seconds=first_dwell,
                representative_frame_index=4,effective_observation='mean_of_7_corner_sets',effective_fk='mean_of_7_individual_fk',
                projected_to_all_frames_rms_px=float(np.sqrt(np.mean(all_error**2))),
                projected_to_all_frames_max_px=float(all_error.max()),
                mean_vs_representative_corner_rms_px=float(np.sqrt(np.mean(np.sum((points-np.array(representative['observation']['points_px']))**2,axis=1)))),
                individual_pnp_rms_px=[f['observation']['reprojection_rms_px'] for f in frames])
            for prior in flow.samples['train']+flow.samples['validation']:
                old=np.asarray(prior['T_reference_ee'])
                if np.linalg.norm(A[:3,3]-old[:3,3])<.004 and rotation_angle_deg(A[:3,:3].T@old[:3,:3])<2.5:
                    raise ValueError('该姿态与已有样本过近')
            directory=flow.session/'samples'/split;directory.mkdir(parents=True,exist_ok=True)
            picture=directory/('%03d.png'%number);picture.write_bytes(raws[len(raws)//2])
            record={k:copy.deepcopy(representative[k]) for k in ('joints','image_stamp','joint_stamp','pair_delta_seconds')}
            record.update(index=number,split=split,T_reference_ee=A.tolist(),representative_T_reference_ee=representative['T_reference_ee'],
                observation=observation,image=str(picture.relative_to(flow.session)),image_sha256=hashlib.sha256(raws[len(raws)//2]).hexdigest(),
                camera_sha256=flow.camera_signature,capture_burst={'directory':str(dest.relative_to(flow.session)),
                'frames':frames,'summary':summary,'representative_image_only':True,'representative_joints_only':True})
            if flow.manual_mount:record['mount_monitor']=flow.check_manual_mount()
            write_json(dest/'feedback.json',feedback);write_json(dest/'summary.json',summary)
            write_json(directory/('%03d.json'%number),record);flow.samples[split].append(record)
            if split=='validation':flow.validate()
            flow.message='已保存稳定多帧样本 %s %d'%(split,number);flow.save_status();return
        except Exception as e:
            summary.update(accepted=False,error=str(e),captured_frames=len(frames))
            write_json(dest/'summary.json',summary)
            with sampler.lock:write_json(dest/'feedback.json',list(sampler.rows))
            if not isinstance(e,UnstableBurst) or attempt+1==policy['maximum_attempts']:raise
            flow.event('unstable_burst_rejected',split=split,index=number,reason=str(e))
        finally:sampler.close()
