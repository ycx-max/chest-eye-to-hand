"""Supervised chest-camera mount consistency monitor; nominal TF is planning-only."""
import collections,hashlib,json,threading,time
import numpy as np
from .geometry import invert,rotation_angle_deg
from .vision import Board

class ChestMountMonitor:
    def __init__(self,robot,config,initial_observation):
        self.robot,self.config=robot,config
        self.detector=Board(config['board'])
        self.points=np.asarray(initial_observation['points_px'])
        self.camera_frame=config['robot']['camera_frame']
        self.latest=self.baseline=None
        self.history=collections.deque(maxlen=20)
        self.lock=threading.RLock();self.quit=threading.Event();self.fault=None
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def fresh(self,record):
        if record is None or time.monotonic()-record['received']>.4 or not -.05<=self.robot.frame_age(record['stamp'])<.4:
            raise RuntimeError('胸部装夹监测图像过期')
        if record.get('error'):raise RuntimeError('胸部装夹监测：'+record['error'])
    def metrics(self,current,baseline):
        self.fresh(current)
        if current['camera_signature']!=baseline['camera_signature']:raise RuntimeError('相机内参变化')
        a,b=baseline['T_ee_board_nominal'],current['T_ee_board_nominal']
        mm=float(np.linalg.norm(a[:3,3]-b[:3,3])*1000);deg=rotation_angle_deg(a[:3,:3].T@b[:3,:3])
        return {'translation_mm':mm,'rotation_deg':deg,'displacement_policy':'warn',
          'warning':'名义外参下的装夹一致性变化，仅提示' if mm>2 or deg>1 else None,
          'corner_count':current['observation']['corner_count'],
          'reprojection_rms_px':current['observation']['reprojection_rms_px'],
          'image_stamp':current['stamp'],'camera_frame':self.camera_frame,
          'monitor_type':'chest_and_paired_FK_nominal_camera'}
    def check(self):
        with self.lock:
            if self.fault:raise RuntimeError(self.fault)
            if self.baseline is None:raise RuntimeError('人工确认装夹基线尚未建立')
            try:return self.metrics(self.latest,self.baseline)
            except Exception as e:self.fault=str(e);raise
    def arm_baseline(self):
        with self.lock:self.baseline=None;self.fault=None;self.history.clear()
        end=time.monotonic()+5
        while time.monotonic()<end:
            with self.lock:
                records=list(self.history)[-5:]
                if len(records)==5:
                    self.fresh(records[-1])
                    if len({x['stamp'] for x in records})!=5 or records[-1]['stamp']-records[0]['stamp']>1:
                        raise RuntimeError('需要连续五张独立图像确认装夹')
                    first=records[0]
                    for x in records:
                        if x.get('error') or x['camera_signature']!=first['camera_signature']:
                            raise RuntimeError('确认装夹时识别不稳定')
                        A,B=first['T_ee_board_nominal'],x['T_ee_board_nominal']
                        if np.linalg.norm(A[:3,3]-B[:3,3])>.002 or rotation_angle_deg(A[:3,:3].T@B[:3,:3])>1:
                            raise RuntimeError('建立基线时标定板尚未停稳')
                    self.baseline=first
                    return {**self.check(),'T_ee_board_nominal':first['T_ee_board_nominal'].tolist(),
                            'camera_signature':first['camera_signature'],'distinct_frames':5}
            self.quit.wait(.025)
        raise RuntimeError('无法建立胸部装夹监测基线')
    def adopt_reference(self,saved):
        from .geometry import check_transform
        with self.lock:
            self.fresh(self.latest)
            if saved.get('monitor_type')!='chest_and_paired_FK_nominal_camera':
                raise ValueError('恢复的装夹监测类型不一致')
            if saved.get('camera_signature')!=self.latest['camera_signature']:
                raise ValueError('恢复的相机参数不同')
            self.baseline={**self.latest,'T_ee_board_nominal':check_transform(saved['T_ee_board_nominal'])}
            return {**self.check(),'T_ee_board_nominal':self.baseline['T_ee_board_nominal'].tolist(),
                    'camera_signature':saved['camera_signature'],'restored_original_baseline':True}
    def observation(self,after_stamp=None):
        with self.lock:
            self.fresh(self.latest)
            if after_stamp is not None and self.latest['stamp']<=after_stamp:
                raise RuntimeError('等待动作结束后的新图像')
            return dict(self.latest)
    def run(self):
        previous=None
        while not self.quit.is_set():
            started=time.monotonic()
            try:
                image,camera,stamp=self.robot.frame()
                if stamp==previous:self.quit.wait(.01);continue
                previous=stamp
                record={'stamp':stamp,'received':time.monotonic()}
                x0,y0=np.maximum(0,self.points.min(axis=0).astype(int)-65)
                x1,y1=np.minimum([camera['width'],camera['height']],self.points.max(axis=0).astype(int)+65)
                crop=dict(camera);crop['k']=list(camera['k']);crop['k'][2]-=int(x0);crop['k'][5]-=int(y0)
                crop.update(width=int(x1-x0),height=int(y1-y0))
                self.detector._last_points=self.points-[int(x0),int(y0)]
                obs=self.detector.estimate_tracking(image[y0:y1,x0:x1],crop)
                obs['points_px']=(np.asarray(obs['points_px'])+[int(x0),int(y0)]).tolist()
                paired=self.robot.paired_state(stamp)
                ref=self.config['robot']['reference']
                A=self.robot.model.pose(paired['positions'],'left_arm_ee',ref)
                X=self.robot.model.pose(paired['positions'],self.camera_frame,ref)
                record.update(observation=obs,image=image,camera=camera,paired=paired,
                    T_ee_board_nominal=invert(A)@X@np.asarray(obs['T_camera_board']),
                    camera_signature=hashlib.sha256(json.dumps(camera,sort_keys=True).encode()).hexdigest())
                self.fresh(record);self.points=np.asarray(obs['points_px'])
            except Exception as e:
                record={'stamp':previous or 0,'received':time.monotonic(),'error':str(e)}
            with self.lock:
                self.latest=record;self.history.append(record)
                if self.baseline is not None and self.fault is None:
                    try:self.metrics(record,self.baseline)
                    except Exception as e:self.fault=str(e)
            self.quit.wait(max(.001,.1-(time.monotonic()-started)))
    def close(self):
        self.quit.set();self.thread.join(timeout=2)
