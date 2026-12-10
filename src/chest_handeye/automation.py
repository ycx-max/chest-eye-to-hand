"""Execute only a freshly checked plan; never open the gripper or home the arm."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import numpy as np
from .chest_mount import ChestMountMonitor
from .config import LEFT_NAMES,collision_asset_stamps
from .geometry import invert
from .planning import check_current, emit
from .recipe import project, BOARD_CENTER
from .results import freeze, evaluate_samples, export_yaml
from .workflow import Workflow, hash_data, write_json

def control_paths(source):
    identity=hashlib.sha256((source['robot']['hostname']+':'+str(source['robot']['domain'])).encode()).hexdigest()[:20]
    stem=Path(tempfile.gettempdir())/('chest-handeye-'+str(os.getuid())+'-'+identity)
    return Path(str(stem)+'.lock'),Path(str(stem)+'.pending.json')

def ensure_not_latched(source):
    _,pending=control_paths(source)
    if pending.exists():
        record=json.loads(pending.read_text())
        raise RuntimeError('前次动作终态未核实，禁止自动重试。核对控制器回执后处理：'+str(pending)+'; '+str(record.get('session')))

class AutoFlow(Workflow):
    def __init__(self,robot,config,root):
        super().__init__(robot,config,root,'left',allow_motion=True)
    def submit(self,*args,**kwargs):
        raise ValueError('自动流程只接受已检查计划，不接受网页命令')
    def solve(self):
        self.require_valid_mount()
        if self.result is not None:
            raise ValueError('训练已经冻结')
        self.result=freeze(self.samples['train'],{
            'reference':self.reference,'ee':self.tip,'camera':self.config['robot']['camera_frame']})
        write_json(self.session/'frozen_training.json',self.result)
        self.validate()
    def validate(self):
        if self.result['training_sha256']!=hash_data(self.samples['train']):
            raise ValueError('冻结训练数据发生变化')
        camera=json.loads((self.session/'session.json').read_text())['camera']
        self.result['validation']=evaluate_samples(self.samples['validation'],self.result,camera,self.config['quality'])
        write_json(self.session/'validation.json',self.result['validation'])
        write_json(self.session/'result.json',self.result)

def observation_agreement(predicted,observed,camera):
    if observed.get('corner_ids') != list(range(88)):
        raise RuntimeError('到位观测缺少完整有序88角点')
    points=np.asarray(observed['points_px'])
    if points.shape!=(88,2) or not np.isfinite(points).all():
        raise RuntimeError('到位角点无效')
    error=np.linalg.norm(project(predicted,camera)-points,axis=1)
    center=float(np.linalg.norm(project(predicted,camera,BOARD_CENTER.reshape(1,3))[0]-
                                project(observed['T_camera_board'],camera,BOARD_CENTER.reshape(1,3))[0]))
    report={'center_error_px':center,'corner_rms_px':float(np.sqrt(np.mean(error**2))),
            'maximum_ordered_corner_error_px':float(error.max())}
    if center>15 or error.max()>25:
        raise RuntimeError('完整角点与规划位姿不符，停止后续动作')
    return report

def belongs_to_request(actual,goal,submitted_at,seen_goal_ids):
    if not actual or actual.get('arm')!='left' or not actual.get('goal_uuid') or actual['goal_uuid'] in seen_goal_ids:
        return False
    if actual.get('requested_at',float('-inf'))<submitted_at:
        return False
    try:
        q=np.asarray(actual.get('goal'),float)
        return q.shape==(7,) and bool(np.isfinite(q).all()) and bool(np.allclose(q,goal,rtol=0,atol=1e-9))
    except (ValueError,TypeError):
        return False

def execute_targets(flow,plan,status,pending_path):
    """A small testable transaction loop. One successful receipt precedes each capture."""
    receipts=[]
    seen_goal_ids=set()
    camera=plan['camera']
    for target in plan['targets']:
        flow.guard()
        if target['split']=='validation' and flow.result is None:
            flow.solve();status('training_frozen')
        for index,goal in enumerate(target['waypoints']):
            flow.guard()
            status('moving',target=target['id'],substep=index+1,substeps=len(target['waypoints']))
            receipt={'target':target['id'],'substep':index+1,'requested_goal':goal,
                     'submitted_at':time.time(),'terminal_known':False}
            receipts.append(receipt)
            write_json(flow.session/'motion_receipts.json',receipts)
            write_json(pending_path,{'session':str(flow.session),'receipt':receipt})
            flow.robot.last_motion_receipt=None
            identity_verified=False
            try:
                flow.move(np.asarray(goal),settle_seconds=.2)
                actual=getattr(flow.robot,'last_motion_receipt',None)
                if not actual or not (actual.get('terminal_known') and actual.get('accepted')
                                      and actual.get('goal_uuid') and actual.get('status')==4 and actual.get('error_code')==0):
                    raise RuntimeError('没有收到已成功完成的控制器回执')
                if not belongs_to_request(actual,goal,receipt['submitted_at'],seen_goal_ids):
                    raise RuntimeError('动作回执不属于本次左臂目标')
                identity_verified=True
                seen_goal_ids.add(actual['goal_uuid'])
                reached=flow.robot.snapshot()
                if max(abs(reached['positions'][n]-v) for n,v in zip(LEFT_NAMES,goal))>.003 or max(abs(reached['velocities'][n]) for n in LEFT_NAMES)>=.003:
                    raise RuntimeError('控制器已返回，但实际关节未到位或未停稳')
                flow.guard()
                receipt.update(finished_at=time.time(),terminal_known=True,succeeded=True,controller_receipt=actual)
                write_json(flow.session/'motion_receipts.json',receipts)
                pending_path.unlink(missing_ok=True)
            except BaseException as error:
                actual=getattr(flow.robot,'last_motion_receipt',None)
                identity_verified=identity_verified or belongs_to_request(actual,goal,receipt['submitted_at'],seen_goal_ids)
                receipt.update(error=str(error),controller_receipt=actual,
                               terminal_known=bool(identity_verified and actual.get('terminal_known')))
                write_json(flow.session/'motion_receipts.json',receipts)
                # Only a terminal success/rejection/cancel/abort can remove the sticky latch.
                if identity_verified and actual.get('terminal_known') and (actual.get('rejected') or actual.get('status') in (4,5,6)):
                    pending_path.unlink(missing_ok=True)
                else:
                    write_json(pending_path,{'session':str(flow.session),'receipt':receipt,'requires_terminal_audit':True})
                raise
            current=flow.robot.snapshot()
            A=flow.robot.model.pose(current['positions'],flow.tip,flow.reference)
            predicted=invert(plan['T_reference_camera_planning'])@A@np.asarray(plan['T_ee_board_planning'])
            observed=flow.mount_monitor.observation()['observation']
            receipt['observation_agreement']=observation_agreement(predicted,observed,camera)
            write_json(flow.session/'motion_receipts.json',receipts)
        flow.capture(target['split'])
        record=flow.samples[target['split']][-1]
        record.update(recipe_target_id=target['id'],recipe_rotation_vector_deg=target['rotation_vector_deg'],
                      recipe_center_offset_camera_m=target['center_offset_camera_m'])
        write_json(flow.session/'samples'/target['split']/('%03d.json'%record['index']),record)
        status('sample_saved',target=target['id'],split=target['split'])
    if flow.result is None:
        flow.solve()
    flow.validate()
    write_json(flow.session/'recorded_poses.json',[
        {'target_id':s['recipe_target_id'],'split':split,'representative_joints':s['joints'],
         'effective_T_reference_ee':s['T_reference_ee'],'image':s['image']}
        for split in ('train','validation') for s in flow.samples[split]])
    return receipts

def execute(robot,source,plan,root,confirmed=False):
    if not confirmed:
        raise ValueError('实际运动需要明确传入 --execute，确认当前装夹/工位与现场监督')
    plan=copy.deepcopy(plan)
    source=copy.deepcopy(source)
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    lock,pending=control_paths(source)
    descriptor=os.open(lock,os.O_RDWR|os.O_CREAT|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'a+') as lease:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('此机器人已有自动任务持有控制锁')
        ensure_not_latched(source)
        stop=root/'stop.request'
        if stop.exists():
            raise ValueError('存在停止请求；确认上一任务结束后使用 clear-stop，再重新规划')
        state,camera,obs=check_current(robot,source,plan)
        flow=AutoFlow(robot,plan['config'],root)
        flow.mount_monitor=ChestMountMonitor(robot,plan['config'],obs)
        flow.board._last_points=np.array(obs['points_px'])
        old_handlers={}
        original_guard=flow.guard
        description_baseline=robot.description
        static_baseline=robot.last_static_changed
        assets_baseline=collision_asset_stamps(robot.model)
        last_geometry_check=0.
        def guard():
            nonlocal last_geometry_check
            if time.monotonic()-last_geometry_check>.5:
                last_geometry_check=time.monotonic()
                if collision_asset_stamps(robot.model)!=assets_baseline:
                    raise RuntimeError("运行中碰撞网格文件变化")
            if stop.exists():flow.stop_event.set()
            if robot.description!=description_baseline or robot.last_static_changed!=static_baseline:
                raise RuntimeError('运行中机器人描述或静态TF发生变化')
            original_guard()
        flow.guard=guard
        def status(phase,**extra):
            value={'phase':phase,'arm':'left','session':str(flow.session) if flow.session else None,
                   'counts':{k:len(v) for k,v in flow.samples.items()},'updated':time.time(),**extra}
            write_json(root/'state.json',value);emit(phase,**value)
        def interrupted(signum,frame):
            flow.stop_event.set();robot.stop()
        try:
            for sig in (signal.SIGINT,signal.SIGTERM):
                old_handlers[sig]=signal.signal(sig,interrupted)
            # Preflight may take time: recheck current observation after full path checks.
            check_current(robot,source,plan,recheck_paths=False)
            flow.enable_motion(confirmed=True)
            flow.new_session()
            manifest=json.loads((flow.session/'session.json').read_text())
            manifest.update(profile=plan['profile'],plan_sha256=plan['plan_sha256'],
                            partition_frozen_before_capture=True,prior_measurements_reused=False,
                            sampling_policy=plan['config']['capture']['stable_burst'])
            write_json(flow.session/'session.json',manifest)
            write_json(flow.session/'executed_plan.json',plan)
            status('running')
            execute_targets(flow,plan,status,pending)
            export_yaml(flow.session,flow.session/'calibration.yaml')
            status('completed',validation=flow.result['validation'],result=str(flow.session/'calibration.yaml'))
            return flow.session
        except BaseException as error:
            status('stopped',error=str(error),automatic_resume_allowed=False)
            raise
        finally:
            try:flow.close()
            finally:
                for sig,handler in old_handlers.items():signal.signal(sig,handler)
