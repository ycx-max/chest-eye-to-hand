"""Plan a fresh 30+10 experiment from the current mounting."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import secrets
import time
import cv2
import numpy as np
from . import __version__
from .config import require_setup, effective_config, geometry_preflight, model_fingerprint, LEFT_NAMES
from .geometry import invert, excitation, check_transform
from .model import Scene
from .planner import moderate_anchor, candidates, select_balanced
from .recipe import BOARD_CENTER, board_target, box_corners, project, check_visibility, solve_ik, plan_path
from .stable_capture import image_geometry
from .vision import Board
from .workflow import hash_data, write_json

PROFILE = 'fresh_left_stable40_v1'

def emit(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=False), flush=True)

def seal(plan):
    plan['plan_sha256'] = hash_data({k:v for k,v in plan.items() if k != 'plan_sha256'})
    return plan

def verify_plan(plan, source, now=None):
    require_setup(source)
    if plan.get('profile') != PROFILE or plan.get('arm') != 'left' or plan.get('count') != 40:
        raise ValueError('不是受支持的左臂40点计划')
    if plan.get('offline_validation_only') or plan.get('blind_joint_replay_allowed') is not False:
        raise ValueError('离线示例/未经验证的回放不能执行')
    if plan.get('software_version') != __version__:
        raise ValueError('程序版本变化，请重新规划')
    if plan.get('plan_sha256') != hash_data({k:v for k,v in plan.items() if k != 'plan_sha256'}):
        raise ValueError('计划校验失败')
    if plan.get('source_config_sha256') != hash_data(source):
        raise ValueError('配置变化，请重新规划')
    age = (time.time() if now is None else now) - plan['created']
    if not 0 <= age <= source['planning']['plan_max_age_seconds']:
        raise ValueError('计划过期或时间回退，请重新规划')
    if plan['joint_names'] != LEFT_NAMES:
        raise ValueError('计划的左臂关节顺序不一致')
    effective = effective_config(source, plan['T_ee_board_planning'])
    if hash_data(effective) != hash_data(plan['config']):
        raise ValueError('计划中的有效配置与来源不一致')
    targets = plan['targets']
    if len(targets) != 40 or [x['id'] for x in targets] != list(range(1,41)):
        raise ValueError('计划节点缺失或重复')
    if [x['split'] for x in targets] != ['train']*30 + ['validation']*10:
        raise ValueError('必须先30个训练点，再10个独立验证点')
    for target in targets:
        goal = np.asarray(target['goal_joints'], float)
        if goal.shape != (7,) or not np.isfinite(goal).all():
            raise ValueError('目标关节向量无效')
        if not target['waypoints']:
            raise ValueError('目标缺少已检查路径')
        for waypoint in target['waypoints']:
            q = np.asarray(waypoint,float)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError('路径关节向量无效')
        if not np.allclose(target['waypoints'][-1], goal, atol=1e-9, rtol=0):
            raise ValueError('路径终点与目标不一致')
    return effective

def initial_state(robot, source):
    require_setup(source)
    names = robot.names('left')
    geometry_preflight(robot.model, names)
    state = robot.ready('left')
    robot.controller_parameters('left')
    if any(abs(state['velocities'][n]) >= .003 for n in names):
        raise ValueError('规划前请让左臂停稳')
    other = robot.gripper('right')
    if other['moving'] or other['grasped']:
        raise ValueError('非标定侧夹爪必须停稳且空载')
    grip = robot.gripper('left')
    if grip['moving']:
        raise ValueError('规划前请固定夹爪')
    image, camera, stamp = robot.frame()
    if not -.05 <= robot.frame_age(stamp) <= .4:
        raise ValueError('相机图像过期')
    paired = robot.paired_state(stamp)
    if max(abs(paired['positions'][n]-state['positions'][n]) for n in names) > .0005:
        raise ValueError('当前关节与图像配对反馈不一致')
    observation = Board(source['board']).estimate(image,camera)
    check_visibility(observation['T_camera_board'],camera)
    return state, grip, image, camera, observation

def prepare(robot, source, root):
    root = Path(root).resolve()
    state, grip, image, camera, obs = initial_state(robot,source)
    model, names, reference = robot.model, LEFT_NAMES, source['robot']['reference']
    fingerprint = model_fingerprint(model)
    q = np.array([state['positions'][n] for n in names])
    A = model.pose(state['positions'],'left_arm_ee',reference)
    C = check_transform(obs['T_camera_board'])
    X = (model.pose(state['positions'],source['robot']['camera_frame'],reference)
         if source['planning']['camera_prior']=='urdf'
         else check_transform(source['planning']['T_reference_camera']))
    # Planning estimate only; the calibration will solve X and Y from NEW data.
    Y = invert(A) @ X @ C
    effective = effective_config(source,Y)
    scene = Scene(model,effective,'left',reference)
    scene.check(state['positions'])
    corners = box_corners(effective['tool']['boxes_ee'])
    anchor_tool = (A @ corners)[:3].T
    base = moderate_anchor(C)
    feasible, rejected = [], []
    for entry in candidates():
        target_board = board_target(base,entry)
        target_ee = X @ target_board @ invert(Y)
        try:
            check_visibility(target_board,camera)
            metrics = image_geometry({'T_camera_board':target_board,'points_px':project(target_board,camera)})
            if metrics['minimum_square_px']<9.2 or metrics['minimum_cell_altitude_px']<8.8 or metrics['tilt_to_center_view_deg']>38:
                raise ValueError('成像尺度或倾角不足')
            def check_candidate(candidate):
                if max(abs(candidate-q))>np.deg2rad(38):
                    raise ValueError('超出当前关节邻域')
                p=dict(state['positions']);p.update(zip(names,candidate))
                scene.check(p)
                achieved=model.pose(p,'left_arm_ee',reference)
                if np.max(np.linalg.norm((achieved@corners)[:3].T-anchor_tool,axis=1))>source['planning']['max_envelope_m']:
                    raise ValueError('超出当前工具活动包络')
                check_visibility(invert(X)@achieved@Y,camera)
            goal, ik = solve_ik(model,state['positions'],names,reference,target_ee,q,validator=check_candidate)
            p=dict(state['positions']);p.update(zip(names,goal))
            achieved=model.pose(p,'left_arm_ee',reference)
            feasible.append({**entry,'T_camera_board_target':target_board.tolist(),
                             'T_reference_ee_target':target_ee.tolist(),
                             'T_reference_ee_achieved':achieved.tolist(),
                             'goal_joints':goal.tolist(),'ik':ik,'image_geometry':metrics})
        except ValueError as error:
            rejected.append({'candidate_id':entry['candidate_id'],'reason':str(error)})
        if entry['candidate_id']%12==0:
            emit('candidate_progress',checked=entry['candidate_id'],feasible=len(feasible))
    selected=select_balanced(feasible)
    ordered=[]; previous=q.copy()
    common=(model,scene,state['positions'],names,reference)
    for split in ('train','validation'):
        pool=[c for c in selected if c['split']==split]
        while pool:
            entry=min(pool,key=lambda c:np.linalg.norm(np.array(c['goal_joints'])-previous))
            goal=np.array(entry['goal_joints'])
            kwargs={'max_envelope':source['planning']['max_envelope_m']}
            try:
                waypoints,checks=plan_path(*common,previous,goal,X,Y,camera,anchor_tool,**kwargs)
            except ValueError:
                w1,c1=plan_path(*common,previous,q,X,Y,camera,anchor_tool,**kwargs)
                w2,c2=plan_path(*common,q,goal,X,Y,camera,anchor_tool,**kwargs)
                waypoints=w1+w2; checks={'via_current_anchor':True,'legs':[c1,c2]}
            ordered.append({**entry,'id':len(ordered)+1,'waypoints':waypoints,'path_check':checks})
            pool.remove(entry);previous=goal
    coverage=excitation([np.array(t['T_reference_ee_achieved']) for t in ordered if t['split']=='train'])
    current=robot.ready('left')
    for n,v in state['positions'].items():
        if n in model.joints and model.joints[n]['type']!='fixed' and abs(current['positions'][n]-v)>.003:
            raise ValueError('规划期间机器人姿态变化，请重新规划')
    identifier=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+secrets.token_hex(3)
    dest=root/'plans'/identifier;dest.mkdir(parents=True)
    plan=seal({'schema':1,'profile':PROFILE,'software_version':__version__,'arm':'left','count':40,
        'created':time.time(),'source_config_sha256':hash_data(source),
        'model_fingerprint':fingerprint,'config':effective,'camera':camera,
        'joint_names':names,'anchor_joints':q.tolist(),'all_anchor_positions':state['positions'],
        'anchor_observation':obs,'gripper_anchor':grip,
        'T_reference_camera_planning':X.tolist(),'T_ee_board_planning':Y.tolist(),
        'anchor_tool_corners_reference':anchor_tool.tolist(),'targets':ordered,
        'predicted_training_excitation':coverage,'blind_joint_replay_allowed':False,
        'prior_measurements_reused':False,'partition_frozen_before_execution':True,
        'planning_transform_source':source['planning']['camera_prior'],
        'selection':{'feasible':len(feasible),'rejected':rejected,'residuals_used_for_selection':False}})
    cv2.imwrite(str(dest/'anchor.png'),image)
    write_json(dest/'plan.json',plan)
    write_json(dest/'candidate_audit.json',{'feasible':feasible,'rejected':rejected})
    emit('plan_complete',plan=str(dest/'plan.json'),count=40,
         substeps=sum(len(t['waypoints']) for t in ordered),excitation=coverage)
    return dest/'plan.json',plan

def check_current(robot, source, plan, recheck_paths=True):
    effective=verify_plan(plan,source)
    geometry_preflight(robot.model,robot.names('left'))
    if model_fingerprint(robot.model)!=plan['model_fingerprint']:
        raise ValueError('URDF或碰撞网格发生变化')
    state=robot.ready('left')
    robot.controller_parameters('left')
    for name,old in plan['all_anchor_positions'].items():
        if name in robot.model.joints and robot.model.joints[name]['type']!='fixed':
            if name not in state['positions'] or abs(state['positions'][name]-old)>.003:
                raise ValueError('机器人起点或固定身体关节变化：'+name)
    other=robot.gripper('right')
    if other['moving'] or other['grasped']:
        raise ValueError('非标定侧夹爪必须停稳且空载')
    grip=robot.gripper('left')
    if grip['moving'] or abs(grip['width']-plan['gripper_anchor']['width'])>.0005:
        raise ValueError('规划后夹爪开度变化')
    image,camera,stamp=robot.frame()
    if not -.05 <= robot.frame_age(stamp) <= .4:
        raise ValueError('相机图像过期')
    paired=robot.paired_state(stamp)
    for n,v in state['positions'].items():
        if n in robot.model.joints and robot.model.joints[n]['type']!='fixed':
            if n not in paired['positions'] or abs(paired['positions'][n]-v)>.0005:
                raise ValueError('启动图像与实际关节不一致')
    if any(abs(state['velocities'][n])>=.003 for n in LEFT_NAMES):
        raise ValueError('启动前左臂未停稳')
    if hash_data(camera)!=hash_data(plan['camera']):
        raise ValueError('相机内参变化')
    board=Board(source['board']);board._last_points=np.asarray(plan['anchor_observation']['points_px'])
    obs=board.estimate(image,camera)
    if np.max(np.linalg.norm(np.asarray(obs['points_px'])-np.asarray(plan['anchor_observation']['points_px']),axis=1))>5:
        raise ValueError('规划后标定板位置或装夹变化')
    reference=source['robot']['reference']
    anchor_positions=plan['all_anchor_positions']
    if not np.allclose(plan['anchor_joints'],[anchor_positions[n] for n in LEFT_NAMES],atol=1e-12,rtol=0):
        raise ValueError('计划起点关节记录不一致')
    A0=robot.model.pose(anchor_positions,'left_arm_ee',reference)
    X0=(robot.model.pose(anchor_positions,source['robot']['camera_frame'],reference)
        if source['planning']['camera_prior']=='urdf' else check_transform(source['planning']['T_reference_camera']))
    Y0=invert(A0)@X0@check_transform(plan['anchor_observation']['T_camera_board'])
    if not np.allclose(X0,plan['T_reference_camera_planning'],atol=1e-10,rtol=0) or not np.allclose(Y0,plan['T_ee_board_planning'],atol=1e-10,rtol=0):
        raise ValueError('规划初值与当前配置/起点观测不一致')
    anchor_corners=(A0@box_corners(effective['tool']['boxes_ee']))[:3].T
    if not np.allclose(anchor_corners,plan['anchor_tool_corners_reference'],atol=1e-10,rtol=0):
        raise ValueError('持板包络锚点不一致')
    scene=Scene(robot.model,effective,'left',reference)
    scene.check(state['positions'])
    if recheck_paths:
        previous=np.asarray(plan['anchor_joints'])
        for target in plan['targets']:
            for goal in target['waypoints']:
                plan_path(robot.model,scene,state['positions'],LEFT_NAMES,source['robot']['reference'],
                    previous,np.asarray(goal),np.array(plan['T_reference_camera_planning']),
                    np.array(plan['T_ee_board_planning']),camera,np.array(plan['anchor_tool_corners_reference']),
                    max_envelope=source['planning']['max_envelope_m'])
                previous=np.asarray(goal)
    if recheck_paths:
        achieved=[]
        for target in plan['targets']:
            p=dict(state['positions']);p.update(zip(LEFT_NAMES,target['goal_joints']))
            actual=robot.model.pose(p,'left_arm_ee',source['robot']['reference'])
            requested=check_transform(target['T_reference_ee_target'])
            from .geometry import rotation_angle_deg
            if np.linalg.norm(actual[:3,3]-requested[:3,3])>.0004 or rotation_angle_deg(actual[:3,:3].T@requested[:3,:3])>.15:
                raise ValueError('目标位姿与实际关节FK不一致')
            if any(np.linalg.norm(actual[:3,3]-old[:3,3])<.004 and rotation_angle_deg(actual[:3,:3].T@old[:3,:3])<2.5 for old in achieved):
                raise ValueError('计划中存在重复姿态')
            achieved.append(actual)
        excitation(achieved[:30])
    return state,camera,obs
