"""An entire fresh plan on an analytic fake plant; no ROS or vendor geometry."""
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation
from chest_handeye.model import Model
from chest_handeye.config import LEFT_NAMES,geometry_preflight
from chest_handeye.geometry import make_transform
from chest_handeye.recipe import project,plan_path,box_corners
from chest_handeye import planning

def synthetic_xml(placeholder=False):
    links=['waist_yaw_link','chest_camera_color_optical_frame','right_arm_wrist_yaw_link',
           'left_gripper_base_link','right_gripper_base_link','left_arm_ee']
    joints=['<joint name="camera" type="fixed"><parent link="waist_yaw_link"/><child link="chest_camera_color_optical_frame"/></joint>',
            '<joint name="other_arm" type="fixed"><parent link="waist_yaw_link"/><child link="right_arm_wrist_yaw_link"/></joint>']
    parent='waist_yaw_link'
    for i,name in enumerate(LEFT_NAMES):
        child=name+'_link'
        links.append(child)
        joints.append(f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/><axis xyz="0 0 1"/><limit lower="-2" upper="2" velocity="1"/></joint>')
        parent=child
    joints.append(f'<joint name="tip" type="fixed"><parent link="{parent}"/><child link="left_arm_ee"/></joint>')
    for side in ('left','right'):
        parent='waist_yaw_link' if placeholder and side=='right' else side+'_arm_wrist_yaw_link'
        offset='3.3 0 .1' if placeholder and side=='right' else '0 0 .02'
        joints.append(f'<joint name="{side}_mount" type="fixed"><parent link="{parent}"/><child link="{side}_gripper_base_link"/><origin xyz="{offset}"/></joint>')
    return '<robot>'+''.join(f'<link name="{n}"/>' for n in links)+''.join(joints)+'</robot>'

def test_wrong_or_placeholder_gripper_installation_rejected():
    geometry_preflight(Model(synthetic_xml()),LEFT_NAMES)
    with pytest.raises(ValueError,match='right'):
        geometry_preflight(Model(synthetic_xml(True)),LEFT_NAMES)

class Plant:
    def __init__(self):
        self.q=np.array([0.,0.,0.,.12,.25,0.,0.])
        self.model=Model(synthetic_xml())
        self.model.pose=self.pose
        self.camera={'frame':'chest_camera_color_optical_frame','width':848,'height':480,
                     'k':[600.,0.,424.,0.,600.,240.,0.,0.,1.],'d':[0.]*5}
        self.Y=make_transform(np.eye(3),[0,0,.06])
        self.motion_calls=0
    def names(self,arm):
        assert arm=='left'
        return LEFT_NAMES
    def pose(self,positions,tip,reference):
        if tip=='chest_camera_color_optical_frame':return np.eye(4)
        q=np.array([positions[n] for n in LEFT_NAMES])
        return make_transform(Rotation.from_euler('xyz',q[3:6]).as_matrix(),q[:3]*.1+[0,0,.50])
    def snapshot(self):
        return {'positions':dict(zip(LEFT_NAMES,self.q)),'velocities':{n:0. for n in LEFT_NAMES},'stamp':time.time()}
    def ready(self,side):return self.snapshot()
    def controller_parameters(self,side):return None
    def gripper(self,side):return {'moving':False,'grasped':side=='left','width':.025 if side=='left' else .08}
    def frame(self):return np.zeros((480,848,3),np.uint8),self.camera,time.time()
    def frame_age(self,stamp):return time.time()-stamp
    def paired_state(self,stamp):return self.snapshot()
    def execute(self,*_args):self.motion_calls+=1;pytest.fail('Planner sent motion')
    def observation(self):
        C=self.pose(self.snapshot()['positions'],'left_arm_ee','waist_yaw_link')@self.Y
        return {'T_camera_board':C.tolist(),'points_px':project(C,self.camera).tolist(),'corner_ids':list(range(88))}

class ClearScene:
    def __init__(self,model,config,arm,reference):
        self.model=model;self.assembly_config=config;self.tip=arm+'_arm_ee';self.checks=0
    def check(self,positions):self.checks+=1

def cfg():
    c=yaml.safe_load((Path(__file__).parents[1]/'examples/k15_left_q12.yaml').read_text())
    c['robot'].update(hostname='analytic-synthetic-plant',geometry_verified=True)
    c['fixture']['verified']=True
    c['environment'].update(confirmed_clear=True,other_gripper_empty_confirmed=True)
    return c

def test_new_machine_needs_no_previous_session_for_complete_40_plan(tmp_path,monkeypatch):
    robot=Plant();c=cfg()
    class Detector:
        def __init__(self,*args):pass
        def estimate(self,*args):return robot.observation()
    monkeypatch.setattr(planning,'Board',Detector)
    monkeypatch.setattr(planning,'Scene',ClearScene)
    path,plan=planning.prepare(robot,c,tmp_path)
    assert path.exists() and len(plan['targets'])==40
    assert [x['split'] for x in plan['targets']]==['train']*30+['validation']*10
    assert plan['prior_measurements_reused'] is False
    assert not (tmp_path/'sessions').exists()
    assert robot.motion_calls==0
    planning.check_current(robot,c,plan)
    # Fresh camera/robot checks reject a moved anchor.
    robot.q[0]+=.01
    with pytest.raises(ValueError,match='起点'):
        planning.check_current(robot,c,plan,recheck_paths=False)

def test_path_checks_intermediate_positions(tmp_path):
    robot=Plant();c=cfg()
    from chest_handeye.config import effective_config
    effective=effective_config(c,robot.Y)
    scene=ClearScene(robot.model,effective,'left','waist_yaw_link')
    def collision(positions):
        if .045<positions[LEFT_NAMES[0]]<.055:
            raise ValueError('synthetic intermediate collision')
    scene.check=collision
    state=robot.snapshot();start=robot.q.copy();goal=start.copy();goal[0]=.1
    anchor=robot.pose(state['positions'],'left_arm_ee','waist_yaw_link')
    tool=(anchor@box_corners(effective['tool']['boxes_ee']))[:3].T
    with pytest.raises(ValueError,match='intermediate'):
        plan_path(robot.model,scene,state['positions'],LEFT_NAMES,'waist_yaw_link',start,goal,
                  np.eye(4),robot.Y,robot.camera,tool,max_envelope=.1)
