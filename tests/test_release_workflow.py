import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation
from chest_handeye import __version__
from chest_handeye.config import validate,effective_config,model_fingerprint,LEFT_NAMES,geometry_preflight
from chest_handeye.geometry import make_transform,invert,solve_hand_eye,rotation_angle_deg
from chest_handeye.planning import seal,verify_plan,PROFILE
from chest_handeye.simulate import run_demo
from chest_handeye.results import load_session,export_yaml
from chest_handeye.workflow import hash_data,write_json
from chest_handeye.cli import main

ROOT=Path(__file__).parents[1]

@pytest.fixture
def config():
    c=yaml.safe_load((ROOT/'examples/k15_left_q12.yaml').read_text())
    c['robot'].update(hostname='synthetic-robot',geometry_verified=True)
    c['fixture']['verified']=True;c['environment']['confirmed_clear']=True;c['environment']['other_gripper_empty_confirmed']=True
    return c

def example_plan(c):
    Y=np.eye(4);Y[2,3]=.1
    return seal({'profile':PROFILE,'arm':'left','count':40,'created':100.,
        'software_version':__version__,'blind_joint_replay_allowed':False,
        'source_config_sha256':hash_data(c),'joint_names':LEFT_NAMES,
        'T_ee_board_planning':Y.tolist(),'config':effective_config(c,Y),
        'targets':[{'id':i+1,'split':'train' if i<30 else 'validation',
                    'goal_joints':[0.]*7,'waypoints':[[0.]*7]} for i in range(40)]})

def test_template_is_inert_until_machine_and_fixture_configured():
    c=yaml.safe_load((ROOT/'examples/k15_left_q12.yaml').read_text())
    assert not c['robot']['geometry_verified'] and not c['fixture']['verified']
    with pytest.raises(ValueError,match='hostname'):validate(c)

@pytest.mark.parametrize('change',[
    lambda c:c['tool'].update(arm='right'),
    lambda c:c['board'].update(square_m=.02),
    lambda c:c['motion'].update(velocity_rad_s=10),
    lambda c:c['tool'].update(touch_links=['left_arm_wrist_yaw_link']),
    lambda c:c['tool'].update(verified_fixed_pairs=[[0,'left_gripper_left_bar_link']]),
])
def test_unsupported_or_relaxed_configuration_rejected(config,change):
    change(config)
    with pytest.raises(ValueError):validate(config)

def test_plan_requires_frozen_partition_inputs_and_current_version(config):
    p=example_plan(config);verify_plan(p,config,now=101)
    for mutate in [
        lambda x:x.update(software_version='other'),
        lambda x:x.update(arm='right'),
        lambda x:x.update(offline_validation_only=True),
        lambda x:x['targets'][30].update(split='train'),
        lambda x:x['targets'][0].update(waypoints=[[.2]*7]),
        lambda x:x['config']['motion'].update(velocity_rad_s=1.),
    ]:
        bad=copy.deepcopy(p);mutate(bad);seal(bad)
        with pytest.raises(ValueError):verify_plan(bad,config,now=101)
    with pytest.raises(ValueError,match='过期'):verify_plan(p,config,now=2000)
    with pytest.raises(ValueError,match='过期'):verify_plan(p,config,now=99)
    bad=copy.deepcopy(p);bad['targets'][0]['goal_joints'][0]=.1
    with pytest.raises(ValueError,match='校验'):verify_plan(bad,config,now=101)
    changed=copy.deepcopy(config);changed['robot']['domain']=1
    with pytest.raises(ValueError,match='配置变化'):verify_plan(p,changed,now=101)

def test_mesh_changes_change_fingerprint_without_changing_urdf(tmp_path):
    mesh=tmp_path/'shape.stl';mesh.write_bytes(b'synthetic mesh one')
    xml='<robot><link name="base"><collision><geometry><mesh filename="package://mock/shape.stl"/></geometry></collision></link></robot>'
    model=SimpleNamespace(xml=xml)
    first=model_fingerprint(model,lambda _:mesh)
    mesh.write_bytes(b'synthetic mesh two')
    second=model_fingerprint(model,lambda _:mesh)
    assert first['urdf_sha256']==second['urdf_sha256']
    assert first['sha256']!=second['sha256']

def test_synthetic_30_10_export_and_frozen_validation(tmp_path):
    r=run_demo(tmp_path)
    assert r['translation_error_m']<1e-9 and r['rotation_error_deg']<1e-7
    folder=Path(r['session'])
    manifest,rows,frozen=load_session(folder)
    payload=yaml.safe_load((folder/'calibration.yaml').read_text())
    assert payload['quality']['training_pose_count']==30
    assert payload['quality']['validation_pose_count']==10
    assert payload['quality']['validation']['passed']
    assert payload['provenance']['synthetic'] is True
    assert payload['camera_to_reference']['target_frame']=='waist_yaw_link'
    X=np.array(payload['camera_to_reference']['matrix_4x4'])
    inverse=np.array(payload['reference_to_camera']['matrix_4x4'])
    np.testing.assert_allclose(inverse@X,np.eye(4),atol=1e-12)
    np.testing.assert_allclose(Rotation.from_quat(payload['camera_to_reference']['quaternion_xyzw']).as_matrix(),X[:3,:3],atol=1e-12)
    point=np.array([.15,-.06,.4,1.])
    np.testing.assert_allclose(inverse@(X@point),point,atol=1e-12)
    assert np.linalg.norm((X@point)-(inverse@point))>.05
    digest=hashlib.sha256((folder/'frozen_training.json').read_bytes()).hexdigest()
    # Change only the held-out observations. It must alter validation, never refit.
    path=folder/'samples/validation/001.json'
    s=json.loads(path.read_text());s['observation']['T_camera_board'][0][3]+=.1;write_json(path,s)
    out=export_yaml(folder,folder/'changed.yaml')
    assert not out['quality']['validation']['passed']
    assert out['camera_to_reference']['matrix_4x4']==payload['camera_to_reference']['matrix_4x4']
    assert hashlib.sha256((folder/'frozen_training.json').read_bytes()).hexdigest()==digest

@pytest.mark.parametrize('kind',['duplicate','translation','single_axis'])
def test_degenerate_motion_is_rejected(kind):
    poses=[]
    for i in range(30):
        R=Rotation.from_euler('z',i*2,degrees=True).as_matrix() if kind=='single_axis' else np.eye(3)
        t=[i*.001,0,.5] if kind=='translation' else [0,0,.5]
        poses.append(make_transform(R,t))
    with pytest.raises(ValueError):solve_hand_eye(poses,poses)

def test_offline_cli_never_creates_transport(tmp_path,monkeypatch):
    from chest_handeye import robot
    monkeypatch.setattr(robot,'Robot',lambda *_:pytest.fail('Offline command constructed ROS transport'))
    assert main(['init','--output',str(tmp_path/'robot.yaml')])==0
    assert main(['status','--workdir',str(tmp_path)])==0
    assert main(['demo','--workdir',str(tmp_path/'demo')])==0
    assert main(['export','--session',str(tmp_path/'demo/synthetic_session'),'--output',str(tmp_path/'result.yaml')])==0

def test_run_without_execute_never_creates_transport(tmp_path,config,monkeypatch):
    from chest_handeye import robot
    monkeypatch.setattr(robot,'Robot',lambda *_:pytest.fail('Missing execute constructed ROS transport'))
    path=tmp_path/'robot.yaml';path.write_text(yaml.safe_dump(config))
    assert main(['run','--config',str(path),'--plan','absent.json'])==2

def test_changed_training_or_image_fails_export(tmp_path):
    r=run_demo(tmp_path);folder=Path(r['session'])
    image=folder/'samples/train/001.png';image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='原图'):load_session(folder)
