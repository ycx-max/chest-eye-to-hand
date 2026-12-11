import json,threading,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from autocalib.cli import load_config
from autocalib.workflow import Workflow
from autocalib.contracts import Snapshot
from autocalib.planning.trajectory import parameterize,parameterize_scaled,at
from autocalib.planning.sampler import goals
from autocalib.calibration.modes import EyeInHand
from autocalib.storage import Session,read_samples
from autocalib.resume import restore_training,verified_training,canonical_model,mechanical_model
from test_modes import eih_dataset

def test_transit_checks_predicted_board_visibility(monkeypatch):
    f=Workflow.__new__(Workflow);f.names=("j",);f.lower=np.array([-2.]);f.upper=np.array([2.])
    f.anchor_q=np.array([0.]);f.session=None;f.guard=lambda:None
    f.cfg={"motion":{"exploration_joint_radius_rad":.1,"collision_joint_step_rad":.01,
        "planning_timeout_s":.1,"velocity_rad_s":.06,"acceleration_rad_s2":.12,"jerk_rad_s3":.5,"speed_scale":1.5}}
    executed=[];seen=[]
    f.hw=SimpleNamespace(model=SimpleNamespace(velocity_limits=lambda names:np.array([1.])),
        motion=SimpleNamespace(ready=lambda:Snapshot({"j":0},0,0,{"j":0}),execute=lambda traj,guard:executed.append(traj)))
    f.check_q=lambda q,snapshot,vision=True:seen.append(vision)
    monkeypatch.setattr("autocalib.control.manual.settle",lambda *a:None)
    f.move(np.array([1.]))
    assert len(executed)==1 and np.allclose(executed[0].positions[-1],[1.])
    assert seen and all(seen)
    def collision(q,snapshot,vision=True):
        if .45<q[0]<.55:raise ValueError("模型碰撞")
    f.check_q=collision;executed.clear()
    with pytest.raises(ValueError):f.move(np.array([1.]))
    assert not executed
    with pytest.raises(ValueError):f.move(np.array([2.1]))

@pytest.mark.parametrize("delta",[1e-6,.01,.2,1.])
def test_speed_increased_exactly_50_percent_when_not_hardware_limited(delta):
    names=("j",);path=np.array([[0.],[delta]])
    base=parameterize_scaled(names,path,{"velocity_rad_s":.06,"acceleration_rad_s2":.12,"jerk_rad_s3":.5,"speed_scale":1.5},[3.14])
    fast=parameterize_scaled(names,path,load_config("config/robots/example_wrist.yaml")["motion"],[3.14])
    assert np.allclose(fast.times,base.times/1.5)
    for fraction in np.linspace(0,1,11):
        assert np.allclose(at(fast,fast.times[-1]*fraction),at(base,base.times[-1]*fraction))

def test_hardware_velocity_is_never_exceeded():
    settings=load_config("config/robots/example_wrist.yaml")["motion"]
    t=parameterize_scaled(("j",),[[0],[1]],settings,[.04])
    assert 1.875/t.times[-1]<=.04+1e-12

def test_exhausted_candidates_refill_and_resume_with_new_seed():
    cfg=load_config("config/robots/example_wrist.yaml")
    f=Workflow.__new__(Workflow);f.cfg=cfg;f.cfg["calibration"]["max_candidates"]=2
    f.anchor_board=np.eye(4);f.anchor_board[2,3]=.7
    f.bootstrapped=True;f.candidate_batches={"train":0,"validation":0}
    f.candidate_iter=iter(());f.refills_remaining=1;f.session=None;f.training=[];f.validation=[]
    first=f.next_candidate("train",30)
    f.next_candidate("train",30)
    with pytest.raises(RuntimeError,match="点击继续"):f.next_candidate("train",30)
    f.refills_remaining=1
    second=f.next_candidate("train",30)
    assert f.candidate_batches["train"]==2 and not np.allclose(first,second)
    val=list(goals(f.anchor_board,cfg["board"],"validation",2,batch=2,wide=True))
    assert not any(np.allclose(second,v) for v in val)

def resume_fixture(tmp_path):
    cfg=load_config("config/robots/example_wrist.yaml","right")
    x,y,poses,boards=eih_dataset()
    xml='<robot name="test"><link name="base"/></robot>'
    s=Session(tmp_path/"original",cfg["id"],"right",cfg,mode="eye_in_hand")
    (s.path/"robot.urdf").write_text(xml)
    arm=cfg["arms"]["right"]
    frames={"reference":arm["reference_frame"],"ee":arm["end_effector_frame"],"camera":cfg["camera"]["frame"]}
    positions={n:0. for n in arm["joints"]+cfg["fixed_joints"]["right"]}
    camera={"frame":frames["camera"],"k":[1,0,0,0,1,0,0,0,1]}
    for i in range(22):
        s.save_sample("train",i+1,{"mode":"eye_in_hand","T_reference_ee":poses[i],
            "board":{"T_camera_board":boards[i]},"joints":positions,"frames":frames,"camera":camera},np.zeros((8,8,3),np.uint8))
    f=Workflow.__new__(Workflow);f.cfg=cfg;f.arm="right";f.names=tuple(arm["joints"])
    f.root=tmp_path/"resumed";f.reference=frames["reference"];f.tip=frames["ee"];f.mode=EyeInHand()
    f.bootstrapped=False;f.lock=threading.RLock();f.candidate_batches={"train":0,"validation":0}
    f.training=[];f.validation=[];f.session=None;f.sequence=0
    f.hw=SimpleNamespace(model=SimpleNamespace(xml=xml,fk=lambda *args:poses[21]),
        motion=SimpleNamespace(ready=lambda:Snapshot(positions,0,0,{})),
        camera=SimpleNamespace(frame=lambda:SimpleNamespace(image=None,intrinsics=camera)))
    f.check_gripper_for_mode=lambda:{"width":.09}
    f.initialize_mode=lambda record:f.mode.initialize(np.array(record["T_reference_ee"]),poses[0]@x,np.array(record["board"]["T_camera_board"]))
    f.detector=SimpleNamespace(estimate=lambda *args:{"T_camera_board":boards[21]})
    f.check_q=lambda *args,**kw:None
    return s,f

def test_training_fork_preserves_22_source_samples_and_pauses(tmp_path):
    s,f=resume_fixture(tmp_path)
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in s.path.rglob("*") if p.is_file()}
    restore_training(f,s.path)
    assert f.state=="PAUSED" and len(f.training)==22 and f.bootstrapped
    assert f.session.path!=s.path and f.candidate_batches["train"]==1
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    meta,samples=read_samples(f.session.path)
    assert len(samples)==22 and meta["config"]["resume_source"]==str(s.path.resolve())
    assert samples[-1]["source_index"]==22
    f.session.save_sample("train",23,samples[-1],np.zeros((8,8,3),np.uint8))
    assert len(read_samples(f.session.path)[1])==23

def test_training_fork_rejects_changed_fixed_board_before_copying(tmp_path):
    s,f=resume_fixture(tmp_path)
    f.detector=SimpleNamespace(estimate=lambda *a:{"T_camera_board":np.eye(4)})
    with pytest.raises(ValueError,match="板位姿不一致"):restore_training(f,s.path)
    assert not f.root.exists()

def test_training_fork_rejects_wrong_arm_or_model(tmp_path):
    s,f=resume_fixture(tmp_path)
    with pytest.raises(ValueError,match="侧别"):verified_training(s.path,f.cfg,"left",f.hw.model.xml)
    with pytest.raises(ValueError,match="模型"):verified_training(s.path,f.cfg,"right",'<robot name="other"/>')
    assert canonical_model('<robot><link name="b"/><link name="a"/></robot>')==canonical_model('<robot><link name="a"/><link name="b"/></robot>')


def test_nominal_camera_frames_do_not_change_mechanical_model():
    base='<robot name="r"><link name="base"/></robot>'
    extended='<robot name="r"><link name="base"/><link name="cam"/><joint name="autocalib_static_cam" type="fixed"><parent link="base"/><child link="cam"/><origin rpy="0 0 .01"/></joint></robot>'
    assert mechanical_model(base)==mechanical_model(extended)
    with pytest.raises(ValueError,match="运动或实体"):
        mechanical_model(extended.replace('type="fixed"','type="revolute"'))
    assert mechanical_model(base)!=mechanical_model(base.replace('name="base"','name="changed"'))
