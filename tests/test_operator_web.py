import json,threading
from types import SimpleNamespace as NS
import numpy as np
import pytest,yaml
from autocalib.storage import digest,atomic
from autocalib.web.results import ResultsCatalog
from autocalib.workflow import Workflow
from autocalib.calibration.modes import EyeToHand
from autocalib.adapters.kitt58 import Kitt58
from test_web import running,request,session

def catalog(tmp_path):
    cfg={"id":"test_robot","camera":{"frame":"head_camera"},"arms":{"right":{"reference_frame":"head","end_effector_frame":"ee"}},
         "calibration":{"training_samples":30,"validation_samples":10}}
    identity="20261211_123142_618613666"
    folder=tmp_path/"test_robot/eye_to_hand/right"/identity
    sha=digest(cfg)
    atomic(folder/"session.json",{"robot":"test_robot","arm":"right","calibration_mode":"eye_to_hand","config":cfg,"config_sha256":sha})
    train=[]
    for split,count in (("train",30),("validation",10)):
        for i in range(1,count+1):
            r={"index":i,"split":split,"config_sha256":sha}
            atomic(folder/f"samples/{split}/{i:03d}.json",r)
            if split=="train":train.append(r)
    result={"calibration_complete":True,"mode":"eye_to_hand","frames":{"reference":"head","ee":"ee","camera":"head_camera"},
            "training":{"count":30},"validation":{"count":10},"T_reference_camera":np.eye(4).tolist(),
            "T_ee_board":np.eye(4).tolist(),"method":"PARK","training_samples_sha256":digest(train)}
    atomic(folder/"results/frozen_training.json",result)
    atomic(folder/"results/handeye.json",result)
    (folder/"results/handeye.yaml").write_text(yaml.safe_dump(result))
    return ResultsCatalog(tmp_path,cfg,"right"),folder,identity,result

def test_download_auth_and_exact_completed_yaml(tmp_path):
    c,p,identity,r=catalog(tmp_path)
    with running() as server:
        server.results=c
        url=f"/api/results/{identity}/handeye.yaml"
        assert request(server,url)[0]==401
        h={"Authorization":"Bearer "+session(server)}
        assert request(server,"/api/results",headers=h)[1]["sessions"][0]["id"]==identity
        status,raw,headers=request(server,url,headers=h)
        assert status==200 and raw==(p/"results/handeye.yaml").read_bytes()
        assert "attachment" in headers["Content-Disposition"]
        assert headers["Cache-Control"]=="no-store"
        assert request(server,url,headers={**h,"Origin":"http://attacker.invalid"})[0]==401
        assert request(server,"/api/results/../handeye.yaml",headers=h)[0]==400

@pytest.mark.parametrize("bad",["incomplete","yaml_mismatch","missing_sample","wrong_camera","symlink"])
def test_invalid_results_not_offered(tmp_path,bad):
    c,p,identity,r=catalog(tmp_path)
    if bad=="incomplete":
        r["calibration_complete"]=False;atomic(p/"results/handeye.json",r)
    elif bad=="yaml_mismatch":(p/"results/handeye.yaml").write_text("{}")
    elif bad=="missing_sample":(p/"samples/validation/010.json").unlink()
    elif bad=="wrong_camera":c.cfg={**c.cfg,"camera":{"frame":"chest_camera"}}
    else:
        target=tmp_path/"external.yaml";target.write_text(yaml.safe_dump(r))
        (p/"results/handeye.yaml").unlink();(p/"results/handeye.yaml").symlink_to(target)
    assert c.list()==[]
    with pytest.raises((ValueError,OSError)):c.read(identity)

def minimal_flow():
    f=Workflow.__new__(Workflow);f.lock=threading.RLock();f.thread=None;f.dry_run=False
    f.state="MANUAL";f.session=None;f.mode=EyeToHand();f.cfg={"calibration":{"mode":"eye_to_hand"},"tool":{"mount_confirmed":True},"run_grasp":{}}
    f.fixed={"head":0};f.grip_width=.02;f.camera_signature="old"
    f.scene=NS(fixed_grasp=object(),clear_board=lambda:None)
    f.hw=NS(motion=NS(ready=lambda:None,wait_stopped=lambda:None),gripper=NS())
    f.guard=lambda:None;f.say=lambda *a:None
    return f

@pytest.mark.parametrize("command",["gripper_open","gripper_grasp","confirm_mount"])
@pytest.mark.parametrize("state",["RUNNING","PAUSED","DONE"])
def test_existing_session_blocks_remount(command,state):
    f=minimal_flow();f.state=state;f.session=object()
    with pytest.raises(ValueError,match="新建一轮"):f.submit(command)

def test_gripper_clears_all_mount_baselines_before_command():
    f=minimal_flow();sent=[]
    def gripper(opened,guard,force_n):
        assert f.cfg["tool"]["mount_confirmed"] is False and "run_grasp" not in f.cfg
        assert f.fixed is None and f.grip_width is None and f.scene.fixed_grasp is None
        sent.append((opened,force_n))
    f.hw.gripper.set_gripper=gripper
    f.control_gripper(False,80)
    assert sent==[(False,80)]

def test_default_force_and_hardware_limits():
    d=Kitt58.__new__(Kitt58);d.arm="right";d.cfg={"gripper":{"default_force_n":80}}
    d.roles={"right_gripper":NS(min_width=0,max_width=.09,min_speed=.005,max_speed=.15,min_force=15,max_force=90,features=["command","force_limit","grasp_detection"],model="test")}
    caps=d.gripper_capabilities()
    assert caps["default_force_n"]==80 and caps["closing_speed_m_s"]==.005
    from autocalib.control.gripper import checked_request
    assert checked_request(caps,"grasp",0,80)==(0,80,.005)
    with pytest.raises(ValueError):checked_request(caps,"grasp",0,91)

def test_left_mount_uses_left_width_and_new_anchor(monkeypatch):
    from copy import deepcopy
    from autocalib.fixed_grasp import record_operator_mount
    from test_fixed_grasp import fixture
    base,cfg,p=fixture()
    source=deepcopy(cfg["run_grasp"])
    class Model:
        by_child={"left_gripper_left_bar_link":{"name":"left_bar"},
                  "right_gripper_left_bar_link":{"name":"bar"}}
        def rigid_root(self,link):return "wrist"
        def fk(self,p,tip,reference):
            t=np.eye(4)
            if tip.endswith("_arm_ee"):t[0,3]=p.get("tx",0)
            if tip=="left_gripper_left_bar_link":t[1,3]=p["left_bar"]
            return t
    cfg["arms"]["left"]=deepcopy(cfg["arms"]["right"])
    cfg["arms"]["left"]["end_effector_frame"]="left_arm_ee"
    cfg["fixed_joints"]={"left":["head"],"right":["head"]}
    cfg["motion"]={};cfg["tool"]["source"]={"plan":"profile"}
    p.update(left_gripper_finger_joint=.04,left_bar=.002,tx=.15)
    def imported(c,path,arm):
        assert arm=="right"
        c["run_grasp"]=deepcopy(source)
    monkeypatch.setattr("autocalib.fixed_grasp.import_plan",imported)
    rebound=record_operator_mount(Model(),cfg,"left",p,{"width":.04,"moving":False})
    data=rebound["run_grasp"]
    assert data["gripper_width_m"]==.04
    assert all(link.startswith("left_") for _,link in data["baseline"]["pairs"])
    assert data["fixed_positions"]=={"head":0}
    assert not np.allclose(data["anchor_tool_points"],source["anchor_tool_points"])

def test_switch_new_config_clears_mount_and_preserves_source():
    from autocalib.cli import load_config
    from autocalib.factory import arm_config
    c=load_config("config/robots/example_head.yaml","right")
    c["tool"]["mount_confirmed"]=True;c["run_grasp"]={"old":True}
    left=arm_config(c,"left")
    assert left["selected_arm"]=="left" and left["camera"]["frame"]=="head_camera_color_optical_frame"
    assert not left["tool"]["mount_confirmed"] and "run_grasp" not in left
    assert left["tool"]["ee_collision_boxes"]==c["tool"]["ee_collision_boxes"]
    assert c["tool"]["arm"]=="right" and c["tool"]["mount_confirmed"]
