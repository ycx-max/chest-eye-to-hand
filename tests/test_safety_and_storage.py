import json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from autocalib.contracts import Trajectory,Snapshot
from autocalib.storage import Session,read_samples,dumps
from autocalib.planning.model import URDFModel
from autocalib.planning.scene import CollisionScene
from autocalib.adapters.kitt58 import Kitt58
from autocalib.workflow import Workflow,Stopped

@pytest.mark.parametrize("value",[float("nan"),float("inf")])
def test_nonfinite_trajectory_rejected(value):
    t=Trajectory(("j",),np.array([[0],[value]]),np.array([0,1]),np.zeros((2,1)),np.zeros((2,1)))
    with pytest.raises(ValueError):t.validate()

def test_numpy_status_serializable_and_nan_rejected():
    assert json.loads(dumps({"ready":np.bool_(True),"n":np.int64(2)}))=={"ready":True,"n":2}
    with pytest.raises(ValueError):dumps({"bad":float("nan")})

def test_storage_ignores_uncommitted_images(tmp_path):
    s=Session(tmp_path,"robot","left",{"value":1})
    record=s.save_sample("train",1,{"T_reference_ee":np.eye(4)},np.zeros((12,12,3),np.uint8))
    (s.path/"samples/train/002.png").write_bytes(b"interrupted")
    meta,samples=read_samples(s.path)
    assert len(samples)==1 and samples[0]["index"]==1
    with pytest.raises(ValueError):s.save_sample("train",1,{},np.zeros((2,2,3),np.uint8))
    record["config_sha256"]="wrong";(s.path/"samples/train/001.json").write_text(dumps(record))
    with pytest.raises(ValueError):read_samples(s.path)

def test_scene_checks_attached_board_and_other_body():
    xml="""<robot name="test"><link name="base"/><link name="arm"><collision><geometry><sphere radius=".05"/></geometry></collision></link>
    <link name="body"><collision><geometry><sphere radius=".05"/></geometry></collision></link>
    <joint name="j" type="prismatic"><parent link="base"/><child link="arm"/><axis xyz="1 0 0"/><limit lower="0" upper="2" velocity="1"/></joint>
    <joint name="fixed" type="fixed"><parent link="base"/><child link="body"/><origin xyz="1 0 0"/></joint></robot>"""
    m=URDFModel(xml)
    scene=CollisionScene(m,["j"],{"clearance_m":.01},lambda p:p)
    # Link is attached to the base by a joint, so model-adjacency exempts it.
    # Attached board has only explicit touch links and must still detect body contact.
    mount=np.eye(4);mount[0,3]=.8
    scene.attach_board("arm",mount,[{"size_m":[.2,.2,.2],"center_m":[0,0,0]}],["arm"])
    with pytest.raises(ValueError,match="标定板"):scene.check({"j":.2})

def test_dry_run_never_creates_motion_clients():
    driver=Kitt58.__new__(Kitt58);driver.dry_run=True
    with pytest.raises(RuntimeError,match="dry-run"):driver.execute(None,lambda:None)
    with pytest.raises(RuntimeError,match="dry-run"):driver.set_gripper(True,lambda:None)

def guard_fixture(state="RUNNING"):
    import threading
    flow=Workflow.__new__(Workflow)
    flow.stop_event=threading.Event();flow.last_health=0
    flow.state=state;flow.fixed={"waist":0};flow.grip_width=None
    flow.jog_key=None;flow.jog_deadline=0;flow.session=None;flow.last_collision_health=0
    flow.scene=SimpleNamespace(check=lambda positions:None)
    flow.hw=SimpleNamespace(state=SimpleNamespace(snapshot=lambda:Snapshot({"waist":0},0,time.monotonic(),{})))
    return flow

def test_auto_guard_does_not_require_browser_heartbeat():
    flow=guard_fixture()
    assert not hasattr(flow,"heartbeat")
    flow.guard()
    flow.last_health=0
    flow.guard()

def test_fixed_side_drift_still_stops_auto():
    flow=guard_fixture()
    flow.hw.state.snapshot=lambda:Snapshot({"waist":.1},0,time.monotonic(),{})
    with pytest.raises(Stopped,match="固定侧"):flow.guard()

def test_manual_key_expiry_still_stops_current_segment():
    flow=guard_fixture("MANUAL")
    flow.jog_key="w";flow.jog_deadline=time.monotonic()-.1
    with pytest.raises(Stopped,match="键盘控制"):flow.guard()

def test_delayed_key_release_cannot_stop_automatic_run():
    flow=guard_fixture();flow.session=object();calls=[]
    flow.lock=__import__("threading").RLock()
    flow.hw.motion=SimpleNamespace(stop=lambda:calls.append("stop"))
    flow.submit("jog_release")
    assert calls==[] and not flow.stop_event.is_set()
    flow.submit("stop")
    assert calls==["stop"]
    with pytest.raises(Stopped,match="操作已停止"):flow.guard()

def test_manual_key_release_stops_motion():
    flow=guard_fixture("MANUAL");calls=[]
    flow.hw.motion=SimpleNamespace(stop=lambda:calls.append("stop"))
    flow.submit("jog_release")
    assert calls==["stop"] and flow.stop_event.is_set()

def test_auto_collision_check_still_stops_motion():
    flow=guard_fixture()
    def collision(positions):raise ValueError("模型碰撞")
    flow.scene.check=collision
    with pytest.raises(Stopped,match="模型碰撞"):flow.guard()

def test_joint_number_in_tracking_error():
    d=Kitt58.__new__(Kitt58)
    d.names=("one","two","three");d.arm="left"
    d.capabilities=SimpleNamespace(quintic=True);d.parameters={"interpolate_from_desired_state":False}
    d.cfg={"motion":{"tracking_error_rad":.01}}
    d.snapshot=lambda:Snapshot({"one":0,"two":0,"three":0},0,0,{})
    d.node=SimpleNamespace(get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=100*10**9)))
    d.ctrl=(SimpleNamespace(joint_names=d.names,header=SimpleNamespace(stamp=SimpleNamespace(sec=100,nanosec=0)),
        reference=SimpleNamespace(positions=[0,0,.05]),feedback=SimpleNamespace(positions=[0,0,0])),time.monotonic())
    with pytest.raises(RuntimeError,match="第 3 关节"):d.ready()


def test_shared_lease_and_receipts_are_independent_of_checkout_and_data_root(tmp_path,monkeypatch):
    from autocalib.control.ownership import RobotLease,runtime_paths
    import tempfile
    monkeypatch.setattr(tempfile,"gettempdir",lambda:str(tmp_path))
    a=tmp_path/"one";b=tmp_path/"two";a.mkdir();b.mkdir()
    monkeypatch.chdir(a);first=runtime_paths(0)
    lease=RobotLease(first["lock"],"right")
    try:
        monkeypatch.chdir(b);second=runtime_paths(0)
        assert first==second
        with pytest.raises(RuntimeError,match="占用"):RobotLease(second["lock"],"left")
        first["motion"].write_text("pending")
    finally:lease.close()
    replacement=RobotLease(second["lock"],"left");replacement.close()
    assert second["motion"].read_text()=="pending"
