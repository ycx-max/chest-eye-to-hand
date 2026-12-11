import json
import threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from autocalib.tcp.config import probe_points, load_handeye
from autocalib.tcp.solver import reference_points, solve
from autocalib.math3d import inverse
from autocalib.storage import atomic
from autocalib.control.ownership import RobotLease
from autocalib.workbench import Workbench

def fixture():
    return {"positions_confirmed":True, "probes":[
        {"id":name,"base_position_mm":base,"axis_board":[0,0,-1],"grasp_height_mm":50}
        for name,base in zip(["P1","P2","P3"],[[0,0,0],[100,0,0],[0,100,0]])]}

def test_only_grasp_height_is_required_for_target_position():
    points=probe_points(fixture())
    assert np.allclose(points["P1"],[0,0,-.05])
    f=fixture();f["probes"][0]["grasp_height_mm"]=-1
    with pytest.raises(ValueError,match="抓取高度"):probe_points(f)
    f=fixture();f["positions_confirmed"]=False
    with pytest.raises(ValueError,match="确认"):probe_points(f)
    f=fixture();f["probes"][2]["base_position_mm"]=[200,0,0]
    with pytest.raises(ValueError,match="共线"):probe_points(f)

def test_visual_pose_and_grasp_pose_are_distinct_and_offset_is_in_flange():
    points=probe_points(fixture())
    tcp=np.array([.03,-.02,.18])
    image_ee=np.eye(4);image_ee[:3,:3]=Rotation.from_euler("xyz",[.2,.3,-.1]).as_matrix();image_ee[:3,3]=[.4,.2,.3]
    handeye=np.eye(4);handeye[:3,3]=[.05,0,.07]
    board=np.eye(4);board[:3,3]=[.5,.2,.4]
    camera_board=inverse(image_ee@handeye)@board
    targets=reference_points(image_ee,handeye,camera_board,points)
    records=[]
    for i,(name,target) in enumerate(targets.items()):
        t=np.eye(4);t[:3,:3]=Rotation.from_euler("xyz",[i*.2,-i*.15,.3]).as_matrix()
        t[:3,3]=np.array(target)-t[:3,:3]@tcp
        records.append({"index":i+1,"probe_id":name,"T_reference_flange":t.tolist(),"target_reference_m":target})
    r=solve(records,points)
    assert np.allclose(r["translation_m"],tcp,atol=1e-12)
    assert r["rms_mm"]<1e-9 and not r["orientation_calibrated"]
    records[0]["excluded"]=True
    with pytest.raises(ValueError,match="三个探针"):solve(records,points)

def test_handeye_requires_validation_identity_and_camera(tmp_path):
    cfg={"id":"robot","arms":{"right":{"reference_frame":"ref","end_effector_frame":"ee"}},
         "camera":{"frame":"camera"},"calibration":{"acceptance":{"minimum_validation_samples":10,
          "translation_rms_mm":2,"rotation_rms_deg":.5}}}
    camera={"frame":"camera","k":[1,2,3]}
    value={"robot":"robot","arm":"right","mode":"eye_in_hand","frames":{"reference":"ref","ee":"ee","camera":"camera"},
           "T_ee_camera":np.eye(4).tolist(),"held_out_consistency_passed":True,
           "camera_intrinsics":camera,"validation":{"passed":True,"count":10,"translation_rms_mm":1,"rotation_rms_deg":.2}}
    path=tmp_path/"handeye.yaml";path.write_text(json.dumps(value))
    assert np.allclose(load_handeye(path,cfg,"right",camera)[0],np.eye(4))
    with pytest.raises(ValueError,match="内参"):load_handeye(path,cfg,"right",{})
    value["held_out_consistency_passed"]=False
    value["validation"].update(passed=False, translation_rms_mm=4, rotation_rms_deg=1)
    path.write_text(json.dumps(value))
    assert np.allclose(load_handeye(path,cfg,"right",camera)[0],np.eye(4))
    value["validation"]["translation_rms_mm"]=float("nan");path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match="独立验证"):load_handeye(path,cfg,"right",camera)
    value["validation"]["translation_rms_mm"]=4
    value["validation"]["count"]=0;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match="独立验证"):load_handeye(path,cfg,"right",camera)

def test_robot_lease_never_overwrites_another_owner(tmp_path):
    p=tmp_path/"lock"
    a=RobotLease(p,"right")
    before=p.read_text()
    try:
        with pytest.raises(RuntimeError,match="占用"):RobotLease(p,"left")
        assert p.read_text()==before
    finally:a.close()
    b=RobotLease(p,"left");b.close()

class Flow:
    def __init__(self, path=None):
        self.state="MANUAL";self.thread=None;self.dry_run=True;self.session=None
        if path:
            self.session=SimpleNamespace(path=path)
            path.mkdir()
        self.hw=SimpleNamespace(motion=SimpleNamespace(activity=lambda:{"external":[]},stop=lambda:None))
        self.message="";self.saved=False;self.calls=[];self.stop_called=threading.Event()
    def status(self):
        return {"state":self.state,"busy":bool(self.thread and self.thread.is_alive()),
                "session":str(self.session.path) if self.session else None}
    def stop(self,*a):self.stop_called.set()
    def close(self):self.stop()
    def submit(self,c,**a):self.calls.append(c)
    def save_progress(self):self.saved=True

def test_switch_rejects_paused_session_and_external_occupation(tmp_path):
    f=Flow(tmp_path/"s");f.state="PAUSED"
    w=Workbench(f,{"tcp":lambda:Flow(),"handeye":lambda:Flow()})
    with pytest.raises(ValueError,match="暂停"):w.submit("switch_task",task="tcp")
    assert w.flow is f
    f.state="FINISHED"
    f.hw.motion.activity=lambda:{"external":["another robot controller"]}
    with pytest.raises(ValueError,match="占用"):w.submit("switch_task",task="tcp")
    f.hw.motion.activity=lambda:{"external":[]}
    w.submit("switch_task",task="tcp")
    assert w.task=="tcp" and w.flow is not f

def test_exit_waits_for_worker_before_solve_and_preserves_incomplete_data(tmp_path,monkeypatch):
    f=Flow(tmp_path/"s");release=threading.Event()
    f.thread=threading.Thread(target=lambda:release.wait(5));f.thread.start()
    w=Workbench(f,{"handeye":lambda:Flow()})
    called=[]
    def solve(path):
        assert not f.thread.is_alive() and f.saved
        called.append(path)
        raise ValueError("训练样本只有2组")
    monkeypatch.setattr("autocalib.workbench.solve_session",solve)
    w.submit("finish_exit")
    assert f.stop_called.wait(1)
    with pytest.raises(ValueError,match="正在"):w.submit("start")
    assert not called and not w.exit_ready.is_set()
    release.set();w.admin.join(3)
    assert w.exit_ready.is_set()
    result=json.loads((f.session.path/"finish.json").read_text())
    assert result["status"]=="SAVED_ONLY" and "2组" in result["reason"]
    assert f.state=="FINISHED"

def test_finish_does_not_exit_or_switch_if_stop_cannot_be_confirmed():
    f=Flow();w=Workbench(f,{"handeye":lambda:Flow()})
    w.quiesce=lambda:(_ for _ in ()).throw(RuntimeError("未停稳"))
    w.submit("finish_exit");w.admin.join(2)
    assert not w.exit_ready.is_set() and not w.closing
    assert "未停稳" in w.message

def test_stale_commands_cannot_control_new_task():
    f=Flow();w=Workbench(f,{"tcp":lambda:Flow(),"handeye":lambda:Flow()})
    w.submit("switch_task",task="tcp",expected_generation=0)
    with pytest.raises(ValueError,match="页面任务"):w.submit("gripper",expected_generation=0)
    assert w.flow.calls==[]
    w.submit("stop",expected_generation=0)
    assert w.flow.stop_called.is_set()

def test_tcp_flow_uses_feedback_and_can_record_when_camera_occluded(tmp_path,monkeypatch):
    from autocalib.cli import load_config
    from autocalib.contracts import Snapshot,CameraFrame
    from autocalib.tcp.workflow import TcpWorkflow
    from autocalib.tcp.storage import solve_session
    cfg=load_config("config/robots/example_wrist.yaml","right",board="charuco")
    camera={"frame":cfg["camera"]["frame"],"k":[100,0,50,0,100,50,0,0,1],"d":[0]*5,"width":100,"height":100}
    matrix=np.eye(4)
    class Model:
        xml="<robot/>";links={"flange":None,"right_arm_ee":None}
        def bounds(self,*a):return np.array([-3.]),np.array([3.])
        def rigid_root(self,*a):return "wrist"
        def fk(self,q,tip,base):return matrix.copy()
    positions={n:0. for n in cfg["fixed_joints"]["right"]}
    positions.update({n:0. for n in cfg["arms"]["right"]["joints"]})
    snap=Snapshot(positions,123,0,{n:0 for n in positions})
    grip={"grasped":False,"moving":False,"width":.08}
    hw=SimpleNamespace(model=Model(),state=SimpleNamespace(snapshot=lambda:snap),
        camera=SimpleNamespace(frame=lambda:CameraFrame(np.zeros((100,100,3),np.uint8),camera,123,0)),
        motion=SimpleNamespace(ready=lambda:snap,stop=lambda:None),
        gripper=SimpleNamespace(gripper_state=lambda:dict(grip)),resolve_mesh=lambda x:x)
    monkeypatch.setattr("autocalib.workflow.CollisionScene",lambda *a:SimpleNamespace(check=lambda *a:None))
    tool={"id":"test","frame_confirmed":True,"flange_frames":{"right":"flange"},"geometry_confirmed":True}
    result={"robot":cfg["id"],"arm":"right","mode":"eye_in_hand",
        "frames":{"reference":cfg["arms"]["right"]["reference_frame"],"ee":"right_arm_ee","camera":camera["frame"]},
        "T_ee_camera":np.eye(4).tolist(),"held_out_consistency_passed":True,"camera_intrinsics":camera,
        "validation":{"passed":True,"count":10,"translation_rms_mm":1,"rotation_rms_deg":.2}}
    handeye=tmp_path/"handeye.yaml";handeye.write_text(json.dumps(result))
    flow=TcpWorkflow(hw,cfg,"right",tmp_path/"sessions",fixture(),tool,handeye,False)
    observation={"T_reference_ee":np.eye(4).tolist(),"board":{"T_camera_board":np.eye(4).tolist()},"camera":camera}
    monkeypatch.setattr("autocalib.tcp.workflow.capture",lambda *a:(observation,np.zeros((100,100,3),np.uint8)))
    monkeypatch.setattr("autocalib.tcp.workflow.settle",lambda *a:snap)
    flow.detect()
    assert flow.observation and flow.session
    # Vision is now unavailable. Recording must use the saved visual anchor and live flange feedback.
    hw.camera.frame=lambda:(_ for _ in ()).throw(ValueError("occluded"))
    tcp=np.array([.02,.01,.15])
    for i,p in enumerate(["P1","P2","P3"]):
        flow.selected_probe=p
        matrix[:3,:3]=Rotation.from_euler("xyz",[.1*i,.2*i,0]).as_matrix()
        matrix[:3,3]=np.array(flow.observation["targets_reference_m"][p])-matrix[:3,:3]@tcp
        grip["grasped"]=True;grip["width"]=.01
        flow.grasp_epoch+=1
        flow.record_grasp()
        with pytest.raises(ValueError,match="已记录"):flow.record_grasp()
        with pytest.raises(ValueError,match="张开"):flow.jog()
    flow.calculate()
    assert np.allclose(flow.frozen["translation_m"],tcp)
    offline=solve_session(flow.session.path)
    assert np.allclose(offline["translation_m"],tcp)
    assert len(list((flow.session.path/"grasps").glob("*.json")))==3
    flow.exclude_last()
    with pytest.raises(ValueError,match="三个探针"):flow.calculate()

def test_http_sidebar_and_exit_lifecycle():
    from autocalib.web.server import Dashboard
    from test_web import request, session
    def build():
        f=Flow()
        f.hw.gripper=SimpleNamespace(gripper_state=lambda:{"moving":False,"grasped":False,"width":.08})
        return f
    workbench=Workbench(build(),{"handeye":build,"tcp":build})
    server=Dashboard(workbench,0)
    thread=threading.Thread(target=server.serve,daemon=True);thread.start()
    try:
        token=session(server);headers={"Authorization":"Bearer "+token}
        def command(name,**args):
            return request(server,"/api/command",{"client":"test-owner-123","command":name,"args":args},headers)
        assert command("switch_task",task="tcp",expected_generation=0)[0]==200
        assert request(server,"/api/status",headers=headers)[1]["task"]=="tcp"
        assert command("gripper",expected_generation=0)[0]==400
        assert command("finish_exit",expected_generation=1)[0]==200
        thread.join(3)
        assert not thread.is_alive() and workbench.exit_ready.is_set()
    finally:
        server.http.shutdown();server.close();thread.join(2)

def test_completed_handeye_is_carried_to_tcp_and_explicit_path_wins(tmp_path):
    f=Flow(tmp_path/"handeye");f.state="DONE";f.frozen={"held_out_consistency_passed":None,"validation":{"count":10,"translation_rms_mm":4,"rotation_rms_deg":.8}}
    def tcp():
        t=Flow();t.handeye_path=None;return t
    w=Workbench(f,{"handeye":lambda:Flow(),"tcp":tcp})
    w.submit("switch_task",task="tcp")
    assert w.flow.handeye_path==f.session.path/"results/handeye.yaml"
    def explicit():
        t=Flow();t.handeye_path=Path("/chosen/handeye.yaml");return t
    w=Workbench(f,{"handeye":lambda:Flow(),"tcp":explicit})
    w.submit("switch_task",task="tcp")
    assert w.flow.handeye_path==Path("/chosen/handeye.yaml")

def test_overlay_uses_current_camera_pose_and_disappears_on_occlusion():
    from autocalib.tcp.workflow import TcpWorkflow
    f=TcpWorkflow.__new__(TcpWorkflow)
    f.fixture=fixture();f.points=probe_points(f.fixture)
    t=np.eye(4);t[2,3]=1
    f.detector=SimpleNamespace(estimate=lambda *a:{"T_camera_board":t})
    image=np.zeros((200,200,3),np.uint8)
    camera={"k":[300,0,100,0,300,100,0,0,1],"d":[0]*5}
    overlay=f.annotate_probes(image.copy(),image,camera)
    assert overlay.any()
    f.detector.estimate=lambda *a:(_ for _ in ()).throw(ValueError("板被遮挡"))
    assert not f.annotate_probes(image.copy(),image,camera).any()

def test_controller_occupation_distinguishes_owned_and_foreign_goals():
    from autocalib.adapters.kitt58 import Kitt58
    driver=Kitt58.__new__(Kitt58);driver.lock=threading.RLock()
    driver.goal=SimpleNamespace(accepted=True,goal_id=SimpleNamespace(uuid=[1]*16))
    driver.grip_goal=None
    driver.action_status={"arm":[(bytes([1]*16),2)],"other_arm":[(bytes([2]*16),4)]}
    driver.command_topics=["/direct_trajectory"]
    driver.node=SimpleNamespace(count_publishers=lambda topic:0)
    assert driver.activity()["external"]==[]
    driver.action_status["other_arm"]=[(bytes([2]*16),2)]
    assert driver.activity()["external"]==["other_arm"]
    driver.node.count_publishers=lambda topic:1
    assert "/direct_trajectory" in driver.activity()["external"]
