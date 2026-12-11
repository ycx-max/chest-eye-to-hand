import json,threading,hashlib
from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autocalib.cli import load_config
from autocalib.workflow import Workflow
from autocalib.simulate import dataset
from autocalib.calibration.modes import EyeToHand
from autocalib.contracts import Snapshot
from autocalib.storage import Session,read_samples,atomic
from autocalib.resume import verified_training,restore_training
from autocalib.planning.sampler import goals
from autocalib.vision.geometry import board_outline
from scipy.spatial.transform import Rotation

def make(tmp_path,monkeypatch):
    cfg=load_config("config/robots/example_head.yaml","right")
    x,y,b,c=dataset();xml='<robot name="test"><link name="base"/></robot>'
    session=Session(tmp_path/"source",cfg["id"],"right",cfg,mode="eye_to_hand")
    (session.path/"robot.urdf").write_text(xml)
    a=cfg["arms"]["right"];names=tuple(a["joints"])
    frames={"reference":a["reference_frame"],"ee":a["end_effector_frame"],"camera":cfg["camera"]["frame"]}
    positions={n:0. for n in list(names)+cfg["fixed_joints"]["right"]}
    camera={"frame":frames["camera"],"k":[1,0,0,0,1,0,0,0,1]}
    for i in range(17):
        session.save_sample("train",i+1,{"mode":"eye_to_hand","T_reference_ee":b[i],
            "board":{"T_camera_board":c[i]},"joints":positions,"frames":frames,"camera":camera,
            "image_stamp":float(i),"joint_stamp":float(i)},np.zeros((8,8,3),np.uint8))
    atomic(session.path/"finish.json",{"status":"CALCULATED"})
    f=Workflow.__new__(Workflow);f.cfg=deepcopy(cfg);f.arm="right";f.names=names;f.root=tmp_path/"resumed"
    f.reference=frames["reference"];f.tip=frames["ee"];f.mode=EyeToHand()
    f.cfg["calibration"].update(sampling_rotation_deg=12.,sampling_translation_m=.015)
    f.bootstrapped=False;f.lock=threading.RLock();f.candidate_batches={"train":0,"validation":0}
    f.training=[];f.validation=[];f.session=None;f.sequence=0;f.guard=lambda:None
    f.hw=NS(model=NS(xml=xml),motion=NS(ready=lambda:Snapshot(positions,0,0,{}),wait_stopped=lambda:None),
        camera=NS(frame=lambda:NS(stamp=100.,intrinsics=camera)))
    f.check_gripper_for_mode=lambda:{"width":.02}
    f.initialize_mode=lambda record:f.mode.initialize(np.array(record["T_reference_ee"]),x,np.array(record["board"]["T_camera_board"]))
    f.refresh_scene=lambda:None;f.detector=NS();f.check_q=lambda *a,**k:None
    fresh={"camera":camera,"board":{"T_camera_board":c[16]},"T_reference_ee":b[16],"image_stamp":101.}
    monkeypatch.setattr("autocalib.calibration.capture.capture",lambda *a,**k:(fresh,None))
    return session,f,fresh

def test_restore_preserves_bytes_origin_and_anchor(tmp_path,monkeypatch):
    s,f,_=make(tmp_path,monkeypatch);before={str(p):p.read_bytes() for p in s.path.rglob("*") if p.is_file()}
    restore_training(f,s.path)
    assert f.state=="PAUSED" and len(f.training)==17 and f.bootstrapped
    assert all(p.read_bytes()==before[str(p)] for p in s.path.rglob("*") if p.is_file())
    meta,rows=read_samples(f.session.path)
    for row in rows:
        source=json.loads((s.path/"samples/train"/f"{row['index']:03d}.json").read_text())
        assert (f.session.path/row["image"]).read_bytes()==(s.path/source["image"]).read_bytes()
        assert row["image_stamp"]==source["image_stamp"]
        assert row["source_config_sha256"]==source["config_sha256"] and row["source_record_sha256"]
    assert np.allclose(f.anchor_q,0) and f.validation==[]
    assert meta["config"]["calibration"]["sampling_rotation_deg"]==12

@pytest.mark.parametrize("changed",["capture","tool","motion"])
def test_restore_rejects_changed_capture_or_geometry(tmp_path,monkeypatch,changed):
    s,f,_=make(tmp_path,monkeypatch);f.cfg[changed]["unexpected_change"]=True
    with pytest.raises(ValueError):verified_training(s.path,f.cfg,"right",f.hw.model.xml)

def test_restore_requires_finish_and_fresh_capture(tmp_path,monkeypatch):
    s,f,fresh=make(tmp_path,monkeypatch);fresh["image_stamp"]=99.
    with pytest.raises(ValueError,match="新的采集帧"):restore_training(f,s.path)
    (s.path/"finish.json").unlink()
    with pytest.raises(ValueError,match="停止并保存"):verified_training(s.path,f.cfg,"right",f.hw.model.xml)

def test_narrow_sampling_bounds_and_independent_splits():
    cfg=load_config("config/robots/example_head.yaml","right")
    board=cfg["board"];anchor=np.eye(4);anchor[2,3]=.5;center=board_outline(board).mean(axis=0)
    sets=[]
    for split in ("train","validation"):
        samples=list(goals(anchor,board,split,180,wide=True,rotation_deg=12,translation_m=.015))
        sets.append(samples)
        for t in samples:
            assert np.degrees(Rotation.from_matrix(t[:3,:3]).magnitude())<=12+1e-9
            assert np.abs(t[:3,:3]@center+t[:3,3]-(center+anchor[:3,3])).max()<=.015+1e-9
    assert not np.allclose(sets[0][0],sets[1][0])
