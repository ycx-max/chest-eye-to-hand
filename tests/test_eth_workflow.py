"""Exercise the real workflow state machine with a synthetic independent robot.
No ROS is imported and no robot commands can be sent by this fixture.
"""
import threading,time
from types import SimpleNamespace
import numpy as np
import pytest
from autocalib.workflow import Workflow
from autocalib.math3d import inverse
from autocalib.contracts import Snapshot
from autocalib.storage import read_samples
from autocalib.simulate import dataset as eih_dataset
from autocalib.calibration.modes import EyeToHand

def test_eth_30_train_then_10_held_out_and_freeze(tmp_path,monkeypatch):
    x,y,poses,boards=eih_dataset()
    f=Workflow.__new__(Workflow)
    f.cfg={"id":"synthetic","camera":{"frame":"camera"},"board":{},"calibration":{"mode":"eye_to_hand","training_samples":30,"validation_samples":10,"max_candidates":180,
          "acceptance":{"minimum_validation_samples":10,"translation_rms_mm":2.,"rotation_rms_deg":.5}},"fixed_joints":{"left":[]} }
    f.arm="left";f.root=tmp_path;f.names=("joint",);f.reference="reference";f.tip="tip"
    f.candidate_batches={"train":0,"validation":0}
    f.stage="train";f.training=[];f.validation=[];f.frozen=None;f.session=None
    f.lock=threading.RLock();f.state="MANUAL";f.message="";f.sequence=0;f.attempts={"train":0,"validation":0}
    f.lower=np.array([-10]);f.upper=np.array([10]);f.bootstrapped=False
    f.mode=EyeToHand();f.mode.initialize(poses[0],x,boards[0])
    snap=Snapshot({"joint":0},0,0,{"joint":0})
    f.hw=SimpleNamespace(model=SimpleNamespace(xml="<robot/>"),state=SimpleNamespace(snapshot=lambda:snap),
                         gripper=SimpleNamespace(gripper_state=lambda:{"width":.02}))
    def record(i):return {"T_reference_ee":poses[i],"board":{"T_camera_board":boards[i]},"joints":{"joint":0},"camera":{}}
    image=np.zeros((20,20,3),np.uint8)
    f.prepare=lambda:(snap,record(0),image);f.guard=lambda:None;f.refresh_scene=lambda:None
    f.move=lambda q:None
    f.solve=lambda:__import__("autocalib.calibration.solver",fromlist=["compute"]).compute(
        [np.array(s["T_reference_ee"]) for s in f.training],[np.array(s["board"]["T_camera_board"]) for s in f.training],[],[],mode="eye_to_hand")
    frozen_before=[]
    def sample(split,q):
        if split=="validation":
            assert len(f.training)==30 and f.frozen is not None
            frozen_before.append(np.array(f.frozen["T_reference_camera"]).copy())
        target=f.training if split=="train" else f.validation
        i=len(f.training)+len(f.validation)
        target.append(f.session.save_sample(split,len(target)+1,record(i),image))
    f.sample=sample
    monkeypatch.setattr("autocalib.workflow.goals",lambda *a,**k:iter([np.eye(4)]*180))
    monkeypatch.setattr("autocalib.workflow.visible",lambda *a:True)
    monkeypatch.setattr("autocalib.workflow.ik",lambda *a:[np.array([0.])])
    # Nominal is exact, so bootstrap gate passes.
    f.cfg["board"]["dimensions_measured"]=True
    f.run()
    assert f.state=="DONE" and len(f.training)==30 and len(f.validation)==10
    assert all(np.array_equal(frozen_before[0],z) for z in frozen_before)
    assert f.frozen["validation"]["complete"]
    assert f.frozen["held_out_consistency_passed"] is None
    assert "未通过" not in f.message and "RMS" in f.message
    meta,samples=read_samples(f.session.path)
    assert meta["calibration_mode"]=="eye_to_hand"
    assert "eye_to_hand" in str(f.session.path)
    assert len(samples)==40 and (f.session.path/"results"/"report.html").exists()
