import time
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autocalib.calibration import capture as module

def capture_fixture(monkeypatch, drift=False):
    monkeypatch.setattr(module,"settle",lambda *a,**k:None)
    counter=[0]
    def frame():
        counter[0]+=1
        return NS(image=np.zeros((20,20,3),np.uint8),intrinsics={"frame":"head","k":[]},
            stamp=100.+counter[0],received=time.monotonic())
    def state_at(stamp,delta):
        return NS(stamp=stamp,positions={"j":.005*(stamp-101) if drift else 0.})
    detector=NS(limits={"burst_frames":5},estimate=lambda *a:{
        "T_camera_board":np.eye(4).tolist(),"image_corners":[[1.,1.],[2.,2.]],
        "corner_ids":[0,1],"reprojection_rms_px":.1})
    hw=NS(camera=NS(frame=frame),state=NS(state_at=state_at),
        model=NS(fk=lambda *a:np.eye(4)))
    return hw,detector

def test_five_unique_frames_stored_as_one_pose(monkeypatch):
    hw,detector=capture_fixture(monkeypatch)
    row,_=module.capture(hw,detector,["j"],"head_pitch_link","right_arm_ee",None,lambda:None)
    assert row["stable_burst"]["frame_count"]==5
    assert len({s["image_stamp"] for s in row["stable_burst"]["observations"]})==5
    assert row["frames"]["reference"]=="head_pitch_link"

def test_joint_drift_rejects_burst(monkeypatch):
    hw,detector=capture_fixture(monkeypatch,True)
    with pytest.raises(ValueError,match="未稳定"):
        module.capture(hw,detector,["j"],"head_pitch_link","right_arm_ee",None,lambda:None)

def test_checked_tool_does_not_allow_empty_geometry():
    from autocalib.tool_geometry import collision_boxes
    with pytest.raises(ValueError,match="包络"):
        collision_boxes({"geometry_confirmed":True,"ee_collision_boxes":[]})
