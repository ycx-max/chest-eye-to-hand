"""The requested current envelope remains the default, including oriented geometry."""
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from autocalib.cli import load_config
from autocalib.tool_geometry import collision_boxes,box_transform,check_board_inside
from autocalib.workflow import Workflow
from autocalib.planning.scene import CollisionScene

ROOT=Path(__file__).resolve().parents[1]

def test_public_example_requires_measurement_and_has_no_enabled_contact_exemptions():
    cfg=load_config("config/robots/example_head.yaml","right")
    tool=cfg["tool"]
    assert not tool["geometry_confirmed"] and not tool["mount_confirmed"]
    assert not tool["contact_profile"]["enabled"] and "source" not in tool
    assert len(tool["ee_collision_boxes"])==3
    with pytest.raises(ValueError):collision_boxes(tool)
    tool["geometry_confirmed"]=True
    assert len(collision_boxes(tool))==3
    assert tool["end_effector_frame"]=="right_arm_ee"

def test_rotated_box_contains_board_in_box_axes():
    board={"family":"checkerboard","cols":12,"rows":9,"square_length_m":.01,"physical_size_m":.15}
    mount=np.eye(4);mount[:3,:3]=Rotation.from_euler("xyz",[np.pi/2,0,.2]).as_matrix()
    center=mount[:3,:3]@np.array([.05,.035,0])
    box={"size_m":[.151,.151,.002],"center_m":center.tolist(),"rpy_rad":[np.pi/2,0,.2]}
    check_board_inside(mount,board,[box])
    with pytest.raises(ValueError,match="超出"):
        check_board_inside(mount,board,[{**box,"rpy_rad":[0,0,0]}])

@pytest.mark.parametrize("rpy",[[0,float("nan"),0],[0,float("inf"),0],[1,2]])
def test_invalid_box_rotation_rejected(rpy):
    tool={"geometry_confirmed":True,"ee_collision_boxes":[{"size_m":[1,1,1],"center_m":[0,0,0],"rpy_rad":rpy}]}
    with pytest.raises(ValueError,match="rpy_rad"):collision_boxes(tool)

def test_missing_rotation_keeps_legacy_axis_aligned_boxes():
    pose=box_transform({"center_m":[1,2,3]})
    np.testing.assert_array_equal(pose[:3,:3],np.eye(3))
    np.testing.assert_array_equal(pose[:3,3],[1,2,3])

def test_default_binds_selected_arm_but_wrong_explicit_frame_rejected():
    f=Workflow.__new__(Workflow)
    f.cfg=load_config("config/robots/example_head.yaml","left")
    f.cfg["tool"]["geometry_confirmed"]=True
    f.arm="left";f.tip="left_arm_ee";f.mode=SimpleNamespace(requires_held_board=True)
    f.require_geometry()
    assert f.cfg["tool"]["end_effector_frame"]=="left_arm_ee"
    f.cfg["tool"]["end_effector_frame"]="right_arm_ee"
    with pytest.raises(ValueError,match="另一机械臂"):f.require_geometry()

def test_collision_engine_uses_box_orientation():
    class Model:
        links={"obstacle":ET.fromstring('<link name="obstacle"><collision><origin xyz="0 0.08 0"/><geometry><sphere radius="0.005"/></geometry></collision></link>')}
        by_child={}
        def moving_links(self,names):return {"tip"}
        def transforms(self,positions,links):return {name:np.eye(4) for name in links}
    scene=CollisionScene(Model(),[],{"clearance_m":.001},lambda p:p)
    box={"size_m":[.2,.02,.02],"center_m":[0,0,0],"rpy_rad":[0,0,np.pi/2]}
    scene.attach_board("tip",np.eye(4),[box],[])
    with pytest.raises(ValueError,match="碰撞"):scene.check({})
    scene.attach_board("tip",np.eye(4),[{**box,"rpy_rad":[0,0,0]}],[])
    assert scene.check({})["minimum_clearance_m"]>.05
