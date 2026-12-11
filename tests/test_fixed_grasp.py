import json,hashlib
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from autocalib.fixed_grasp import FixedGrasp,corners,import_plan

def fixture():
    class Model:
        by_child={"right_gripper_left_bar_link":{"name":"bar"}}
        def rigid_root(self,link):return "wrist"
        def fk(self,p,tip,base):
            t=np.eye(4)
            if tip=="right_gripper_left_bar_link":t[0,3]=p["bar"]
            if tip=="right_arm_ee":t[0,3]=p.get("tx",0.)
            return t
    boxes=[{"size_m":[.2,.1,.03],"center_m":[0,0,0],"rpy_rad":[0,0,0]}]
    names=["j"+str(i) for i in range(7)]
    cfg={"arms":{"right":{"end_effector_frame":"right_arm_ee","reference_frame":"head","joints":names}},
         "tool":{"ee_collision_boxes":boxes},"run_grasp":{
         "baseline":{"pairs":[[0,"right_gripper_base_link"],[0,"right_gripper_left_bar_link"]],
                     "relative":{"right_gripper_base_link":np.eye(4).tolist(),"right_gripper_left_bar_link":np.eye(4).tolist()}},
         "fixed_positions":{"head":0.},"gripper_width_m":.02,"anchor_tool_points":corners(boxes).tolist(),
         "maximum_tool_displacement_m":.08,"wrist_limits":{"maximum_abs_yaw_deg":46.,
         "maximum_abs_pitch_deg":56.282,"maximum_sum_abs_pitch_yaw_deg":100.}}}
    positions={**dict.fromkeys(names,0.),"head":0.,"right_gripper_finger_joint":.02,"bar":0.}
    return Model(),cfg,positions

def test_only_recorded_pairs_and_source_geometry_used():
    model,cfg,p=fixture();g=FixedGrasp(model,cfg,"right");g.check(p)
    assert (0,"right_gripper_base_link") in g.pairs
    assert (1,"right_gripper_base_link") not in g.pairs
    bad=deepcopy(cfg);bad["run_grasp"]["baseline"]["pairs"].append([0,"right_arm_elbow_pitch_link"])
    with pytest.raises(ValueError):FixedGrasp(model,bad,"right")

@pytest.mark.parametrize("change",[{"bar":.0003},{"bar":float("nan")},{"head":.01},{"right_gripper_finger_joint":.03}])
def test_mount_or_station_change_is_runtime_stop(change):
    model,cfg,p=fixture();g=FixedGrasp(model,cfg,"right")
    with pytest.raises(RuntimeError):g.check({**p,**change})

def test_missing_linkage_is_runtime_stop():
    model,cfg,p=fixture();del p["bar"]
    with pytest.raises(RuntimeError):FixedGrasp(model,cfg,"right").check(p)

def test_target_outside_envelope_or_wrist_limits_rejected():
    model,cfg,p=fixture();g=FixedGrasp(model,cfg,"right")
    with pytest.raises(ValueError,match="80mm"):g.check({**p,"tx":.081})
    with pytest.raises(ValueError,match="腕部"):g.check({**p,"j6":np.deg2rad(47)})
    g.check({**p,"tx":.079})

def test_geometry_change_cannot_inherit_contacts(tmp_path):
    model,cfg,p=fixture()
    plan={"arm":"right","config":{"robot":{"hostname":"robot","reference":"head"},"tool":{"boxes_ee":[]}}}
    path=tmp_path/"plan.json";path.write_text(json.dumps(plan))
    cfg.update(id="robot",fixed_joints={"right":[]},motion={})
    cfg["tool"]["source"]={"plan_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    with pytest.raises(ValueError,match="包络尺寸"):import_plan(cfg,path,"right")
    path.write_text("{}")
    with pytest.raises(ValueError,match="来源"):import_plan(cfg,path,"right")


def test_public_mount_without_private_plan_preserves_limits_and_no_exemptions():
    from autocalib.fixed_grasp import record_operator_mount
    model,cfg,p=fixture();cfg.pop("run_grasp")
    cfg.update(fixed_joints={"right":["head"]},motion={"velocity_rad_s":.06})
    cfg["tool"]["contact_profile"]={"enabled":False,"pairs":[[0,"right_gripper_base_link"]]}
    fresh=record_operator_mount(model,cfg,"right",p,{"width":.02,"moving":False})
    assert fresh["run_grasp"]["baseline"]=={"pairs":[],"relative":{}}
    assert fresh["run_grasp"]["contact_policy"]=="no_exemptions"
    assert fresh["motion"]["velocity_rad_s"]==.025
    assert "run_grasp" not in cfg
    guard=FixedGrasp(model,fresh,"right")
    with pytest.raises(ValueError,match="80mm"):guard.check({**p,"tx":.081})
    with pytest.raises(RuntimeError):guard.check({**p,"right_gripper_finger_joint":.03})


def test_public_enabled_contact_profile_is_restricted_to_specific_gripper_links():
    from autocalib.fixed_grasp import record_operator_mount
    model,cfg,p=fixture();cfg.pop("run_grasp")
    cfg.update(fixed_joints={"right":["head"]},motion={})
    cfg["tool"]["contact_profile"]={"enabled":True,"pairs":[[0,"right_gripper_base_link"]]}
    fresh=record_operator_mount(model,cfg,"right",p,{"width":.02,"moving":False})
    assert FixedGrasp(model,fresh,"right").pairs=={(0,"right_gripper_base_link")}
    cfg["tool"]["contact_profile"]["pairs"]=[[3,"right_gripper_base_link"]]
    with pytest.raises(ValueError,match="越界"):
        record_operator_mount(model,cfg,"right",p,{"width":.02,"moving":False})
