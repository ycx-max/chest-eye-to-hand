from types import SimpleNamespace as NS
import time
import numpy as np
import pytest
from autocalib.adapters.kitt58 import Kitt58
from autocalib.contracts import Snapshot
from autocalib.cli import load_config

def driver():
    d=Kitt58.__new__(Kitt58)
    d.names=("j1","j2");d.arm="right"
    d.cfg={"motion":{"tracking_error_rad":np.radians(1)}}
    d.node=NS(get_clock=lambda:NS(now=lambda:NS(nanoseconds=100*10**9)))
    d.capabilities=NS(quintic=True);d.parameters={}
    return d

def message(ref=(0,0),actual=(0,0),sec=100):
    return NS(joint_names=("j1","j2"),header=NS(stamp=NS(sec=sec,nanosec=0)),
              reference=NS(positions=ref),feedback=NS(positions=actual))

def test_async_hardware_snapshot_is_not_used_for_tracking():
    d=driver()
    snap=Snapshot({"j1":.5,"j2":.5},100,time.monotonic(),{})
    d.snapshot=lambda:snap
    d.ctrl=(message(),time.monotonic())
    assert d.ready() is snap

@pytest.mark.parametrize("degrees",[0,.58,.99,1])
def test_within_one_degree_is_allowed(degrees):
    driver().check_tracking(message((0,np.radians(degrees))),time.monotonic())

def test_over_one_degree_reports_joint_and_same_frame_values():
    with pytest.raises(RuntimeError,match="第 2 关节.*1.010.*阈值 1.000.*同帧目标"):
        driver().check_tracking(message((0,np.radians(1.01))),time.monotonic())

@pytest.mark.parametrize("ref,actual",[
    ([],[0,0]),([0,0],[]),([0,float("nan")],[0,0]),([0,0],[0,float("inf")])])
def test_invalid_controller_values_fail_closed(ref,actual):
    with pytest.raises(RuntimeError,match="同帧目标/反馈无效"):
        driver().check_tracking(message(ref,actual),time.monotonic())

def test_stale_source_rejected_even_if_received_now():
    with pytest.raises(RuntimeError,match="过期"):
        driver().check_tracking(message(sec=99),time.monotonic())
    with pytest.raises(RuntimeError,match="过期"):
        driver().check_tracking(message(),time.monotonic()-1)
    with pytest.raises(RuntimeError,match="过期"):
        driver().check_tracking(message(sec=101),time.monotonic())

def test_controller_joint_order_must_match():
    m=message();m.joint_names=("j2","j1")
    with pytest.raises(RuntimeError,match="顺序"):
        driver().check_tracking(m,time.monotonic())

def test_78_config_has_exact_one_degree_threshold():
    for arm in ("left","right"):
        assert load_config("config/robots/example_dual.yaml",arm)["motion"]["tracking_error_rad"]==np.radians(1)
