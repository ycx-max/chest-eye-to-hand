from concurrent.futures import Future
from types import SimpleNamespace
import threading,time
import pytest
from autocalib.adapters.kitt58 import Kitt58
from autocalib.contracts import Snapshot

def test_old_source_timestamp_rejected_even_if_received_now():
    a=Kitt58.__new__(Kitt58);a.fault=None;a.lock=threading.RLock()
    a.node=SimpleNamespace(get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=100*10**9)))
    a.history=[Snapshot({"j":0},90,time.monotonic(),{"j":0})];a.groups={};a.cfg={"monitored_groups":[]}
    with pytest.raises(RuntimeError,match="过期"):a.snapshot()

def test_pairing_refuses_unsynchronized_image():
    a=Kitt58.__new__(Kitt58);a.lock=threading.RLock()
    a.history=[Snapshot({"j":0},1,0,{"j":0}),Snapshot({"j":.1},1.1,0,{"j":0})]
    assert a.state_at(1.09,.04).stamp==1.1
    with pytest.raises(ValueError,match="不同步"):a.state_at(2,.04)

def test_wait_pumps_guard_and_times_out():
    a=Kitt58.__new__(Kitt58);a.fault=None;calls=[]
    with pytest.raises(RuntimeError,match="超时"):a._wait(Future(),.02,lambda:calls.append(1))
    assert calls
