import json
from concurrent.futures import Future
from types import SimpleNamespace
import pytest
from autocalib.control.transaction import MotionTransaction
from autocalib.adapters.kitt58 import Kitt58

def done(value):
    f=Future();f.set_result(value);return f
class Handle:
    def __init__(self,accepted=True):
        self.accepted=accepted;self.cancel_count=0;self.result=Future()
    def cancel_goal_async(self):
        self.cancel_count+=1
        return done(SimpleNamespace())
    def get_result_async(self):return self.result
def tx(tmp_path):return MotionTransaction(tmp_path/"unknown.json","right/controller")

def test_delayed_acceptance_cancel_is_not_terminal(tmp_path):
    t=tx(tmp_path);pending=Future();t.send(lambda identity:pending,lambda:None,"hash")
    t.stop();h=Handle();pending.set_result(h)
    assert h.cancel_count==1 and t.path.exists()
    with pytest.raises(RuntimeError):t.send(lambda _:None,lambda:None,"hash")
    t.finish(5);assert not t.path.exists()
    receipt=json.loads(next((tmp_path/"motion_receipts").glob("*.json")).read_text())
    assert receipt["terminal_confirmed"] and receipt["goal_uuid"]

def test_restart_and_send_failure_retain_marker(tmp_path):
    t=tx(tmp_path)
    def broken(_):raise OSError("disconnect")
    with pytest.raises(OSError):t.send(broken,lambda:None,"hash")
    assert t.path.exists()
    with pytest.raises(RuntimeError):tx(tmp_path).assert_idle()

def test_guard_prevents_publication(tmp_path):
    t=tx(tmp_path);sent=[]
    def stopped():raise RuntimeError("stopped")
    with pytest.raises(RuntimeError):t.send(lambda identity:sent.append(identity),stopped,"hash")
    assert not sent and not t.path.exists()

@pytest.mark.parametrize("status",[4,5,6])
def test_terminal_clears_receipt(tmp_path,status):
    t=tx(tmp_path);h=Handle()
    pending=t.send(lambda _:done(h),lambda:None,"hash")
    assert pending.result() is h
    t.finish(status);t.assert_idle()

def test_rejected_synchronous_callback(tmp_path):
    t=tx(tmp_path);h=Handle(False)
    f=t.send(lambda _:done(h),lambda:None,"hash")
    assert f.result() is h and not t.path.exists()
    t.assert_idle()

def test_unknown_status_and_cancel_reply_do_not_clear(tmp_path):
    t=tx(tmp_path);t.send(lambda _:done(Handle()),lambda:None,"hash")
    t.stop()
    with pytest.raises(RuntimeError):t.finish(3)
    assert t.path.exists()

def test_adapter_waits_for_terminal_not_cancel_ack(tmp_path):
    t=tx(tmp_path);h=Handle();f=Future();t.send(lambda _:f,lambda:None,"hash")
    driver=Kitt58.__new__(Kitt58);driver.transaction=t;driver.fault=None
    f.set_result(h)
    with pytest.raises(RuntimeError,match="超时"):driver.wait_stopped(timeout=.02)
    assert t.path.exists()
    h.result.set_result(SimpleNamespace(status=5))
    driver.wait_stopped()
    assert not t.path.exists()
