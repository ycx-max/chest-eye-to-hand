"""Gripper transport and workflow regressions; all actuation is simulated."""
from concurrent.futures import Future
import math
import threading
from types import SimpleNamespace

import pytest

from autocalib.control.gripper import GripperControl, checked_request
from autocalib.control.transaction import MotionTransaction

CAPS = {'min_width': 0., 'max_width': .09, 'min_speed': .005, 'max_speed': .15,
        'min_force': 15., 'max_force': 90., 'default_force_n': 15.,
        'features': ['command', 'force_limit', 'grasp_detection']}


@pytest.fixture(autouse=True)
def ros_message_contract_doubles(monkeypatch):
    """Minimal message doubles for transport unit tests; not ROS ABI validation."""
    import importlib,sys,types
    class OpenGoal:
        def __init__(self):self.command=SimpleNamespace(position=0.,max_effort=0.)
    class GraspGoal:pass
    class UUID:
        def __init__(self,uuid=None):self.uuid=uuid
    for name,objects in {
        "control_msgs.action":{"GripperCommand":SimpleNamespace(Goal=OpenGoal)},
        "anyverse_robot_msgs.action":{"Grasp":SimpleNamespace(Goal=GraspGoal)},
        "unique_identifier_msgs.msg":{"UUID":UUID},
    }.items():
        try:importlib.import_module(name)
        except ImportError:
            module=types.ModuleType(name);module.__dict__.update(objects)
            monkeypatch.setitem(sys.modules,name,module)


def done(value):
    future = Future()
    future.set_result(value)
    return future


def control(tmp_path, grasped=True):
    from control_msgs.action import GripperCommand
    from anyverse_robot_msgs.action import Grasp
    ctl = GripperControl.__new__(GripperControl)
    ctl.arm = 'left'
    ctl.transaction=MotionTransaction(tmp_path/'unresolved_gripper.json','/left_gripper/grasp')
    ctl.lock = threading.RLock()
    ctl.pending = ctl.handle = ctl.result_future = None
    ctl.terminal, ctl.stop_requested = True, False
    ctl.stop_futures, ctl.stop_error, ctl.operation_id = [], None, 0
    ctl.types = {'open': GripperCommand, 'grasp': Grasp}
    ctl.capabilities = lambda arm: dict(CAPS)
    ctl.feedback = {'width': .03, 'moving': False, 'grasped': grasped}
    ctl.state = lambda arm: dict(ctl.feedback)
    ctl.wait = lambda future, timeout, guard=lambda: None: (guard(), future.result(timeout=.01))[1]
    ctl.probe = lambda: {'open': True, 'grasp': True, 'stop': True}
    ctl.settled = lambda timeout=3., guard=lambda: None: (guard(), dict(ctl.feedback))[1]
    ctl.sent, ctl.cancels, ctl.stop_calls = [], [], []
    ctl.stop_request_type = lambda: object()
    ctl.stop_client = SimpleNamespace(service_is_ready=lambda: True,
        call_async=lambda request: (ctl.stop_calls.append(request), done(SimpleNamespace(success=True, message='stopped')))[1])
    result = SimpleNamespace(error_code=0, message='ok', grasped=grasped, reached_goal=True)
    ctl.result = result
    handle = SimpleNamespace(accepted=True, goal_id=SimpleNamespace(uuid=bytes(range(16))),
        get_result_async=lambda: done(SimpleNamespace(status=4, result=result)),
        cancel_goal_async=lambda: (ctl.cancels.append(True), done(None))[1])
    ctl.fake_handle = handle
    def send(request, goal_uuid=None):
        ctl.sent.append(request)
        if hasattr(request, 'command'):
            ctl.feedback.update(width=request.command.position, grasped=False)
        return done(handle)
    ctl.clients = {'open': SimpleNamespace(send_goal_async=send), 'grasp': SimpleNamespace(send_goal_async=send)}
    return ctl


@pytest.mark.parametrize('field,value', [('width_m', -.1), ('width_m', .10), ('width_m', math.nan),
                                        ('force_n', 5), ('force_n', 91), ('force_n', math.inf)])
def test_capability_bounds_reject_invalid_requests(field, value, tmp_path):
    args = dict(width_m=.09, force_n=15.)
    args[field] = value
    with pytest.raises(ValueError):
        checked_request(CAPS, 'open', **args)


def test_goal_message_contract_uses_si_and_explicit_force(tmp_path):
    ctl = control(tmp_path)
    result = ctl.execute('grasp', 0., 80., lambda: None)
    goal = ctl.sent[0]
    assert goal.width == 0 and goal.speed == .005 and goal.force_limit == 80
    assert math.isnan(goal.force_threshold_stop) and math.isnan(goal.epsilon_inner) and math.isnan(goal.epsilon_outer)
    assert result['grasped'] and ctl.terminal and ctl.pending is None
    ctl = control(tmp_path)
    ctl.execute('open', .09, 15., lambda: None)
    assert ctl.sent[0].command.position == .09 and ctl.sent[0].command.max_effort == 15


def test_open_cannot_be_used_for_uncontrolled_closing(tmp_path):
    ctl = control(tmp_path)
    with pytest.raises(ValueError, match='张开目标'):
        ctl.execute('open', .01, 15., lambda: None)
    assert not ctl.sent


def test_empty_closure_is_not_reported_as_grasp(tmp_path):
    ctl = control(tmp_path,grasped=False)
    assert not ctl.execute('grasp', 0., 15., lambda: None)['grasped']


def test_success_status_with_device_error_is_rejected(tmp_path):
    ctl = control(tmp_path)
    ctl.result.error_code, ctl.result.message = 1, 'device error'
    with pytest.raises(RuntimeError, match='device error'):
        ctl.execute('grasp', 0., 15., lambda: None)
    assert ctl.cancels and ctl.stop_calls and ctl.terminal


def test_stop_cancels_late_accepted_goal_and_confirms_terminal(tmp_path):
    ctl = control(tmp_path)
    pending = Future()
    ctl.pending, ctl.terminal = pending, False
    ctl.stop()
    assert not ctl.terminal and ctl.stop_calls
    pending.set_result(ctl.fake_handle)
    assert ctl.cancels
    ctl.wait_for_stop()
    assert ctl.terminal and ctl.pending is None and len(ctl.stop_calls) >= 2


def test_late_callback_cannot_touch_another_operation(tmp_path):
    ctl = control(tmp_path)
    pending = Future()
    ctl.pending, ctl.terminal = pending, False
    ctl.stop()
    ctl.operation_id += 1
    before = len(ctl.stop_calls)
    pending.set_result(ctl.fake_handle)
    assert not ctl.cancels and len(ctl.stop_calls) == before


def test_unknown_acceptance_keeps_goal_reference(tmp_path):
    ctl = control(tmp_path)
    pending = Future()
    ctl.pending, ctl.terminal = pending, False
    with pytest.raises(TimeoutError):
        ctl.wait_for_stop()
    assert ctl.pending is pending and not ctl.terminal


@pytest.mark.parametrize('reason', ['moving', 'stale'])
def test_stop_acknowledgement_does_not_replace_stopped_feedback(reason, tmp_path):
    ctl = control(tmp_path)
    ctl.pending, ctl.terminal = done(ctl.fake_handle), False
    def unsettled(*args, **kwargs):
        raise RuntimeError(reason)
    ctl.settled = unsettled
    ctl.stop()
    with pytest.raises(RuntimeError, match=reason):
        ctl.wait_for_stop()
    assert not ctl.terminal and ctl.pending is not None


def test_stop_service_failure_keeps_control_reference(tmp_path):
    ctl = control(tmp_path)
    ctl.pending, ctl.terminal = done(ctl.fake_handle), False
    ctl.stop_client.call_async = lambda request: done(SimpleNamespace(success=False, message='failure'))
    ctl.stop()
    with pytest.raises(RuntimeError, match='停止服务失败'):
        ctl.wait_for_stop()
    assert not ctl.terminal


def test_send_exception_retains_persistent_marker(tmp_path):
    ctl=control(tmp_path)
    def unknown(*a,**kw):raise RuntimeError("transport unknown")
    ctl.clients["grasp"].send_goal_async=unknown
    with pytest.raises(RuntimeError,match="unknown"):ctl.execute("grasp",0.,80.,lambda:None)
    assert ctl.transaction.path.exists()
    with pytest.raises(RuntimeError):ctl.execute("grasp",0.,80.,lambda:None)
