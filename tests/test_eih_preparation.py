from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from autocalib.calibration.modes import EyeInHand
from autocalib.cli import load_config
from autocalib.contracts import Snapshot
from autocalib.math3d import inverse
from autocalib.workflow import Workflow
from autocalib.storage import Session
from autocalib.report import solve_session


def preparation_fixture():
    f = Workflow.__new__(Workflow)
    f.cfg = load_config("config/robots/example_wrist.yaml", "left")
    f.arm, f.names, f.reference, f.tip = "left", ("q",), "reference", "tip"
    f.mode = EyeInHand()
    f.session = None
    f.lock = threading.RLock()
    f.guard = lambda: None
    f.detector = object()
    f.check_q = lambda *a, **kw: None
    state = Snapshot({"q": 0.}, 1., time.monotonic(), {"q": 0.})
    x = np.eye(4); x[:3, 3] = [.02, .01, .03]
    y = np.eye(4); y[:3, 3] = [-.1, -.07, .6]
    record = {"joints": {"q": 0.}, "T_reference_ee": np.eye(4),
              "camera": {"width": 848, "height": 480},
              "board": {"T_camera_board": inverse(x) @ y,
                        "image_corners": [[300,150],[500,150],[500,330],[300,330]]}}
    f.hw = SimpleNamespace(
        state=SimpleNamespace(snapshot=lambda: state),
        motion=SimpleNamespace(ready=lambda: state),
        model=SimpleNamespace(fk=lambda *args: x),
        camera=SimpleNamespace(frame=lambda: (_ for _ in ()).throw(AssertionError("manual must not need images"))),
        gripper=SimpleNamespace(gripper_state=lambda: {"width": .09, "moving": False, "grasped": False}))
    f.scene = SimpleNamespace(clear_board=lambda: None,
        attach_board=lambda *args: (_ for _ in ()).throw(AssertionError("no held board in EIH")))
    return f, record, x, y


def test_eih_prepare_works_with_empty_gripper_and_unconfirmed_tool_dimensions(monkeypatch):
    f, record, x, y = preparation_fixture()
    assert not f.cfg["tool"]["geometry_confirmed"]
    monkeypatch.setattr("autocalib.workflow.capture", lambda *a, **kw: (record, np.zeros((5,5,3), np.uint8)))
    f.prepare()
    assert np.allclose(f.mode.T_ee_camera, x)
    assert np.allclose(f.mode.T_reference_board, y)


def test_manual_initialization_does_not_require_visible_board_or_tool_dimensions():
    f, record, x, y = preparation_fixture()
    f.cfg["fixed_joints"]["left"] = []
    f.jog_key = None; f.jog_deadline = 0.
    f.jog()
    assert not f.mode.initialized
    assert f.state == "MANUAL"


def test_report_rejects_cross_mode_samples_before_redetecting(tmp_path):
    config = load_config("config/robots/example_wrist.yaml", "left")
    s = Session(tmp_path, "example_robot", "left", config, mode="eye_in_hand")
    s.save_sample("train", 1, {"mode": "eye_to_hand", "camera": {}, "frames": {},
                             "T_reference_ee": np.eye(4)}, np.zeros((10,10,3), np.uint8))
    with pytest.raises(ValueError, match="不同标定模式"):
        solve_session(s.path)


def test_paused_session_preflight_keeps_resume_state(monkeypatch):
    f, record, x, y = preparation_fixture()
    f.state = "PAUSED"
    f.scene.check = lambda *args: None
    f.hw.camera.frame = lambda: SimpleNamespace(image=None, intrinsics={})
    f.detector = SimpleNamespace(estimate=lambda *a: {"ids": list(range(35))})
    f.preflight()
    assert f.state == "PAUSED"


def test_existing_session_cannot_be_manually_reanchored():
    f, record, x, y = preparation_fixture()
    f.state = "MANUAL"
    f.session = object()
    for command in ("jog", "jog_hold"):
        with pytest.raises(ValueError, match="采集会话"):
            f.submit(command, key="w")
