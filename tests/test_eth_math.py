"""Independent eye-to-hand equations and held-out data, with no ROS."""
from copy import deepcopy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from autocalib.simulate import dataset
from autocalib.math3d import inverse
from autocalib.calibration.solver import compute
from autocalib.calibration.modes import create_mode
from autocalib.calibration.validation import evaluate

@pytest.fixture(scope="module")
def data():return dataset()
@pytest.fixture(scope="module")
def frozen(data):
    _,_,b,c=data
    return compute(b[:30],c[:30],[],[],mode="eye_to_hand")

def test_known_transforms(data,frozen):
    x,y,b,c=data
    np.testing.assert_allclose(frozen["T_reference_camera"],x,atol=1e-8)
    np.testing.assert_allclose(frozen["T_camera_reference"],inverse(x),atol=1e-8)
    np.testing.assert_allclose(frozen["T_ee_board"],y,atol=1e-8)
    assert "T_base_camera" not in frozen
    for a,o in zip(b,c):
        np.testing.assert_allclose(a@np.array(frozen["T_ee_board"]),
            np.array(frozen["T_reference_camera"])@o,atol=1e-8)

def test_target_and_prediction_round_trip(data,frozen):
    x,y,b,c=data;m=create_mode("eye_to_hand")
    with pytest.raises(ValueError):m.predict_board(b[0])
    m.initialize(b[0],x,c[0])
    for a,o in zip(b,c):
        np.testing.assert_allclose(m.predict_board(a),o,atol=1e-9)
        np.testing.assert_allclose(m.target_ee(o),a,atol=1e-9)
    assert m.camera_parent({"reference_frame":"head_pitch_link"})=="head_pitch_link"
    m.update(frozen)
    np.testing.assert_allclose(m.held_board_transform(),y,atol=1e-8)
    with pytest.raises(ValueError):m.update({**frozen,"mode":"eye_in_hand"})

def test_validation_cannot_select_or_change_fit(data,frozen):
    _,_,b,c=data;bad=[a.copy() for a in c[30:]]
    for a in bad:a[:3,3]+=[.02,-.01,.005]
    altered=compute(b[:30],c[:30],b[30:],bad,mode="eye_to_hand")
    assert altered["method"]==frozen["method"]
    assert altered["methods"]==frozen["methods"]
    assert altered["T_reference_camera"]==frozen["T_reference_camera"]
    assert altered["validation"]["translation_rms_mm"]>5

def test_independent_validation_count_and_no_mutation(data,frozen):
    _,_,b,c=data
    samples=[{"T_reference_ee":a.tolist(),"board":{"T_camera_board":o.tolist()}} for a,o in zip(b[30:],c[30:])]
    before=deepcopy(frozen);stats=evaluate(samples,frozen)
    assert stats["count"]==10 and stats["complete"] and stats["passed"] is None
    assert stats["translation_rms_mm"]<1e-5 and stats["rotation_rms_deg"]<1e-5
    assert not evaluate(samples[:9],frozen)["complete"]
    assert frozen==before

def test_unobservable_translation_and_single_axis(data):
    x,y,_,_=data
    for rotate in (False,True):
        b=[]
        for i in range(20):
            a=np.eye(4);a[:3,3]=[.3+i*.003,-.1,.6]
            a[:3,:3]=Rotation.from_euler("z",-35+70*i/19 if rotate else 0,degrees=True).as_matrix()
            b.append(a)
        with pytest.raises(ValueError):
            compute(b,[inverse(x)@a@y for a in b],[],[],mode="eye_to_hand")

def test_invalid_and_unpaired_inputs(data):
    _,_,b,c=data
    with pytest.raises(ValueError):compute(b[:29],c[:30],[],[],mode="eye_to_hand")
    with pytest.raises(ValueError):compute(b[:11],c[:11],[],[],mode="eye_to_hand")
    for group in ("b","c","val"):
        bb=[a.copy() for a in b[:30]];cc=[a.copy() for a in c[:30]];vv=[a.copy() for a in c[30:]]
        {"b":bb,"c":cc,"val":vv}[group][0][0,3]=np.nan
        with pytest.raises(ValueError):compute(bb,cc,b[30:],vv,mode="eye_to_hand")
