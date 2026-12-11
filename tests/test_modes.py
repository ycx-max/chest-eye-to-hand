import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autocalib.math3d import inverse, transform, distance
from autocalib.calibration.modes import EyeInHand, create_mode
from autocalib.calibration.solver import compute
from autocalib.calibration.validation import evaluate
from autocalib.cli import load_config
from autocalib.factory import create

def eih_dataset(seed=71):
    rng = np.random.default_rng(seed)
    x = transform(Rotation.from_euler("xyz", [.15, -.2, .25]).as_matrix(), [.035, -.045, .015])
    y = transform(Rotation.from_euler("xyz", [.1, .2, -.2]).as_matrix(), [.55, .1, .35])
    poses = [transform(Rotation.from_rotvec(rng.normal(0, .4, 3)).as_matrix(),
                       rng.uniform([.2,-.1,.1], [.4,.2,.3])) for _ in range(40)]
    boards = [inverse(b @ x) @ y for b in poses]
    return x, y, poses, boards

@pytest.mark.parametrize("seed", [71, 72])
def test_eih_recovers_camera_to_end_effector_and_fixed_board(seed):
    x, y, poses, boards = eih_dataset(seed)
    result = compute(poses[:30], boards[:30], [], [], mode="eye_in_hand")
    assert result["mode"] == "eye_in_hand"
    assert "T_reference_camera" not in result and "T_base_camera" not in result
    assert distance(np.array(result["T_ee_camera"]), x)[0] < 1e-9
    assert distance(np.array(result["T_ee_camera"]), x)[1] < 1e-5
    assert np.allclose(np.array(result["T_camera_ee"]) @ x, np.eye(4), atol=1e-8)
    assert distance(np.array(result["T_reference_board"]), y)[0] < 1e-9
    samples = [{"T_reference_ee": b, "board": {"T_camera_board": c}} for b,c in zip(poses[30:],boards[30:])]
    frozen = json.dumps(result)
    assert evaluate(samples,result)["translation_rms_mm"] < 1e-6
    samples[0]["board"]["T_camera_board"] = boards[30].copy()
    samples[0]["board"]["T_camera_board"][0,3] += .04
    assert evaluate(samples,result)["translation_rms_mm"] > 2
    assert evaluate(samples,result)["complete"]
    assert evaluate(samples,result)["passed"] is None
    assert json.dumps(result) == frozen

def test_eih_target_prediction_is_inverse_pair_not_eth_formula():
    x,y,poses,boards = eih_dataset()
    mode = EyeInHand()
    mode.initialize(poses[0], poses[0] @ x, boards[0])
    assert np.allclose(mode.T_ee_camera, x)
    assert np.allclose(mode.T_reference_board, y)
    for b,c in zip(poses,boards):
        assert np.allclose(mode.predict_board(b), c)
        assert np.allclose(mode.target_ee(c), b)
    before = mode.T_ee_camera.copy()
    with pytest.raises(ValueError,match="模式"):
        mode.update({"mode":"eye_to_hand"})
    assert np.array_equal(mode.T_ee_camera,before)

@pytest.mark.parametrize("arm",["left","right"])
def test_arm_selects_own_wrist_camera_and_ee(arm):
    c=load_config("config/robots/example_wrist.yaml",arm)
    assert c["selected_arm"]==arm
    assert c["calibration"]["mode"]=="eye_in_hand"
    assert c["camera"]["image_topic"]==f"/{arm}_wrist_camera/color/image_raw"
    assert c["camera"]["frame"]==f"{arm}_wrist_camera_color_optical_frame"
    assert EyeInHand().camera_parent(c["arms"][arm])==f"{arm}_arm_ee"
    with pytest.raises(ValueError,match="不一致"):
        create(c,"right" if arm=="left" else "left")

def test_eth_mode_resolves_head_camera_and_right_arm():
    c=load_config("config/robots/example_head.yaml","right","eye_to_hand")
    assert c["camera"]["frame"]=="head_camera_color_optical_frame"
    assert c["arms"]["right"]["reference_frame"]=="head_pitch_link"
    assert c["calibration"]["mode"]=="eye_to_hand"

def test_bad_observation_count_and_transform_are_rejected():
    x,y,p,c=eih_dataset()
    with pytest.raises(ValueError,match="数量"):
        compute(p[:30],c[:29],[],[])
    p[0]=p[0].copy();p[0][0,0]=9
    with pytest.raises(ValueError,match="无效"):
        compute(p[:30],c[:30],[],[])
