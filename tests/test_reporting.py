import json
import numpy as np
from autocalib.calibration.validation import evaluate, attach_validation, validation_complete
from autocalib.report import write_report

def test_large_error_is_reported_not_accepted_or_rejected(tmp_path, capsys):
    result = {"mode":"eye_in_hand", "T_ee_camera":np.eye(4).tolist(),
              "T_reference_board":np.eye(4).tolist(), "held_out_consistency_passed":False,
              "acceptance_criteria":{"translation_rms_mm":2}}
    pose = np.eye(4); pose[0, 3] = .01
    samples = [{"T_reference_ee":pose, "board":{"T_camera_board":np.eye(4)}}] * 10
    stats = evaluate(samples, result, {"minimum_validation_samples":10,"translation_rms_mm":2,"rotation_rms_deg":.5})
    assert np.isclose(stats["translation_rms_mm"],10)
    assert stats["complete"] and stats["passed"] is None
    attach_validation(result, stats)
    assert result["calibration_complete"] and result["held_out_consistency_passed"] is None
    assert "translation_rms_mm" not in result["acceptance_criteria"]
    write_report(tmp_path,result)
    assert "10.000 mm" in capsys.readouterr().out
    report=(tmp_path/"results/report.html").read_text()
    assert "未通过" not in report and "不作精度验收" in report
    saved=json.loads((tmp_path/"results/handeye.json").read_text())
    assert saved["validation_policy"]=="report_only"
    assert saved["validation"]["translation_rms_mm"]==stats["translation_rms_mm"]

def test_incomplete_and_invalid_metrics_are_not_completion():
    assert not validation_complete(None)
    assert not validation_complete({"count":10,"translation_rms_mm":float("inf"),"rotation_rms_deg":0})
    result={"mode":"eye_in_hand","T_ee_camera":np.eye(4),"T_reference_board":np.eye(4)}
    stats=evaluate([],result)
    attach_validation(result,stats)
    assert stats["passed"] is None and not stats["complete"]
    assert not result["calibration_complete"]
    assert not validation_complete({"count":9,"translation_rms_mm":0,"rotation_rms_deg":0})
