import hashlib
from pathlib import Path
import pytest
from autocalib.storage import Session
from autocalib.report import write_report
from autocalib.result_paths import centralize_results
from test_operator_web import catalog


def test_new_session_report_and_freeze_share_central_directory(tmp_path):
    root = tmp_path / "sessions"
    session = Session(root, "robot", "right", {}, mode="eye_to_hand")
    central = tmp_path / "results" / session.path.name
    assert (session.path / "results").is_symlink()
    frozen = session.path / "results/frozen_training.json"
    frozen.write_bytes(b'{"frozen": true}')
    write_report(session.path, {"mode": "eye_to_hand", "calibration_complete": False})
    assert (central / "handeye.yaml").is_file()
    assert (central / "report.html").is_file()
    assert (central / "frozen_training.json").read_bytes() == frozen.read_bytes()
    assert (session.path / "results/handeye.yaml").resolve() == central / "handeye.yaml"
    another = Session(root, "robot", "left", {}, mode="eye_to_hand")
    assert another.path.name != session.path.name
    assert (central / "handeye.yaml").is_file()


def test_migrate_preserves_bytes_and_web_download(tmp_path):
    root = tmp_path / "sessions"
    c, folder, identity, result = catalog(root)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/"results").iterdir()}
    expected_yaml = (folder/"results/handeye.yaml").read_bytes()
    central = centralize_results(folder, root)
    assert central == tmp_path/"results"/identity
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in central.iterdir()} == before
    assert c.read(identity)[1] == expected_yaml
    assert c.list()[0]["id"] == identity
    assert centralize_results(folder, root) == central


@pytest.mark.parametrize("bad", ["other_session", "individual_file", "central_root"])
def test_central_result_links_cannot_escape_expected_directory(tmp_path, bad):
    root = tmp_path/"sessions"
    c, folder, identity, result = catalog(root)
    central = centralize_results(folder, root)
    if bad == "other_session":
        (folder/"results").unlink()
        other = tmp_path/"results"/"20261211_000000_1"
        central.rename(other)
        (folder/"results").symlink_to(other, target_is_directory=True)
    elif bad == "individual_file":
        target = tmp_path/"foreign.yaml"
        (central/"handeye.yaml").rename(target)
        (central/"handeye.yaml").symlink_to(target)
    else:
        moved = tmp_path/"foreign_results"
        (tmp_path/"results").rename(moved)
        (tmp_path/"results").symlink_to(moved, target_is_directory=True)
    assert c.list() == []
    with pytest.raises(ValueError):
        c.read(identity)


def test_migration_never_overwrites_existing_result(tmp_path):
    root = tmp_path/"sessions"
    c, folder, identity, result = catalog(root)
    target = tmp_path/"results"/identity
    target.mkdir(parents=True)
    (target/"handeye.yaml").write_text("keep")
    original = (folder/"results/handeye.yaml").read_bytes()
    with pytest.raises(FileExistsError):
        centralize_results(folder, root)
    assert (target/"handeye.yaml").read_text() == "keep"
    assert (folder/"results/handeye.yaml").read_bytes() == original


def test_nonstandard_scratch_root_stays_isolated(tmp_path):
    root = tmp_path/"scratch"
    session = Session(root, "robot", "right", {}, mode="eye_to_hand")
    write_report(session.path, {"mode":"eye_to_hand"})
    assert (session.path/"results/handeye.yaml").is_file()
    assert not (tmp_path/"results").exists()
