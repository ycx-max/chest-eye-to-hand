import fcntl
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from chest_handeye.automation import execute,control_paths,ensure_not_latched

def test_explicit_execution_required_before_robot_calls(tmp_path):
    with pytest.raises(ValueError,match='--execute'):
        execute(SimpleNamespace(),{}, {},tmp_path,confirmed=False)

def test_control_lock_is_shared_across_workdirs(tmp_path,monkeypatch):
    import chest_handeye.automation as a
    source={'robot':{'hostname':'synthetic-lock-test','domain':0}}
    monkeypatch.setattr(a.tempfile,'gettempdir',lambda:str(tmp_path))
    lock,pending=control_paths(source)
    with lock.open('a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(RuntimeError,match='控制锁'):
            execute(SimpleNamespace(),source,{},tmp_path/'other-project',confirmed=True)

def test_new_plan_or_workdir_cannot_clear_unknown_action(tmp_path,monkeypatch):
    import chest_handeye.automation as a
    source={'robot':{'hostname':'synthetic-lock-test','domain':0}}
    monkeypatch.setattr(a.tempfile,'gettempdir',lambda:str(tmp_path))
    lock,pending=control_paths(source)
    pending.write_text(json.dumps({'session':'prior-run','requires_terminal_audit':True}))
    with pytest.raises(RuntimeError,match='终态'):
        ensure_not_latched(source)
    with pytest.raises(RuntimeError,match='终态'):
        execute(SimpleNamespace(),source,{'new_plan':True},tmp_path/'new-project',confirmed=True)
    assert pending.exists()
