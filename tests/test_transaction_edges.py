from pathlib import Path
import numpy as np
import pytest
from test_transactions import fake_flow,execute_targets,observation_agreement,LEFT_NAMES


def test_success_receipt_without_actual_arrival_stops(tmp_path):
    flow,plan,events=fake_flow(tmp_path)
    flow.robot.snapshot=lambda:{'positions':{n:.1 for n in LEFT_NAMES},'velocities':{n:0. for n in LEFT_NAMES}}
    with pytest.raises(RuntimeError,match='未到位'):
        execute_targets(flow,plan,lambda *_args,**_kwargs:None,tmp_path/'pending.json')
    assert events==['move'] and not flow.samples['train']

def test_reused_goal_uuid_is_rejected_and_latched(tmp_path):
    flow,plan,events=fake_flow(tmp_path)
    original=flow.move
    def reused(*args,**kwargs):
        original(*args,**kwargs)
        flow.robot.last_motion_receipt['goal_uuid']='reused'
    flow.move=reused
    with pytest.raises(RuntimeError,match='回执不属于'):
        execute_targets(flow,plan,lambda *_args,**_kwargs:None,tmp_path/'pending.json')
    assert events.count('move')==2 and len(flow.samples['train'])==1
    assert (tmp_path/'pending.json').exists()

@pytest.mark.parametrize('kind',['flip','scale','partial'])
def test_center_agreement_does_not_hide_wrong_corner_geometry(tmp_path,kind):
    flow,plan,events=fake_flow(tmp_path)
    obs=flow.mount_monitor.observation()['observation']
    pts=np.array(obs['points_px'])
    if kind=='flip':pts=pts[::-1]
    if kind=='scale':pts=(pts-pts.mean(axis=0))*2+pts.mean(axis=0)
    if kind=='partial':obs['corner_ids']=list(range(87))
    obs['points_px']=pts.tolist()
    with pytest.raises(RuntimeError):
        observation_agreement(np.array(obs['T_camera_board']),obs,plan['camera'])

def test_capture_failure_stops_before_next_move(tmp_path):
    flow,plan,events=fake_flow(tmp_path)
    def bad(split):raise ValueError('unstable burst')
    flow.capture=bad
    with pytest.raises(ValueError,match='unstable'):
        execute_targets(flow,plan,lambda *_args,**_kwargs:None,tmp_path/'pending.json')
    assert events==['move'] and not flow.samples['train']

def test_pending_write_failure_submits_nothing(tmp_path,monkeypatch):
    flow,plan,events=fake_flow(tmp_path)
    from chest_handeye import automation
    original=automation.write_json
    def fail(path,value):
        if Path(path).name=='pending.json':raise OSError('storage unavailable')
        return original(path,value)
    monkeypatch.setattr(automation,'write_json',fail)
    with pytest.raises(OSError):
        execute_targets(flow,plan,lambda *_args,**_kwargs:None,tmp_path/'pending.json')
    assert events==[]
