import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from chest_handeye.automation import execute_targets,observation_agreement
from chest_handeye.config import LEFT_NAMES
from chest_handeye.geometry import make_transform
from chest_handeye.recipe import project

def fake_flow(tmp_path,fail=None):
    camera={'width':848,'height':480,'k':[500.,0.,424.,0.,500.,240.,0.,0.,1.],'d':[0.]*5}
    C=make_transform(np.eye(3),[0,0,.5])
    scene=SimpleNamespace(pose=lambda *args:C)
    robot=SimpleNamespace(last_motion_receipt=None,model=scene,snapshot=lambda:{'positions':{n:0. for n in LEFT_NAMES},'velocities':{n:0. for n in LEFT_NAMES}})
    events=[];samples={'train':[],'validation':[]}
    flow=SimpleNamespace(robot=robot,session=tmp_path,result=None,samples=samples,tip='left_arm_ee',reference='waist_yaw_link',
        mount_monitor=SimpleNamespace(observation=lambda:{'observation':{'T_camera_board':C.tolist(),'points_px':project(C,camera).tolist(),'corner_ids':list(range(88))}}),
        guard=lambda:None,validate=lambda:events.append('validate'))
    def move(goal,settle_seconds):
        events.append('move')
        if fail=='unknown':raise TimeoutError('unknown outcome')
        robot.last_motion_receipt={'accepted':True,'terminal_known':True,'goal_uuid':'fake-'+str(events.count('move')),'status':4,'error_code':0,'arm':'left','goal':list(goal),'requested_at':time.time()}
        if fail=='aborted':
            robot.last_motion_receipt.update(status=6,error_code=-1)
            raise RuntimeError('aborted')
    def capture(split):
        assert flow.result is None if split=='train' else flow.result is not None
        samples[split].append({'index':len(samples[split])+1,'joints':{},'T_reference_ee':C.tolist(),'image':'synthetic.png'})
        events.append('capture_'+split)
    def solve():
        assert len(samples['train'])==30 and len(samples['validation'])==0
        assert all('recipe_target_id' in s for s in samples['train'])
        flow.result={'frozen':copy.deepcopy(samples['train'])};events.append('freeze')
    flow.move=move;flow.capture=capture;flow.solve=solve
    plan={'camera':camera,'T_reference_camera_planning':np.eye(4).tolist(),'T_ee_board_planning':np.eye(4).tolist(),
          'targets':[{'id':i+1,'split':'train' if i<30 else 'validation','waypoints':[[0.]*7],
                      'rotation_vector_deg':[0.]*3,'center_offset_camera_m':[0.]*3} for i in range(40)]}
    return flow,plan,events

def test_full_40_transaction_order_and_training_freeze(tmp_path):
    flow,plan,events=fake_flow(tmp_path)
    pending=tmp_path/'pending.json'
    execute_targets(flow,plan,lambda *_args,**_kwargs:None,pending)
    assert events.count('move')==40
    assert events.count('capture_train')==30 and events.count('capture_validation')==10
    assert events.index('freeze')>max(i for i,x in enumerate(events) if x=='capture_train')
    assert events.index('freeze')<events.index('capture_validation')
    assert flow.result['frozen']==flow.samples['train']
    assert not pending.exists()
    receipts=json.loads((tmp_path/'motion_receipts.json').read_text())
    assert len(receipts)==40 and all(r['terminal_known'] and r['succeeded'] for r in receipts)

@pytest.mark.parametrize('failure',['unknown','aborted'])
def test_failure_never_advances_or_captures(tmp_path,failure):
    flow,plan,events=fake_flow(tmp_path,failure);pending=tmp_path/'pending.json'
    with pytest.raises(Exception):execute_targets(flow,plan,lambda *_args,**_kwargs:None,pending)
    assert events==['move']
    assert pending.exists()==(failure=='unknown')
    rows=json.loads((tmp_path/'motion_receipts.json').read_text())
    assert len(rows)==1 and rows[0]['terminal_known']==(failure=='aborted')

def test_missing_receipt_is_not_treated_as_success(tmp_path):
    flow,plan,events=fake_flow(tmp_path)
    flow.move=lambda *_args,**_kwargs:None
    with pytest.raises(RuntimeError,match='回执'):
        execute_targets(flow,plan,lambda *_args,**_kwargs:None,tmp_path/'pending.json')
    assert not flow.samples['train'] and (tmp_path/'pending.json').exists()
