import numpy as np
from autocalib.vision.board import Board
from autocalib.planning.sampler import goals,visible
from autocalib.cli import load_config

def test_real_charuco_layout_35_markers_54_corners():
    c=load_config("config/robots/example_wrist.yaml",board="charuco");b=Board(c["board"],c["capture"])
    img=b.board.generateImage((1000,700),marginSize=30)
    ids,corners=b.detect(img)
    assert len(ids)==35 and set(ids)==set(range(35))
    assert len(b.board.getChessboardCorners())==54

def test_training_and_validation_banks_are_different():
    b=load_config("config/robots/example_wrist.yaml",board="charuco")["board"]
    a=np.eye(4);a[:3,3]=[-.1,-.07,.5]
    train=list(goals(a,b,"train",40));val=list(goals(a,b,"validation",40))
    assert not any(np.allclose(x,y) for x in train for y in val)
    cam={"k":[420,0,424,0,420,240,0,0,1],"d":[0,0,0,0,0],"width":848,"height":480}
    assert visible(a,cam,b)
    a[0,3]=2
    assert not visible(a,cam,b)
