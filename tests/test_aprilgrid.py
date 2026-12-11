"""AprilGrid image/metric regressions, independent of ROS and physical robot motion."""
from copy import deepcopy
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autocalib.cli import load_config
from autocalib.vision.board import Board
from autocalib.vision.geometry import board_size, board_outline
from autocalib.planning.sampler import goals, visible
from autocalib.calibration.capture import start_roi
from autocalib.math3d import distance


def config():
    return load_config("config/robots/example_wrist.yaml", board="aprilgrid")


def render_kalibr_grid():
    # Independent renderer: bottom-left ID0, printed code rotated 180°, two-bit border.
    marker, gap, margin = 100, 30, 60
    length = 6*marker+5*gap
    image = np.full((length+2*margin,length+2*margin),255,np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for row in range(6):
        for col in range(6):
            x = margin+col*(marker+gap)
            y = margin+(5-row)*(marker+gap)
            code = cv2.aruco.generateImageMarker(dictionary,row*6+col,marker,borderBits=2)
            image[y:y+marker,x:x+marker] = np.rot90(code,2)
            for dx,dy in ((-gap,-gap),(marker,-gap),(marker,marker),(-gap,marker)):
                image[y+dy:y+dy+gap,x+dx:x+dx+gap] = 0
    return image


def projected_grid():
    image = render_kalibr_grid()
    camera = {"k":[600.,0,424.,0,600.,240.,0,0,1.], "d":[0.,0,0,0,0], "width":848,"height":480}
    r = Rotation.from_euler("xyz",[np.pi+.18,.14,.06]).as_matrix()
    pose = np.eye(4);pose[:3,:3] = r
    pose[:3,3] = np.array([0.,0.,.85])-r@np.array([.4125/2,.4125/2,0.])
    objects = np.array([[0,0,0],[.4125,0,0],[.4125,.4125,0],[0,.4125,0]],float)
    target = cv2.projectPoints(objects,cv2.Rodrigues(r)[0],pose[:3,3],
        np.array(camera["k"]).reshape(3,3),np.zeros(5))[0].reshape(4,2)
    source = np.array([[59.5,809.5],[809.5,809.5],[809.5,59.5],[59.5,59.5]],np.float32)
    homography = cv2.getPerspectiveTransform(source,target.astype(np.float32))
    rendered = cv2.warpPerspective(image,homography,(848,480),borderValue=255)
    return rendered,camera,pose


def test_55mm_grid_has_36_ids_and_correct_kalibr_corners():
    c=config();b=Board(c["board"],c["capture"])
    ids,corners=b.detect(render_kalibr_grid())
    assert set(ids)==set(range(36))
    assert np.allclose(board_size(c["board"]),[.4125,.4125])
    # Decoder starts at physical bottom-right for this printed orientation.
    assert np.allclose(b.target.objects[0],[[.055,0,0],[0,0,0],[0,.055,0],[.055,.055,0]])
    assert np.allclose(b.target.objects[35][0],[.4125,.3575,0])
    assert np.allclose(board_outline(c["board"])[0],[-.0165,-.0165,0])
    assert np.allclose(board_outline(c["board"])[2],[.429,.429,0])


def test_aprilgrid_pose_matches_independent_projection():
    c=config();b=Board(c["board"],c["capture"])
    image,camera,truth=projected_grid()
    estimate=b.estimate(image,camera)
    translation,angle=distance(np.array(estimate["T_camera_board"]),truth)
    assert translation<.0015 and angle<.5
    assert estimate["family"]=="aprilgrid"
    assert len(estimate["ids"])>=30
    assert len(estimate["corner_ids"])==4*len(estimate["ids"])
    assert len(estimate["object_corners"])==len(estimate["image_corners"])
    assert "charuco_ids" not in estimate
    assert estimate["reprojection_rms_px"]<.5
    assert estimate["max_corner_error_px"]<2.5
    assert start_roi(estimate,camera,[.18,.12,.82,.88])
    assert visible(truth,camera,c["board"])


def test_wrong_tag_orientation_is_not_accepted_as_a_good_pose():
    c=config();c["board"]["marker_rotation_degrees"]=0
    image,camera,_=projected_grid()
    with pytest.raises(ValueError):
        Board(c["board"],c["capture"]).estimate(image,camera)


def test_aprilgrid_upsampling_does_not_bypass_original_pixel_limit():
    c=config();c["capture"]["min_tag_edge_pixels"]=60
    image,camera,_=projected_grid()
    with pytest.raises(ValueError,match="原图边长至少 60"):
        Board(c["board"],c["capture"]).estimate(image,camera)


def test_partial_grid_retains_metric_pose():
    c=config()
    image,camera,truth=projected_grid()
    image[:210,:]=255
    estimate=Board(c["board"],c["capture"]).estimate(image,camera)
    assert 8<=len(estimate["ids"])<36
    translation,angle=distance(np.array(estimate["T_camera_board"]),truth)
    assert translation<.003 and angle<1.


def test_wrong_dictionary_error_does_not_claim_board_is_too_small():
    c=load_config("config/robots/example_wrist.yaml",board="charuco")
    with pytest.raises(ValueError,match="未识别到与当前板型匹配"):
        Board(c["board"],c["capture"]).estimate(render_kalibr_grid(),{})


@pytest.mark.parametrize("key,value",[
    ("marker_length_m",0),("marker_length_m",None),("marker_length_m",float("nan")),
    ("marker_separation_m",-.01),("marker_separation_m",float("inf")),
    ("marker_rotation_degrees",45),("first_marker_id",580),("cols",6.5),
])
def test_invalid_aprilgrid_config_rejected(key,value):
    c=config();c["board"][key]=value
    with pytest.raises(ValueError):Board(c["board"],c["capture"])


@pytest.mark.parametrize("arm",["left","right"])
def test_board_selection_preserves_correct_wrist_camera(arm):
    default=load_config("config/robots/example_wrist.yaml",arm)
    old=load_config("config/robots/example_wrist.yaml",arm,board="charuco")
    assert default["board"]["family"]=="aprilgrid" and old["board"]["family"]=="charuco"
    assert default["camera"]["frame"]==old["camera"]["frame"]==arm+"_wrist_camera_color_optical_frame"


def test_sampler_rotates_about_full_aprilgrid_center():
    c=config();_,camera,anchor=projected_grid()
    center=np.array([.20625,.20625,0.])
    center_cam=anchor[:3,:3]@center+anchor[:3,3]
    for pose in goals(anchor,c["board"],count=40):
        assert np.max(np.abs(pose[:3,:3]@center+pose[:3,3]-center_cam))<=.020001
    far=anchor.copy();far[0,3]+=2
    assert not visible(far,camera,c["board"])


def test_initial_roi_uses_full_outline_even_with_partial_detection():
    board={"image_corners":[[400,200],[450,250]],"outline_image_corners":[[0,0],[800,0],[800,450],[0,450]]}
    camera={"width":848,"height":480}
    assert not start_roi(board,camera,[.18,.12,.82,.88])
