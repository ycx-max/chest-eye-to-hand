"""Physical-origin regression tests for the DFOptix 12x9 checkerboard."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autocalib.vision.checkerboard import Checkerboard as Board
from autocalib.vision.checkerboard import Checkerboard
def rotation_angle_deg(r):return np.degrees(Rotation.from_matrix(r).magnitude())

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {'type': 'checkerboard', 'columns': 12, 'rows': 9, 'square_m': .01,
          'min_corners': 88, 'max_rms_px': 1., 'min_square_px': 6}


def scene(roll=0, fx=800., z=.45):
    board = Board(CONFIG)
    square_px = 80
    rows, columns = np.indices((9 * square_px, 12 * square_px))
    pattern = np.where(((rows // square_px + columns // square_px) % 2) == 0, 0, 255).astype('uint8')
    rotation = Rotation.from_euler('z', roll, degrees=True).as_matrix() @ Rotation.from_euler('xy', [.32, -.25]).as_matrix()
    translation = np.array([0, 0, z]) - rotation @ np.array([.05, .035, 0])
    camera = np.array([[fx, 0, 480.], [0, fx, 360.], [0, 0, 1]])
    rvec = cv2.Rodrigues(rotation)[0]
    outline = np.array([[-.01, -.01, 0], [.11, -.01, 0], [.11, .08, 0], [-.01, .08, 0]], float)
    pixels = cv2.projectPoints(outline, rvec, translation, camera, np.zeros(5))[0].reshape(-1, 2)
    source = np.array([[-.5, -.5], [959.5, -.5], [959.5, 719.5], [-.5, 719.5]], np.float32)
    warp = cv2.getPerspectiveTransform(source, (pixels * 2).astype(np.float32))
    high = cv2.warpPerspective(pattern, warp, (1920, 1440), borderValue=255)
    image = cv2.resize(high, (960, 720), interpolation=cv2.INTER_AREA)
    corners = cv2.projectPoints(board.objects, rvec, translation, camera, np.zeros(5))[0].reshape(-1, 2)
    intrinsics = {'width': 960, 'height': 720, 'k': camera.ravel().tolist(), 'd': [0.] * 5}
    return board, image, intrinsics, corners, rotation, translation


@pytest.mark.parametrize('flip_rows,flip_cols', [(False, False), (True, False), (False, True), (True, True)])
def test_corner_permutations_preserve_physical_origin(flip_rows, flip_cols):
    board, image, _, truth, _, _ = scene(37)
    grid = truth.reshape(8, 11, 2)
    if flip_rows:
        grid = grid[::-1]
    if flip_cols:
        grid = grid[:, ::-1]
    pixels, evidence, _ = board.canonicalize(image, grid)
    assert np.allclose(pixels, truth)
    assert evidence['cell_agreement'] > .99


@pytest.mark.parametrize('roll', [0, 90, 180, 270, 37])
def test_pose_and_origin_under_in_plane_rotation(roll):
    board, image, intrinsics, _, rotation, translation = scene(roll)
    observation = board.estimate(image, intrinsics)
    pose = np.asarray(observation['T_camera_board'])
    assert observation['corner_count'] == 88
    assert np.linalg.norm(pose[:3, 3] - translation) < .002
    assert rotation_angle_deg(pose[:3, :3].T @ rotation) < .6


def test_lower_resolution_and_mild_blur():
    board, image, intrinsics, _, rotation, translation = scene(28, fx=426., z=.42)
    image = cv2.GaussianBlur(image, (3, 3), .5)
    observation = board.estimate(image, intrinsics)
    pose = np.asarray(observation['T_camera_board'])
    assert np.linalg.norm(pose[:3, 3] - translation) < .003
    assert rotation_angle_deg(pose[:3, :3].T @ rotation) < 1.


def test_low_contrast_does_not_guess_origin():
    board, image, _, truth, _, _ = scene()
    with pytest.raises(ValueError, match='对比不足'):
        board.canonicalize((120 + image.astype(float) * .05).astype('uint8'), truth)


def test_occluded_grid_rejected():
    board, image, intrinsics, truth, _, _ = scene()
    point = np.rint(truth[35]).astype(int)
    cv2.rectangle(image, tuple(point - 24), tuple(point + 24), 127, -1)
    with pytest.raises(ValueError):
        board.estimate(image, intrinsics)


def test_larger_checkerboard_cannot_supply_sub_grid():
    board, image, _, truth, _, _ = scene()
    _, _, homography = board.canonicalize(image, truth)
    # Paint extra dark squares where the expected top white surround should be.
    for column in range(0, 12, 2):
        polygon = board._project([[column-1, -2], [column, -2],
                                  [column, -1], [column-1, -1]], homography)
        cv2.fillConvexPoly(image, np.rint(polygon).astype(np.int32), 0)
    with pytest.raises(ValueError, match='边界'):
        board.canonicalize(image, truth)


def test_two_same_boards_rejected():
    board, image, intrinsics, _, _, _ = scene()
    double = np.concatenate((image, image), axis=1)
    with pytest.raises(ValueError, match='多块'):
        board.estimate(double, {**intrinsics, 'width': double.shape[1]})


def test_same_parity_requires_coded_direction():
    with pytest.raises(ValueError, match='奇数'):
        Board({**CONFIG, 'rows': 10})



def test_roi_fallback_restores_full_pixel_coordinates(monkeypatch):
    board,image,camera,truth,rotation,translation=scene(37)
    first=board.estimate(image,camera)
    find=board._find;calls=[]
    def miss_once(gray):
        calls.append(gray.shape)
        return (False,None) if len(calls)==1 else find(gray)
    monkeypatch.setattr(board,'_find_rectified',lambda *a:(False,None))
    monkeypatch.setattr(board,'_find',miss_once)
    obs=board.estimate(image,camera)
    assert calls[0]==calls[-1]==image.shape
    assert calls[1][0]<image.shape[0] and calls[1][1]<image.shape[1]
    assert np.max(np.linalg.norm(np.asarray(obs['points_px'])-truth,axis=1))<.6
    assert np.linalg.norm(np.asarray(obs['T_camera_board'])[:3,3]-translation)<.002


def test_roi_fallback_still_rejects_second_board_outside_crop(monkeypatch):
    board,image,camera,_,_,_=scene()
    board.estimate(image,camera)
    double=np.concatenate((image,image),axis=1)
    find=board._find;calls=[]
    def miss_once(gray):
        calls.append(gray.shape)
        return (False,None) if len(calls)==1 else find(gray)
    monkeypatch.setattr(board,'_find_rectified',lambda *a:(False,None))
    monkeypatch.setattr(board,'_find',miss_once)
    with pytest.raises(ValueError,match='多块'):
        board.estimate(double,{**camera,'width':double.shape[1]})


def test_rectified_search_measures_current_frame_not_hint():
    board,image,camera,truth,_,_=scene(37)
    board._last_points=truth.copy()
    shifted=cv2.warpAffine(image,np.float32([[1,0,8],[0,1,-4]]),(image.shape[1],image.shape[0]),borderValue=255)
    obs=board.estimate(shifted,camera)
    assert obs['search_method']=='rectified_current_frame'
    assert np.max(np.linalg.norm(np.array(obs['points_px'])-(truth+[8,-4]),axis=1))<.7


def test_rectified_hint_cannot_create_corners_in_missing_board():
    board,image,camera,truth,_,_=scene(37)
    board._last_points=truth.copy()
    with pytest.raises(ValueError):board.estimate(np.full_like(image,255),camera)


def test_rectified_search_still_checks_full_image_for_second_board():
    board,image,camera,truth,_,_=scene(37)
    board._last_points=truth.copy()
    double=np.concatenate((image,image),axis=1)
    with pytest.raises(ValueError,match='多块'):
        board.estimate(double,{**camera,'width':double.shape[1]})


def test_tracking_requires_verified_hint_and_cannot_accept_missing_board():
    board,image,camera,truth,_,_=scene(37)
    with pytest.raises(ValueError,match='缺少'):board.estimate_tracking(image,camera)
    board._last_points=truth.copy()
    obs=board.estimate_tracking(image,camera)
    assert obs['purpose']=='monitor_only' and obs['corner_count']==88
    with pytest.raises(ValueError):board.estimate_tracking(np.full_like(image,255),camera)


def test_adapter_physical_outline_and_preview_no_detection(monkeypatch):
    from autocalib.cli import load_config
    from autocalib.vision.board import Board as Adapter
    from autocalib.vision.geometry import board_outline
    cfg=load_config("config/robots/example_head.yaml","right")
    outline=board_outline(cfg["board"])
    np.testing.assert_allclose(outline,[[-.025,-.04,0],[.125,-.04,0],[.125,.11,0],[-.025,.11,0]])
    adapter=Adapter(cfg["board"],cfg["capture"])
    def fail(*a):raise AssertionError("preview must not detect")
    monkeypatch.setattr(adapter.core,"estimate",fail)
    image=np.zeros((30,40,3),np.uint8)
    out,ids=adapter.annotate(image)
    assert out.shape==image.shape and ids==[]
