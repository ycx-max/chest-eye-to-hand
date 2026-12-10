from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from chest_handeye.model import Scene


def scene():
    import fcl
    value = Scene.__new__(Scene)
    value.fcl, value.margin = fcl, .001
    value.local_bounds, value.world_bounds = {}, {}
    value.last_check = {'broadphase_skipped': 0, 'narrowphase_checks': 0}
    return value


def test_rotated_bounds_contain_every_local_box_corner():
    value = scene()
    rng = np.random.default_rng(582)
    for _ in range(50):
        center, half = rng.normal(size=3), rng.uniform(.001, 2, 3)
        obj = value.fcl.CollisionObject(value.fcl.Box(*(2 * half)))
        value.local_bounds[id(obj)] = (center, half)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        transform[:3, 3] = rng.normal(size=3)
        value.place(obj, transform)
        corners = np.array(list(product((-1, 1), repeat=3))) * half + center
        world = corners @ transform[:3, :3].T + transform[:3, 3]
        low, high = value.world_bounds[id(obj)]
        assert np.all(world >= low - 1e-12) and np.all(world <= high + 1e-12)


@pytest.mark.parametrize('gap', [-.005, 0., .0005, .001, .002, .1])
def test_broadphase_agrees_with_exact_collision_and_clearance(gap):
    value = scene()
    a = value.fcl.CollisionObject(value.fcl.Box(.1, .1, .1))
    b = value.fcl.CollisionObject(value.fcl.Box(.1, .1, .1))
    for obj in (a, b):value.local_bounds[id(obj)] = (np.zeros(3), np.full(3, .05))
    first, second = np.eye(4), np.eye(4)
    second[0, 3] = .1 + gap
    value.place(a, first);value.place(b, second)
    collision = value.fcl.collide(a, b, value.fcl.CollisionRequest(), value.fcl.CollisionResult()) > 0
    distance = value.fcl.distance(a, b, value.fcl.DistanceRequest(), value.fcl.DistanceResult())
    if collision or distance < value.margin:
        with pytest.raises(ValueError):value.clear(a, b, 'synthetic')
    else:
        value.clear(a, b, 'synthetic')
    if gap < value.margin:
        assert value.last_check['narrowphase_checks'] == 1


def test_random_rotated_pairs_match_full_narrowphase():
    value = scene()
    rng = np.random.default_rng(590)
    for _ in range(100):
        objects=[]
        for __ in range(2):
            size = rng.uniform(.01, .3, 3)
            obj = value.fcl.CollisionObject(value.fcl.Box(*size))
            value.local_bounds[id(obj)] = (np.zeros(3), size / 2)
            transform=np.eye(4)
            transform[:3,:3]=Rotation.random(random_state=rng).as_matrix()
            transform[:3,3]=rng.uniform(-.15,.15,3)
            value.place(obj,transform);objects.append(obj)
        a,b=objects
        collision=value.fcl.collide(a,b,value.fcl.CollisionRequest(),value.fcl.CollisionResult())>0
        distance=value.fcl.distance(a,b,value.fcl.DistanceRequest(),value.fcl.DistanceResult())
        if collision or distance<value.margin:
            with pytest.raises(ValueError):value.clear(a,b,'rotated')
        else:value.clear(a,b,'rotated')


def test_invalid_bounding_geometry_is_not_silently_skipped():
    value = scene()
    obj = value.fcl.CollisionObject(value.fcl.Box(.1, .1, .1))
    value.local_bounds[id(obj)] = (np.array([np.nan, 0., 0.]), np.full(3, .05))
    with pytest.raises(ValueError, match='包围盒无效'):
        value.place(obj, np.eye(4))


def test_box_orientation_changes_actual_collision_and_broadphase_bounds():
    value = scene()
    local, box = value.boxes([{'center_m': [0., 0., 0.],
                              'size_m': [.2, .02, .02],
                              'rpy_rad': [0., 0., np.pi / 2]}])[0]
    other_local, obstacle = value.boxes([{'center_m': [0., .09, 0.],
                                        'size_m': [.02, .02, .02]}])[0]
    value.place(box, local)
    value.place(obstacle, other_local)
    with pytest.raises(ValueError, match='预测碰撞'):
        value.clear(box, obstacle, 'rotated held tool')
    low, high = value.world_bounds[id(box)]
    np.testing.assert_allclose(low, [-.01, -.1, -.01], atol=1e-12)
    np.testing.assert_allclose(high, [.01, .1, .01], atol=1e-12)
    value.place(box, np.eye(4))
    value.clear(box, obstacle, 'same box without rotation')


@pytest.mark.parametrize('rpy', [[0, 0], [0, 0, float('nan')], [0, 0, float('inf')]])
def test_invalid_box_orientation_is_rejected(rpy):
    with pytest.raises(ValueError, match='旋转无效'):
        scene().boxes([{'center_m': [0, 0, 0], 'size_m': [.1, .1, .1],
                       'rpy_rad': rpy}])
