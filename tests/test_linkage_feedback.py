"""Exact feedback must override the manufacturer's linear URDF mimic fit."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from chest_handeye.model import Model

XML = """<robot name="linkage">
<link name="base"/><link name="width"/><link name="bar"/><link name="tip"/>
<joint name="opening" type="prismatic"><parent link="base"/><child link="width"/>
<axis xyz="1 0 0"/></joint>
<joint name="bar_angle" type="revolute"><parent link="base"/><child link="bar"/>
<axis xyz="0 0 1"/><mimic joint="opening" multiplier="2" offset="0.1"/></joint>
<joint name="finger_angle" type="revolute"><parent link="bar"/><child link="tip"/>
<origin xyz="0.1 0 0"/><axis xyz="0 0 1"/>
<mimic joint="opening" multiplier="-2" offset="-0.1"/></joint></robot>"""


def test_published_angles_override_fit_and_cancel_in_parallel_finger():
    pose = Model(XML).pose({'opening': .04, 'bar_angle': .4,
                           'finger_angle': -.4}, 'tip', 'base')
    np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(pose[:3, 3], [.1*np.cos(.4), .1*np.sin(.4), 0])


def test_absent_exact_feedback_retains_mimic_fallback():
    pose = Model(XML).pose({'opening': .04}, 'tip', 'base')
    np.testing.assert_allclose(pose[:3, 3], [.1*np.cos(.18), .1*np.sin(.18), 0])


def test_exact_sample_does_not_need_unrelated_mimic_source():
    pose = Model(XML).pose({'bar_angle': .4, 'finger_angle': -.4}, 'tip', 'base')
    np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-12)


@pytest.mark.parametrize('invalid', [float('nan'), float('inf')])
def test_invalid_explicit_sample_is_not_hidden_by_finite_mimic(invalid):
    with pytest.raises(ValueError, match='反馈无效'):
        Model(XML).pose({'opening': .04, 'bar_angle': invalid}, 'bar', 'base')
