import copy,unittest
import numpy as np
from chest_handeye.stable_capture import POLICY,UnstableBurst,joint_evidence,image_evidence
from chest_handeye.planner import moderate_anchor
from chest_handeye.geometry import make_transform
from scipy.spatial.transform import Rotation

class StableCaptureTests(unittest.TestCase):
    def rows(self):
        return [{'monotonic':t,'stamp':100+t,'positions':{'j':0.},'velocities':{'j':0.}} for t in np.linspace(0,2,81)]
    def test_continuous_window_accepts_stationary(self):
        self.assertGreater(joint_evidence(self.rows(),['j'],POLICY,1.5)['duration_seconds'],1.5)
    def test_returning_to_start_does_not_hide_movement(self):
        rows=self.rows();rows[20]['positions']['j']=.0006
        with self.assertRaises(UnstableBurst):joint_evidence(rows,['j'],POLICY,1.5)
    def test_early_speed_and_feedback_gap_not_forgotten(self):
        rows=self.rows();rows[5]['velocities']['j']=.004
        with self.assertRaises(UnstableBurst):joint_evidence(rows,['j'],POLICY,1.5)
        rows=self.rows();del rows[10:20]
        with self.assertRaises(UnstableBurst):joint_evidence(rows,['j'],POLICY,1.5)
    def test_nonadvancing_feedback_rejected(self):
        rows=self.rows()
        for r in rows:r['stamp']=100
        with self.assertRaises(UnstableBurst):joint_evidence(rows,['j'],POLICY,1.5)
    def frames(self):
        points=np.array([[x*12.,y*12.] for y in range(8) for x in range(11)])
        return [{'image_stamp':100+i*.21,'observation':{'corner_ids':list(range(88)),'points_px':points.tolist()}} for i in range(7)]
    def test_distinct_stable_frames_accepted(self):
        self.assertGreater(image_evidence(self.frames(),POLICY)['image_span_seconds'],1.2)
    def test_duplicates_motion_and_drift_rejected(self):
        frames=self.frames();frames[3]['image_stamp']=frames[2]['image_stamp']
        with self.assertRaises(UnstableBurst):image_evidence(frames,POLICY)
        frames=self.frames();frames[2]['observation']['points_px'][10][0]+=.8
        with self.assertRaises(UnstableBurst):image_evidence(frames,POLICY)
        frames=self.frames()
        for i,f in enumerate(frames):f['observation']['points_px']=(np.array(f['observation']['points_px'])+[i*.05,0]).tolist()
        with self.assertRaises(UnstableBurst):image_evidence(frames,POLICY)
    def test_partial_front_correction_preserves_board_center(self):
        R=Rotation.from_euler('y',42,degrees=True).as_matrix();C=make_transform(R,[0,0,.35])
        result=moderate_anchor(C)
        b=np.array([.05,.035,0])
        np.testing.assert_allclose(R@b+C[:3,3],result[:3,:3]@b+result[:3,3])
        np.testing.assert_allclose(result[:3,:3].T@result[:3,:3],np.eye(3),atol=1e-12)
        self.assertLess(np.linalg.norm(Rotation.from_matrix(result[:3,:3]).as_rotvec()),np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))
