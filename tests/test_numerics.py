import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from autocalib.math3d import transform,inverse,distance
from autocalib.planning.model import URDFModel
from autocalib.planning.trajectory import parameterize,at,validate
from autocalib.planning.planner import RRTConnect,NoPath
from autocalib.calibration.solver import compute
from autocalib.calibration.validation import evaluate

@pytest.mark.parametrize("dof",[2,6,7,9])
def test_quintic_has_same_path_and_respects_limits(dof):
    rng=np.random.default_rng(2);path=rng.uniform(-.2,.2,(4,dof))
    t=parameterize([f"q{i}" for i in range(dof)],path,.06,.12,.5)
    for k,(a,b) in enumerate(zip(path[:-1],path[1:])):
        duration=t.times[k+1]-t.times[k]
        u=np.linspace(0,1,501)
        velocity=np.outer(30*u**2-60*u**3+30*u**4,(b-a)/duration)
        acc=np.outer(60*u-180*u**2+120*u**3,(b-a)/duration**2)
        jerk=np.outer(60-360*u+360*u**2,(b-a)/duration**3)
        assert np.max(abs(velocity))<=.06000001
        assert np.max(abs(acc))<=.12000001
        assert np.max(abs(jerk))<=.50000001
        for v in u[::20]:
            q=at(t,t.times[k]+v*duration)
            assert np.all(q>=np.minimum(a,b)-1e-12) and np.all(q<=np.maximum(a,b)+1e-12)
        assert np.allclose(at(t,t.times[k]),a)
    assert np.allclose(at(t,t.times[-1]),path[-1])

def test_path_checks_between_endpoints():
    t=parameterize(("q",),[[-1],[1]],.1,.2,1)
    def valid(q):
        if abs(q[0])<.1:raise ValueError("obstacle")
    with pytest.raises(ValueError):validate(t,[-2],[2],valid,resolution=.01)

def test_rrt_routes_around_obstacle_and_checks_shortcuts():
    planner=RRTConnect([-1,-1],[1,1],step=.18,resolution=.02,timeout=3)
    def valid(q):
        if abs(q[0])<.2 and abs(q[1])<.5:raise ValueError("obstacle")
    path=planner.plan([-.8,0],[.8,0],valid)
    assert len(path)>2 and np.allclose(path[0],[-.8,0]) and np.allclose(path[-1],[.8,0])
    for a,b in zip(path[:-1],path[1:]):assert planner.edge(a,b,valid,lambda:None)

def test_planner_does_not_swallow_stop():
    def tick():raise RuntimeError("stop")
    with pytest.raises(RuntimeError,match="stop"):RRTConnect([-1], [1]).plan([0],[.1],lambda q:None,tick)

def test_planner_rejects_colliding_goal():
    def valid(q):
        if q[0]>.1:raise ValueError("collision")
    with pytest.raises(ValueError):RRTConnect([-1],[1]).plan([0],[.5],valid)

def test_prismatic_and_rotational_fk():
    xml="""<robot name="t"><link name="base"/><link name="r"/><link name="tip"/>
    <joint name="turn" type="revolute"><parent link="base"/><child link="r"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" velocity="1"/></joint>
    <joint name="slide" type="prismatic"><parent link="r"/><child link="tip"/><axis xyz="1 0 0"/><limit lower="0" upper="1" velocity=".1"/></joint></robot>"""
    model=URDFModel(xml)
    assert np.allclose(model.fk({"turn":np.pi/2,"slide":.2},"tip")[:3,3],[0,.2,0])
    with pytest.raises(ValueError):model.fk({"turn":0},"tip")
    with pytest.raises(ValueError):model.fk({"turn":float("nan"),"slide":0},"tip")

def dataset():
    rng=np.random.default_rng(9)
    x=transform(Rotation.from_euler("xyz",[.3,-.5,1.2]).as_matrix(),[.12,.04,.32])
    y=transform(Rotation.from_euler("xyz",[-.1,.2,.4]).as_matrix(),[.02,.01,.1])
    poses=[transform(Rotation.from_rotvec(rng.normal(0,.35,3)).as_matrix(),rng.uniform(-.15,.15,3)) for _ in range(40)]
    boards=[inverse(x)@p@y for p in poses]
    return x,y,poses,boards

def test_eye_to_hand_direction_and_independent_validation():
    x,y,p,b=dataset();r=compute(p[:30],b[:30],[],[],mode="eye_to_hand")
    assert distance(np.array(r["T_reference_camera"]),x)[0]<1e-8
    assert distance(np.array(r["T_ee_board"]),y)[0]<1e-8
    samples=[{"T_reference_ee":q,"board":{"T_camera_board":c}} for q,c in zip(p[30:],b[30:])]
    frozen=np.array(r["T_reference_camera"]).copy()
    assert evaluate(samples,r)["translation_rms_mm"] < 1e-6
    samples[0]["board"]["T_camera_board"]=b[30].copy()
    samples[0]["board"]["T_camera_board"][0,3]+=.03
    assert evaluate(samples,r)["translation_rms_mm"] > 2
    assert evaluate(samples,r)["complete"]
    assert evaluate(samples,r)["passed"] is None
    assert np.array_equal(frozen,r["T_reference_camera"])

def test_translation_only_is_rejected():
    poses=[transform(np.eye(3),[i*.01,0,0]) for i in range(30)]
    with pytest.raises(ValueError,match="姿态变化不足"):compute(poses,poses,[],[])
