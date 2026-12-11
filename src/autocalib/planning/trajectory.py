import numpy as np
from ..contracts import Trajectory
def quintic(u):
    u=np.clip(u,0.,1.);return 10*u**3-15*u**4+6*u**5
def parameterize(names,path,velocity,acceleration,jerk,min_duration=.5):
    path=np.asarray(path,float)
    if path.ndim!=2 or len(path)<2 or path.shape[1]!=len(names):raise ValueError("路径维度错误")
    if min(velocity,acceleration,jerk,min_duration)<=0 or not np.isfinite(path).all():raise ValueError("参数无效")
    delta=np.abs(np.diff(path,axis=0))
    # Analytic maxima of the unit quintic derivatives.
    duration=np.maximum.reduce([np.max(1.875*delta/velocity,axis=1),
        np.max(np.sqrt((10/np.sqrt(3))*delta/acceleration),axis=1),
        np.max(np.cbrt(60*delta/jerk),axis=1),np.full(len(delta),min_duration)])
    out=Trajectory(tuple(names),path,np.r_[0.,np.cumsum(duration)],np.zeros_like(path),np.zeros_like(path))
    out.validate();return out
def at(traj,t):
    i=max(0,min(int(np.searchsorted(traj.times,t,side="right")-1),len(traj.times)-2))
    u=(t-traj.times[i])/(traj.times[i+1]-traj.times[i])
    return traj.positions[i]+quintic(u)*(traj.positions[i+1]-traj.positions[i])
def validate(traj,lower,upper,valid,tick=lambda:None,resolution=.01):
    traj.validate()
    if np.any(traj.velocities) or np.any(traj.accelerations):raise ValueError("要求路点零速零加速度")
    if np.any(traj.positions<lower) or np.any(traj.positions>upper):raise ValueError("轨迹超出关节范围")
    for a,b in zip(traj.positions[:-1],traj.positions[1:]):
        for f in np.linspace(0,1,max(1,int(np.ceil(np.max(np.abs(b-a))/resolution)))+1):
            tick();valid(a+f*(b-a))


def parameterize_scaled(names,path,settings,hardware_velocity):
    scale=float(settings.get("speed_scale",1.))
    limits=np.asarray(hardware_velocity,float)
    if not np.isfinite(scale) or scale<=0 or limits.shape!=(len(names),) or not np.isfinite(limits).all() or np.any(limits<=0):
        raise ValueError("速度倍率或模型速度上限无效")
    velocity=min(settings["velocity_rad_s"]*scale,float(limits.min()))
    return parameterize(names,path,velocity,settings["acceleration_rad_s2"]*scale**2,
                        settings["jerk_rad_s3"]*scale**3,min_duration=.5/scale)
