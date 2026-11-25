"""Short, feedback-retargeted SE(3) segments, never a fixed full-task trajectory."""
import numpy as np
from humble.envs.controllers.geometry import interpolate, smoothstep, orientation_error


class PoseSegment:
    def __init__(self,start,end,*,max_linear_speed=.45,max_angular_speed=1.5,minimum_seconds=.6):
        self.start=np.asarray(start).copy();self.elapsed=0.
        distance=np.max(np.linalg.norm(np.asarray(end)[:,:3]-self.start[:,:3],axis=1))
        angle=max(np.linalg.norm(orientation_error(b[3:],a[3:])) for a,b in zip(self.start,end))
        self.duration=max(minimum_seconds,1.875*distance/max_linear_speed,1.875*angle/max_angular_speed)

    def sample(self,current_endpoint,*,dt=.02,tracking_scale=1.):
        self.elapsed=min(self.duration,self.elapsed+dt*float(np.clip(tracking_scale,0,1)))
        u=smoothstep(self.elapsed/self.duration)
        return np.stack([interpolate(a,b,u) for a,b in zip(self.start,current_endpoint)])

    @property
    def finished(self):return self.elapsed>=self.duration-1e-9


def pose_errors(actual,desired):
    position=np.linalg.norm(np.asarray(actual)[:,:3]-np.asarray(desired)[:,:3],axis=1)
    angle=np.array([np.linalg.norm(orientation_error(b[3:],a[3:])) for a,b in zip(actual,desired)])
    return position,angle
