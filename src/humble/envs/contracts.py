"""Stable, small interfaces for a future Sys2 model and the frozen Sys0 tracker."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass(frozen=True)
class RootEEFReference:
    """50 Hz command: world root pose and two EEF poses in measured pelvis.

    EEF order is left, right. All poses are xyz + quaternion wxyz. Both hands
    use the same measured pelvis at the command timestamp, not the desired root.
    """
    root_world: np.ndarray
    eef_pelvis: np.ndarray
    walking: bool = False
    dt: float = .02
    root_twist_world: np.ndarray | None = None

    def __post_init__(self):
        root=np.asarray(self.root_world,dtype=np.float64).copy();eef=np.asarray(self.eef_pelvis,dtype=np.float64).copy()
        if root.shape!=(7,) or eef.shape!=(2,7) or not np.isfinite(root).all() or not np.isfinite(eef).all():
            raise ValueError('Expected finite root[7] and pelvis-relative EEF[2,7]')
        if not np.isclose(np.linalg.norm(root[3:]),1.,atol=1e-5) or not np.allclose(np.linalg.norm(eef[:,3:],axis=1),1.,atol=1e-5):
            raise ValueError('Reference quaternions must be normalized wxyz')
        if abs(self.dt-.02)>1e-12:raise ValueError('High-level references must use 50 Hz')
        root.flags.writeable=False;eef.flags.writeable=False
        object.__setattr__(self,'root_world',root);object.__setattr__(self,'eef_pelvis',eef)
        twist=np.zeros(6) if self.root_twist_world is None else np.asarray(self.root_twist_world,dtype=float).copy()
        if twist.shape!=(6,) or not np.isfinite(twist).all():raise ValueError('Root twist must be finite world linear[3] + angular[3]')
        twist.flags.writeable=False;object.__setattr__(self,'root_twist_world',twist)

    def as_vector(self):
        return np.r_[self.root_world,self.eef_pelvis.reshape(-1)]

    @classmethod
    def from_world(cls,root_world,eef_world,pelvis_world,*,walking=False,root_twist_world=None):
        from humble.envs.controllers.geometry import relative
        return cls(root_world,np.stack([relative(pelvis_world,p) for p in eef_world]),walking,root_twist_world=root_twist_world)

    def world_targets(self,pelvis_world):
        from humble.envs.controllers.geometry import compose
        return self.root_world.copy(),np.stack([compose(pelvis_world,p) for p in self.eef_pelvis])


@dataclass(frozen=True)
class MotionReference:
    # 50 Hz; root pos 3, root quat wxyz 4, joints 29,
    # world linear velocity 3, world angular velocity 3, joint velocities 29.
    frames: np.ndarray
    dt: float = .02

    def __post_init__(self):
        if self.frames.ndim != 2 or self.frames.shape[1] != 71 or len(self.frames) < 10:
            raise ValueError("Sys0 requires at least 10 reference frames of 71 values")
        if not np.isfinite(self.frames).all() or abs(self.dt - .02) > 1e-12:
            raise ValueError("Reference must be finite and sampled at 50 Hz")


class Sys2Planner(Protocol):
    def reset(self, *, seed: int) -> None: ...
    def predict(self, observation: dict, instruction: str) -> RootEEFReference: ...


class Sys0Tracker(Protocol):
    def reset(self, robot_state: np.ndarray) -> None: ...
    def act(self, robot_state: np.ndarray, reference: MotionReference) -> np.ndarray: ...
    def observe_transition(self, robot_state: np.ndarray) -> None: ...
