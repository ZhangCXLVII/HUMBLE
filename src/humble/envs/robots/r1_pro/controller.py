"""R1 Pro reference adaptation and effort-limited joint servo execution."""
from dataclasses import dataclass
import time
import numpy as np
from humble.envs.state import root_pose
from .ik import R1ProKinematics

@dataclass(frozen=True)
class R1MotionReference:
    frames: np.ndarray
    root_twist_world: np.ndarray
    dt: float = .02


class R1ProAdapter:
    def __init__(self, env):
        self.env = env;self.ik = R1ProKinematics(env)
        self.q = env.data.qpos[env.robot.qpos_ids[7:]].copy()

    def clear_hand_feedback(self):
        self.q = self.env.data.qpos[self.env.robot.qpos_ids[7:]].copy()

    def track(self, high):
        env = self.env;root, hands = high.world_targets(root_pose(env))
        wanted = self.ik.solve(self.q, hands, root)
        previous = self.q.copy();maximum = env.robot.settings["joint_speed_radps"]*.02
        self.q += np.clip(wanted-self.q, -maximum, maximum)
        row = np.r_[root, self.q, high.root_twist_world, (self.q-previous)/.02]
        return R1MotionReference(np.tile(row, (10, 1)), high.root_twist_world.copy()), high


class R1ProController:
    def __init__(self, env):
        self.env = env;self.last_inference_ms = 0.;self._last_action = np.zeros(18)

    def reset(self, state):
        self._last_action = np.asarray(state[7:25]).copy()
        self.env.robot._drive_twist[:]=0.
        self.env.robot._steer_target = self.env.data.qpos[self.env.model.jnt_qposadr[self.env.robot.steer]].copy()
        self.env.robot.drive(self.env.data, np.zeros(6))

    def standing_reference(self, state):
        return R1MotionReference(np.tile(np.asarray(state), (10, 1)), np.zeros(6))

    def act(self, state, reference):
        start = time.perf_counter()
        self.env.robot.drive(self.env.data, reference.root_twist_world)
        self._last_action = reference.frames[0, 7:25].copy()
        self.last_inference_ms = (time.perf_counter()-start)*1000
        return self._last_action.copy()

    def observe_transition(self, state):
        pass

