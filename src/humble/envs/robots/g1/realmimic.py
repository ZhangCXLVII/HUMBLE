"""Frozen, inference-only RealMimic. Physics belongs to the environment."""
import json
import time
import numpy as np
import onnxruntime as ort
from humble.envs.contracts import MotionReference
from humble.envs.paths import WorkspacePaths


class FrozenRealMimic:
    def __init__(self, paths=None):
        self.paths = paths or WorkspacePaths.discover()
        self.meta = json.loads((self.paths.weights / "meta.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.paths.weights / "policy.onnx"), options, providers=["CPUExecutionProvider"])
        self.last_inference_ms = 0.0
        self._last_action = np.zeros(29)

    def reset(self, robot_state):
        if np.asarray(robot_state).shape != (71,):
            raise ValueError("Robot state is qpos36 + qvel35")
        self.states = np.repeat(np.asarray(robot_state)[None], 10, axis=0)
        self.actions = np.zeros((10, 29))

    def standing_reference(self, state):
        q = state[3:7]
        w, x, y, z = q
        yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        row = np.zeros(71)
        row[2] = self.meta["stand_root_height"]
        row[3:7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        row[7:36] = self.meta["default_joint_pos"]
        return MotionReference(np.repeat(row[None], 10, axis=0))

    def act(self, robot_state, reference):
        if not hasattr(self, "states"):
            self.reset(robot_state)
        self.states[-1] = robot_state
        inputs = {"state_hist": self.states[None].astype(np.float32), "action_hist": self.actions[None].astype(np.float32),
                  "ref_window": reference.frames[:10][None].astype(np.float32)}
        start = time.perf_counter()
        action, target = self.session.run(["action", "joint_target"], inputs)
        self.last_inference_ms = (time.perf_counter()-start)*1000
        if not np.isfinite(target).all():
            raise RuntimeError("Non-finite Sys0 output")
        self._last_action = action.reshape(29).copy()
        return target.reshape(29).copy()

    def observe_transition(self, robot_state):
        self.states[:-1] = self.states[1:]
        self.states[-1] = robot_state
        self.actions[:-1] = self.actions[1:]
        self.actions[-1] = self._last_action
