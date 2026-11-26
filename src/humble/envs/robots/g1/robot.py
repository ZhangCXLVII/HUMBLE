"""Named state mapping: object joints never enter the G1 policy observation."""
import json
import numpy as np
import mujoco
from humble.envs.paths import WorkspacePaths


class RobotMap:
    kind = "g1"
    root_body_name = "robot/pelvis"
    controller_name = "G1 frozen RealMimic + Dex3"
    body_dof = 29
    state_dimension = 71
    fallen_height = .20
    def __init__(self, model, paths=None):
        self.model = model
        self.meta = json.loads(((paths or WorkspacePaths.discover()).weights / "meta.json").read_text())
        root = model.joint("robot/floating_base_joint").id
        qa, va = int(model.jnt_qposadr[root]), int(model.jnt_dofadr[root])
        self.joints = [model.joint("robot/" + n).id for n in self.meta["joint_names"]]
        self.qpos_ids = np.r_[np.arange(qa, qa + 7), model.jnt_qposadr[self.joints]]
        self.qvel_ids = np.r_[np.arange(va, va + 6), model.jnt_dofadr[self.joints]]
        self.actuator_ids = []
        self.target_joint_order = []
        for a in range(model.nu):
            joint = int(model.actuator_trnid[a, 0])
            if joint in self.joints:
                self.actuator_ids.append(a)
                self.target_joint_order.append(self.joints.index(joint))
        if len(self.actuator_ids) != 29:
            raise ValueError("Expected exactly 29 G1 position actuators")

    def state(self, data):
        return np.r_[data.qpos[self.qpos_ids], data.qvel[self.qvel_ids]]

    def apply(self, data, targets):
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (29,) or not np.isfinite(targets).all():
            raise ValueError("G1 action must be 29 finite joint position targets")
        data.ctrl[self.actuator_ids] = targets[self.target_joint_order]
