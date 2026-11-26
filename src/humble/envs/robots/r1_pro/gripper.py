"""Default Galaxea G1 parallel grippers."""
import tomllib
import mujoco
import numpy as np
from humble.envs.motion.pose import pose, relative, compose, matrix, yaw_of

class ParallelGrippers:
    """Two G1 parallel grippers: one command and two coupled sliders per side."""
    enabled = True
    dof_per_hand = 2

    def __init__(self, model, paths):
        self.model = model
        s = tomllib.loads(paths.robot_config('r1_pro').read_text())
        self.settings = {"type": "galaxea_g1_parallel", "physical_dof": 4, "command_dof": 2,
                         "open_per_finger_m": s["gripper_open_m"], "close_seconds": s["gripper_close_seconds"]}
        names = [side + "_gripper_finger_joint" + str(i) for side in ["left", "right"] for i in [1, 2]]
        self.joints = np.array([model.joint("robot/" + n).id for n in names])
        self.qpos = model.jnt_qposadr[self.joints];self.dofs = model.jnt_dofadr[self.joints]
        self.actuators = np.array([model.actuator("robot/" + side + "_gripper_finger_joint1").id for side in ["left", "right"]])
        self.open = np.full(4, s["gripper_open_m"]);self.closed = np.zeros(4)
        self.closure = np.zeros(2);self.target = self.open.copy()

    def reset(self, data):
        self.closure[:] = 0.;self.target = self.open.copy()
        data.qpos[self.qpos] = self.open;self.apply(data)

    def command(self, closure, dt=.02):
        wanted = np.broadcast_to(np.asarray(closure, float), (2,))
        self.closure += np.clip(wanted-self.closure, -dt/self.settings["close_seconds"], dt/self.settings["close_seconds"])
        u = self.closure**2*(3-2*self.closure)
        self.target = self.open*(1-np.repeat(u, 2))

    def apply(self, data):
        data.ctrl[self.actuators] = self.target[::2]

    def state(self, data):
        return {"position": data.qpos[self.qpos].reshape(2, 2).copy(), "velocity": data.qvel[self.dofs].reshape(2, 2).copy(),
                "target": self.target.reshape(2, 2).copy(), "closure": self.closure.copy()}

    def grasp_contacts(self, data, handle_geom):
        mask = np.zeros((2, 2), bool);force = np.zeros((2, 2));patches = [[[], []], [[], []]]
        for index, contact in enumerate(data.contact[:data.ncon]):
            a, b = int(contact.geom1), int(contact.geom2)
            if handle_geom not in [a, b]:continue
            other = b if a == handle_geom else a
            name = self.model.geom(other).name
            for h, side in enumerate(["left", "right"]):
                for f in range(2):
                    if name.startswith("r1/" + side + "_gripper_finger_link" + str(f+1) + "/"):
                        wrench = np.zeros(6);mujoco.mj_contactForce(self.model, data, index, wrench)
                        force[h, f] += max(0., wrench[0])
                        if wrench[0] > .1:
                            mask[h, f] = True;patches[h][f].append(contact.frame[:3].copy()*(1 if a == handle_geom else -1))
        opposed = np.array([any(a @ b < -.25 for a in p[0] for b in p[1]) for p in patches])
        return {"finger_contact": mask, "finger_normal_force": force, "opposing_contact": opposed, "grasp": mask.all(axis=1)&opposed}

