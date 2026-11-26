"""Portable R1 Pro coupled SE(3) IK using native MuJoCo Jacobians."""
import mujoco
import numpy as np
from humble.envs.motion.pose import pose, orientation_error, matrix, quaternion_of_site

class R1ProKinematics:
    def __init__(self, env):
        self.env = env;self.model = env.model;self.robot = env.robot
        self.data = mujoco.MjData(self.model)
        self.qids = self.robot.qpos_ids[7:];self.dofs = self.robot.qvel_ids[6:]
        self.sites = [self.model.site("robot/" + s + "_palm").id for s in ["left", "right"]]
        self.root = self.model.body(self.robot.root_body_name).id
        self.limits = self.model.jnt_range[self.robot.joints].copy()
        self.preferred = np.asarray(self.robot.meta["default_joint_pos"])
        self.jp = np.zeros((3, self.model.nv));self.jr = self.jp.copy()

    def set(self, joints):
        self.data.qpos[:] = self.env.data.qpos
        self.data.qpos[self.qids] = joints
        mujoco.mj_kinematics(self.model, self.data);mujoco.mj_comPos(self.model, self.data)

    def _residual(self, q, hands, root, jacobian):
        self.set(q);error = [];rows = []
        for site, target in zip(self.sites, hands):
            error.extend([target[:3]-self.data.site_xpos[site], .18*orientation_error(target[3:], quaternion_of_site(self.data, site))])
            if jacobian:
                mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, site)
                rows.extend([self.jp[:, self.dofs].copy(), .18*self.jr[:, self.dofs].copy()])
        # Torso height is the RF command. Upright torso and a small XY posture
        # preference stabilize the redundant, jointly solved 18-DoF system.
        w = np.array([.05, .05, .9])
        error.extend([w*(root[:3]-self.data.xpos[self.root]), .10*orientation_error(root[3:], self.data.xquat[self.root])])
        if jacobian:
            mujoco.mj_jacBody(self.model, self.data, self.jp, self.jr, self.root)
            rows.extend([w[:, None]*self.jp[:, self.dofs], .10*self.jr[:, self.dofs]])
        return np.concatenate(error), np.concatenate(rows) if jacobian else None

    def solve(self, joints, hands, root, iterations=18):
        q = np.asarray(joints, float).copy()
        if np.asarray(hands).shape != (2, 7) or not np.isfinite(np.r_[q, np.asarray(hands).ravel(), root]).all():
            raise ValueError("R1 IK requires finite left/right SE(3) poses")
        for _ in range(iterations):
            error, J = self._residual(q, hands, root, True)
            cost = error @ error + 1e-5*np.sum((q-self.preferred)**2)
            step = np.linalg.solve(J.T @ J + 2e-4*np.eye(18), J.T @ error + 1e-5*(self.preferred-q))
            step *= min(1., .10/max(np.max(np.abs(step)), 1e-9))
            accepted = False
            for alpha in [1., .5, .25, .125]:
                candidate = np.clip(q+alpha*step, self.limits[:, 0]+.001, self.limits[:, 1]-.001)
                e, _ = self._residual(candidate, hands, root, False)
                if e @ e + 1e-5*np.sum((candidate-self.preferred)**2) < cost:
                    q = candidate;accepted = True;break
            if not accepted or np.max(np.abs(alpha*step)) < 1e-5:break
        self.set(q)
        return q

    def eef(self, joints):
        self.set(joints)
        return np.stack([pose(self.data.site_xpos[s].copy(), quaternion_of_site(self.data, s)) for s in self.sites])

