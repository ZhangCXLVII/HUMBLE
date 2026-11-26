"""Galaxea R1 Pro state mapping and physical swerve drive."""
import tomllib
import mujoco
import numpy as np
from humble.envs.motion.pose import pose, relative, compose, matrix, yaw_of

class R1ProRobot:
    kind = "r1_pro"
    root_body_name = "robot/torso_link4"
    controller_name = "R1 Pro coupled SE(3) IK + joint servos"
    body_dof = 18
    state_dimension = 49
    fallen_height = .25

    def __init__(self, model, paths):
        self.model = model
        self.settings = tomllib.loads(paths.robot_config('r1_pro').read_text())
        names = ["torso_joint" + str(i) for i in range(1, 5)]
        names += [s + "_arm_joint" + str(i) for s in ["left", "right"] for i in range(1, 8)]
        home = self.settings["torso_home"] + self.settings["left_arm_home"] + self.settings["right_arm_home"]
        self.meta = {"joint_names": names, "default_joint_pos": home, "stand_root_height": 1.09}
        self.joints = np.array([model.joint("robot/" + n).id for n in names])
        root = model.joint("robot/floating_base_joint").id
        qa, va = int(model.jnt_qposadr[root]), int(model.jnt_dofadr[root])
        self.qpos_ids = np.r_[np.arange(qa, qa+7), model.jnt_qposadr[self.joints]]
        self.qvel_ids = np.r_[np.arange(va, va+6), model.jnt_dofadr[self.joints]]
        self.actuator_ids = np.array([model.actuator("robot/" + n).id for n in names])
        self.target_joint_order = np.arange(self.body_dof)
        self.root_body = model.body(self.root_body_name).id
        self.base_body = model.body("robot/base_link").id
        self.steer = [model.joint("robot/steer_motor_joint" + str(i)).id for i in range(1, 4)]
        self.steer_act = [model.actuator("robot/steer_motor_joint" + str(i)).id for i in range(1, 4)]
        self.roll_act = [model.actuator("robot/wheel_motor_joint" + str(i)).id for i in range(1, 4)]
        self.wheel_positions = np.stack([model.body_pos[model.body("robot/steer_motor_link" + str(i)).id, :2] for i in range(1, 4)])
        self._steer_target = np.zeros(3)
        self._drive_twist = np.zeros(6)

    def state(self, data):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_XBODY, self.root_body, velocity, 0)
        return np.r_[data.xpos[self.root_body], data.xquat[self.root_body], data.qpos[self.qpos_ids[7:]],
                     velocity[3:], velocity[:3], data.qvel[self.qvel_ids[6:]]]

    def set_state(self, data, root, joints):
        """Recover the base transform from torso-frame pose + the 18 joints.

        The R1 reference root is torso_link4; unlike G1 it is not the freejoint.
        This inverse FK is used for independent raw-data reconstruction only.
        """
        data.qpos[self.qpos_ids] = np.r_[0., 0., 0., 1., 0., 0., 0., joints]
        mujoco.mj_kinematics(self.model, data)
        local_root = pose(data.xpos[self.root_body].copy(), data.xquat[self.root_body].copy())
        base = compose(root, relative(local_root, pose([0, 0, 0])))
        data.qpos[self.qpos_ids[:7]] = base
        mujoco.mj_kinematics(self.model, data)

    def apply(self, data, targets):
        targets = np.asarray(targets, float)
        if targets.shape != (18,) or not np.isfinite(targets).all():
            raise ValueError("R1 Pro expects 18 finite torso/arm joint targets")
        # Feed forward the model's joint gravity/bias torque through the same
        # effort-limited position actuators; external contact is not cancelled.
        stiffness = self.model.actuator_gainprm[self.actuator_ids, 0]
        data.ctrl[self.actuator_ids] = targets + data.qfrc_bias[self.qvel_ids[6:]]/stiffness

    def drive(self, data, twist_world):
        """Three steering angles and wheel rates; never edits qpos or qvel."""
        desired=np.asarray(twist_world,float)
        limit=np.array([.7,.7,0.,0.,0.,.9])*.02
        self._drive_twist+=np.clip(desired-self._drive_twist,-limit,limit)
        twist_world=self._drive_twist
        yaw = yaw_of(data.xquat[self.base_body])
        c, s = np.cos(yaw), np.sin(yaw)
        velocity = np.array([[c, s], [-s, c]]) @ np.asarray(twist_world[:2])
        omega = float(twist_world[5]); radius = self.settings["wheel_radius_m"]
        speeds = np.zeros(3)
        for i, (x, y) in enumerate(self.wheel_positions):
            vx, vy = velocity + omega * np.array([-y, x])
            speed = np.hypot(vx, vy)
            if speed > 1e-5:
                angle = np.arctan2(vy, vx)
                current = float(data.qpos[self.model.jnt_qposadr[self.steer[i]]])
                error = np.arctan2(np.sin(angle-current), np.cos(angle-current))
                if abs(error) > np.pi/2:
                    error = np.arctan2(np.sin(error+np.pi), np.cos(error+np.pi));speed = -speed
                self._steer_target[i] = current + error
                speed *= max(0., np.cos(error))
            speeds[i] = speed / radius
        data.ctrl[self.steer_act] = self._steer_target
        data.ctrl[self.roll_act] = speeds

