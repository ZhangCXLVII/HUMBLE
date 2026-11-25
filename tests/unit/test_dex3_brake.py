import unittest
import numpy as np,mujoco
from humble.envs.env import TaskEnv
from humble.envs.robots.g1 import RobotMap

class Dex3BrakeTest(unittest.TestCase):
    def test_body_actuators_are_identical_and_fingers_cannot_write_them(self):
        e=TaskEnv('cart_swivel');original=mujoco.MjModel.from_xml_path(str(e.paths.robot));base=RobotMap(original,e.paths)
        self.assertEqual(e.robot.state(e.data).shape,(71,));self.assertEqual(e.model.nu,43)
        for field in ['actuator_gainprm','actuator_biasprm','actuator_forcerange']:
            np.testing.assert_array_equal(getattr(e.model,field)[e.robot.actuator_ids],getattr(original,field)[base.actuator_ids])
        e.data.ctrl[e.robot.actuator_ids]=np.arange(29)/100
        before=e.data.ctrl[e.robot.actuator_ids].copy();e.hands.command(1.);e.hands.apply(e.data)
        np.testing.assert_array_equal(e.data.ctrl[e.robot.actuator_ids],before)
        self.assertFalse(set(e.hands.actuators)&set(e.robot.actuator_ids))

    def test_brake_is_continuous_mechanism_feedback_and_never_a_joint_lock(self):
        e=TaskEnv('cart_swivel');b=e.brake;c=e.config['brake'];base=b.base_friction.copy()
        self.assertEqual(b.engagement,1.)
        np.testing.assert_allclose(e.model.dof_frictionloss[b.wheels],base+c['wheel_brake_torque_nm'])
        e.data.qpos[b.qpos]=c['fully_released_m']+.001;b.apply(.005)
        self.assertTrue(0.<b.engagement<1.)
        for _ in range(200):b.apply(.005)
        self.assertLess(b.engagement,1e-6)
        e.data.qpos[b.qpos]=0
        for _ in range(200):b.apply(.005)
        self.assertGreater(b.engagement,.999)
        for i in range(e.model.njnt):
            if e.model.joint(i).name.endswith('_roll') and e.model.joint(i).name.startswith('cart/wheel'):
                self.assertFalse(e.model.jnt_limited[i]);self.assertEqual(e.model.jnt_stiffness[i],0.)

    def test_closed_command_is_not_treated_as_a_measured_grasp(self):
        e=TaskEnv('cart_swivel');e.hands.command(1.)
        contact=e.hands.grasp_contacts(e.data,e.model.geom('cart/red_push_grip').id)
        self.assertFalse(contact['grasp'].any())
        self.assertEqual(len(e.hands.qpos),14)

if __name__=='__main__':unittest.main()
