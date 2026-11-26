"""Native R1 Pro model, coupled full-pose IK and mobile teleop integration."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import mujoco

from humble.envs.env import TaskEnv
from humble.envs.paths import WorkspacePaths
from humble.envs.robots.registry import control_components
from humble.envs.motion.pose import orientation_error
from humble.envs.state import root_pose, eef_world
from humble.tools.teleop.controller import TaskSpaceTeleop
from humble.tools.teleop.session import DemoSession
from humble.tools.validate_data import check_episode
from humble.tools.replay import apply_recorded_frame


@unittest.skipUnless((WorkspacePaths.discover().assets/'robots/galaxea_r1_pro/upstream/robot.urdf').exists(),
                     'Run python run.py setup --robot r1_pro first')
class R1ProIntegrationTest(unittest.TestCase):
    def test_coupled_orientation_ik_and_root_joint_fk_round_trip(self):
        env=TaskEnv('box_stack',robot='r1_pro');_,adapter=control_components(env)
        q=env.data.qpos[env.robot.qpos_ids[7:]].copy();root=root_pose(env)
        wanted=q.copy();wanted[4:]+=np.random.default_rng(3).uniform(-.10,.10,14)
        target=adapter.ik.eef(wanted);initial=adapter.ik.eef(q)
        solved=adapter.ik.solve(q,target,root,iterations=40);actual=adapter.ik.eef(solved)
        self.assertLess(np.max(np.linalg.norm(actual[:,:3]-target[:,:3],axis=1)),.002)
        error=max(np.linalg.norm(orientation_error(t[3:],a[3:])) for t,a in zip(target,actual))
        before=max(np.linalg.norm(orientation_error(t[3:],a[3:])) for t,a in zip(target,initial))
        self.assertLess(error,.012);self.assertLess(error,before/5)
        data=mujoco.MjData(env.model)
        env.robot.set_state(data,root,q)
        for side in ['left','right']:
            name='robot/'+side+'_palm'
            np.testing.assert_allclose(data.site(name).xpos,env.data.site(name).xpos,atol=1e-10)

    def test_wheel_drive_stops_and_two_parallel_grippers_close(self):
        env=TaskEnv('box_stack',robot='r1_pro');tracker,adapter=control_components(env)
        tracker.reset(env.robot.state(env.data));controller=TaskSpaceTeleop(env)
        controller.bimanual=True;controller.set_hand(True)
        start=env.data.xpos[env.robot.base_body].copy()
        for k in range(180):
            controller.set_keys(.4 if k<50 else 0,0,0,0)
            ref,high=adapter.track(controller.predict())
            target=tracker.act(env.robot.state(env.data),ref)
            env.step(target,controller.hand_closure)
        self.assertGreater(env.data.xpos[env.robot.base_body,0]-start[0],.05)
        self.assertLess(np.linalg.norm(env.data.qvel[:2]),.003)
        self.assertLess(np.max(env.hands.state(env.data)['position']),.002)
        self.assertEqual(env.model.nu,26)
        self.assertGreater(root_pose(env)[2],1.)

    def test_shared_recorder_shapes_alignment_and_state_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            paths=replace(WorkspacePaths.discover(),dataset=Path(directory))
            env=TaskEnv('box_stack',robot='r1_pro',paths=paths);tracker,adapter=control_components(env)
            tracker.reset(env.robot.state(env.data));controller=TaskSpaceTeleop(env)
            controller.settings['auto_export_lerobot_v3']=False
            session=DemoSession(env,controller,dataset_id='integration',video=False)
            session.start()
            for k in range(20):
                ref,high=adapter.track(controller.predict())
                target=tracker.act(env.robot.state(env.data),ref)
                session.append(high,ref,target,tracker._last_action)
                env.step(target)
            session.stop(high,ref)
            report=check_episode(session.pending,paths)
            self.assertEqual(report['frames'],21)
            self.assertEqual(session.replay['observation.state'].shape,(21,36))
            self.assertEqual(session.replay['observation.hand_position'].shape,(21,2,2))
            self.assertEqual(session.replay['observation.eef_pose_root'].shape,(21,2,7))
            apply_recorded_frame(env,session.replay,5)
            np.testing.assert_array_equal(env.data.qpos,session.replay['privileged.sim_qpos'][5])
            session.decide(False)


if __name__=='__main__':unittest.main()
