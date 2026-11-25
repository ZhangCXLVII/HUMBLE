import unittest
from pathlib import Path
import tempfile
from unittest.mock import Mock
import numpy as np
from humble.envs.env import TaskEnv
from humble.tools.teleop.controller import TaskSpaceTeleop
from humble.envs.controllers.geometry import relative,compose,pose,rotation_quat
from humble.envs.controllers.trajectory import pose_errors

class TeleopTest(unittest.TestCase):
    def setUp(self):self.env=TaskEnv('cart_brake_straight');self.c=TaskSpaceTeleop(self.env)
    def test_two_hand_pointer_preserves_full_relative_pose(self):
        before=relative(self.c.hands_goal[0],self.c.hands_goal[1])
        self.c.pointer(80,-35,2,alt=True,shift=True)
        np.testing.assert_allclose(relative(self.c.hands_goal[0],self.c.hands_goal[1]),before,atol=1e-10)
    def test_continuous_drag_remains_finite_despite_rotation_roundoff(self):
        for mode in ['single','both','locked']:
            with self.subTest(mode=mode):
                c=TaskSpaceTeleop(self.env);c.bimanual=mode=='both'
                if mode=='locked':c.toggle_lock()
                c.hands_goal[:,3:]*=(1-2e-15);c.hands_filtered=c.hands_goal.copy()
                for i in range(1200):
                    c.pointer(1 if i%2 else -1,1 if i%3 else -1,0,alt=(mode!='single' and i%4==0))
                    if i%4==0:
                        command=c.predict();self.assertTrue(np.isfinite(command.as_vector()).all())
                np.testing.assert_allclose(np.linalg.norm(c.hands_goal[:,3:],axis=1),1,atol=1e-10)
                np.testing.assert_allclose(np.linalg.norm(c.hands_filtered[:,3:],axis=1),1,atol=1e-10)
    def test_translation_does_not_change_the_selected_hand_orientation(self):
        before=self.c.hands_goal[:,3:].copy()
        for i in range(500):self.c.pointer((-1)**i,(-1)**i,0)
        np.testing.assert_array_equal(self.c.hands_goal[:,3:],before)
    def test_nonfinite_mouse_values_cannot_poison_targets(self):
        for inputs in [dict(dx=np.nan),dict(dy=np.inf),dict(wheel=-np.inf),dict(azimuth=np.nan)]:
            before=self.c.hands_goal.copy()
            self.assertFalse(self.c.pointer(**inputs));np.testing.assert_array_equal(self.c.hands_goal,before)
            self.assertTrue(np.isfinite(self.c.predict().as_vector()).all())
    def test_explicit_open_and_close_only_apply_to_selected_hands(self):
        self.c.set_hand(True);np.testing.assert_array_equal(self.c.hand_closure,[1,0])
        self.c.set_hand(True);np.testing.assert_array_equal(self.c.hand_closure,[1,0])
        self.c.select(1);self.c.set_hand(True);np.testing.assert_array_equal(self.c.hand_closure,[1,1])
        self.c.bimanual=True;self.c.set_hand(False);np.testing.assert_array_equal(self.c.hand_closure,[0,0])
    def test_slerp_handles_scaled_and_opposite_quaternion_signs(self):
        from humble.envs.controllers.geometry import interpolate,yaw_quat,orientation_error
        a=np.r_[np.zeros(3),2*yaw_quat(0.)];b=np.r_[np.ones(3),-3*yaw_quat(np.pi/2)]
        mid=interpolate(a,b,.5)
        np.testing.assert_allclose(mid[:3],[.5,.5,.5],atol=1e-10)
        self.assertAlmostEqual(np.linalg.norm(mid[3:]),1.)
        self.assertLess(np.linalg.norm(orientation_error(mid[3:],yaw_quat(np.pi/4))),1e-10)
    def test_separate_hand_and_fingers_do_not_change_the_other(self):
        right=self.c.hands_goal[1].copy();self.c.pointer(40,20,1)
        np.testing.assert_array_equal(self.c.hands_goal[1],right)
        self.c.toggle_hand();np.testing.assert_array_equal(self.c.hand_closure,[1,0])
        self.c.shift=True;self.c.toggle_hand();np.testing.assert_array_equal(self.c.hand_closure,[0,0])
    def test_drag_up_moves_forward_in_the_view_camera_plane(self):
        before=self.c.hands_goal[0,:3].copy();self.c.pointer(0,-20,0,azimuth=0.)
        np.testing.assert_allclose(self.c.hands_goal[0,:3]-before,[20*self.c.settings['hand_drag_m_per_pixel'],0,0],atol=1e-10)
    def test_pelvis_height_velocity_is_present_in_the_action_reference(self):
        self.c.set_keys(0,0,0,.5);command=self.c.predict()
        self.assertAlmostEqual(command.root_twist_world[2],.5*self.c.settings['pelvis_height_speed_mps'])
    def test_lock_tracks_measured_object_without_changing_physics_or_constraints(self):
        self.c.toggle_lock();binding=self.c.lock_offsets.copy();qpos=self.env.data.qpos.copy();neq=self.env.model.neq
        frame=self.c.task.frame(0);cmd=self.c.predict()
        expected=np.stack([compose(frame,p) for p in binding])
        np.testing.assert_allclose(self.c.hands_goal,expected,atol=1e-10)
        np.testing.assert_array_equal(self.env.data.qpos,qpos);self.assertEqual(self.env.model.neq,neq);self.assertEqual(neq,0)
        self.assertEqual(cmd.as_vector().shape,(21,))
    def test_huge_pointer_input_is_rate_limited_in_translation_and_rotation(self):
        before=self.c.hands_filtered.copy();self.c.pointer(100000,-100000,1000,alt=True)
        self.c.predict();p,r=pose_errors(before,self.c.hands_filtered)
        self.assertLessEqual(max(p),self.c.settings['hand_speed_mps']*.02+1e-10)
        self.assertLessEqual(max(r),self.c.settings['hand_rotation_speed_radps']*.02+1e-10)
    def test_input_timeout_stops_motion_and_height_is_bounded(self):
        self.c.set_keys(1,0,0,1);self.c.last_input-=5
        before=self.c.root_target.copy();cmd=self.c.predict()
        np.testing.assert_array_equal(self.c.root_target,before)
        np.testing.assert_array_equal(cmd.root_twist_world,np.zeros(6))
    def test_key_release_stops_gait_instead_of_chasing_a_stale_waypoint(self):
        self.c.set_keys(1,0,0,0)
        for _ in range(20):self.c.predict()
        self.assertGreater(np.linalg.norm(self.c.root_target[:2]-self.env.robot.state(self.env.data)[:2]),.04)
        self.c.set_keys(0,0,0,0);command=self.c.predict()
        self.assertFalse(command.walking)
        np.testing.assert_allclose(self.c.root_target[:2],self.env.robot.state(self.env.data)[:2])
    def test_box_and_cart_use_the_same_registered_interface(self):
        box=TaskSpaceTeleop(TaskEnv('box_stack'))
        self.assertEqual(box.frames().shape,(2,7));self.assertEqual(self.c.frames().shape,(2,7))
        self.assertNotEqual(box.task.interactions[0].frame_body,self.c.task.interactions[0].frame_body)
    def test_sync_in_bimanual_mode_recaptures_the_measured_pair(self):
        import mujoco
        self.c.bimanual=True;self.c.predict()
        address=self.env.model.joint('robot/right_elbow_joint').qposadr[0]
        self.env.data.qpos[address]+=.2;mujoco.mj_forward(self.env.model,self.env.data)
        self.c.sync_targets();before=relative(self.c.hands_filtered[0],self.c.hands_filtered[1]);self.c.predict()
        np.testing.assert_allclose(relative(self.c.hands_filtered[0],self.c.hands_filtered[1]),before,atol=1e-9)

class BimanualSmoothingTest(unittest.TestCase):
    def test_smoothing_preserves_the_interhand_se3_relation(self):
        c=TaskSpaceTeleop(TaskEnv('cart_brake_straight'));c.bimanual=True;c.shift=True
        before=relative(c.hands_filtered[0],c.hands_filtered[1])
        c.pointer(80,-30,2,alt=True,shift=True)
        for _ in range(30):
            c.predict()
            np.testing.assert_allclose(relative(c.hands_filtered[0],c.hands_filtered[1]),before,atol=1e-9)

class RecordingLifecycleTest(unittest.TestCase):
    def test_stopping_a_paused_empty_recording_is_recoverable(self):
        from humble.tools.teleop.session import DemoSession
        e=TaskEnv('box_stack');c=TaskSpaceTeleop(e);session=DemoSession(e,c,video=False)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'box_stack/staging/empty';path.mkdir(parents=True)
            recorder=Mock(rows=[],directory=path);session.recorder=recorder
            session.stop(None,None)
            self.assertFalse(session.recording);self.assertIsNone(session.pending)
            recorder.finish_video.assert_called_once()
            self.assertTrue((Path(directory)/'box_stack/discarded/empty/episode.json').exists())

if __name__=='__main__':unittest.main()
