import unittest
import numpy as np
import humble


class PublicAPIIntegrationTest(unittest.TestCase):
    def test_high_level_reference_runs_and_observation_has_no_world_state(self):
        env = humble.make('cart_fixed')
        try:
            observation, info = env.reset(seed=12, options={'randomize': True})
            self.assertEqual(observation['state'].shape, (58,))
            self.assertEqual(observation['eef_pose_pelvis'].shape, (2, 7))
            self.assertFalse(any('world' in key or 'object' in key or 'root' in key for key in observation))
            action = env.hold_action()
            for _ in range(50):
                observation, _, _, _, info = env.step(action)
            self.assertTrue(all(np.isfinite(value).all() for value in observation.values()))
            self.assertEqual(env.sim.model.nu, 43)
            self.assertFalse(info['is_success'])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
