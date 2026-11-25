import unittest
import numpy as np
import mujoco
from humble.envs.env import TaskEnv
from humble.envs.controllers.geometry import pose,matrix,compose,rotation_quat,relative
from humble.envs.controllers.kinematics import G1Kinematics,quaternion_of_site
from humble.envs.controllers.trajectory import pose_errors,PoseSegment
from humble.envs.contracts import RootEEFReference


class PalmSE3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.env=TaskEnv('cart_fixed')

    def test_dex3_palm_frame_matches_official_palm_surface(self):
        m=self.env.model
        for side in ['left','right']:
            s=m.site('robot/'+side+'_palm').id;g=m.geom('dex3/'+side+'/palm_collision').id
            self.assertEqual(m.geom_type[g],mujoco.mjtGeom.mjGEOM_MESH)
            normal=matrix(m.site_quat[s])[:,2]
            self.assertTrue(np.allclose(normal,[0,-1 if side=='left' else 1,0]))
            self.assertTrue(.08<m.site_pos[s,0]<.13)
            self.assertTrue(np.allclose(matrix(m.site_quat[s])[:,0],[1,0,0]))

    def test_final_approach_is_along_contact_normal(self):
        for scene,prefix in [('cart_fixed','task/cart_interaction'),('box_stack','task/source_box_carry')]:
            e=TaskEnv(scene)
            for side in ['left','right']:
                s=e.model.site(prefix+'_'+side).id;p=e.model.site(prefix+'_pre_'+side).id
                normal=e.data.site_xmat[s].reshape(3,3)[:,2]
                delta=e.data.site_xpos[s]-e.data.site_xpos[p]
                self.assertLess(np.linalg.norm(np.cross(delta,normal)),1e-8)
                self.assertAlmostEqual(float(delta@normal),.12,places=7)
                self.assertTrue(np.allclose(e.data.site_xmat[s],e.data.site_xmat[p]))

    def test_orientation_only_command_moves_both_hands_without_moving_origins(self):
        e=self.env;k=G1Kinematics(e);root=pose([.25,-.25,k.height])
        hands=np.stack([pose(e.data.site('task/cart_interaction_'+s).xpos.copy(),quaternion_of_site(e.data,e.model.site('task/cart_interaction_'+s).id)) for s in ['left','right']])
        q=k.solve(root,k.q0,hands=hands,iterations=130)
        original=k.eef(root,q)
        wanted=original.copy()
        for i,sign in enumerate([1,-1]):wanted[i,3:]=compose(pose([0,0,0],rotation_quat([0,0,sign*.18])),pose([0,0,0],wanted[i,3:]))[3:]
        changed=k.solve(root,q,hands=wanted,iterations=130)
        actual=k.eef(root,changed);p,r=pose_errors(actual,wanted)
        self.assertLess(float(np.max(p)),.004)
        self.assertLess(float(np.max(r)),.035)
        self.assertGreater(float(np.linalg.norm(changed-q)),.05)
        with self.assertRaises(ValueError):k.solve(root,q,hands=wanted,arm_rotation_weight=0)

    def test_pelvis_relative_pose_roundtrip_includes_orientation(self):
        pelvis=pose([1.2,-.7,.8],rotation_quat([.1,-.2,.8]))
        local=np.stack([pose([.3,.2,.1],rotation_quat([.4,.2,-.1])),pose([.3,-.2,.1],rotation_quat([-.4,.2,.1]))])
        command=RootEEFReference(pelvis,local)
        _,world=command.world_targets(pelvis)
        recovered=RootEEFReference.from_world(pelvis,world,pelvis)
        self.assertTrue(np.allclose(command.as_vector(),recovered.as_vector()))

    def test_minimum_jerk_segment_starts_and_ends_with_zero_speed(self):
        a=pose([0,0,0]);b=pose([.2,.1,-.1],rotation_quat([.8,0,0]))
        segment=PoseSegment(a[None],b[None],minimum_seconds=2.)
        start=segment.sample(b[None],dt=1e-4)[0]
        self.assertLess(np.linalg.norm(start[:3]-a[:3])/1e-4,1e-6)
        segment.elapsed=segment.duration-1e-4
        end=segment.sample(b[None],dt=0)[0]
        self.assertLess(np.linalg.norm(end[:3]-b[:3])/1e-4,1e-6)
        self.assertLess(np.linalg.norm(relative(b,end)[:3]),1e-9)


if __name__=='__main__':unittest.main()
