"""MuJoCo-Jacobian IK in a separate MjData; never writes live simulation state."""
import mujoco
import numpy as np
from humble.envs.controllers.geometry import pose, orientation_error, matrix


class G1Kinematics:
    def __init__(self,env):
        self.model=env.model;self.robot=env.robot
        self.data=mujoco.MjData(self.model)
        self.data.qpos[:]=env.data.qpos
        self.q0=np.asarray(env.robot.meta['default_joint_pos']).copy()
        self.height=float(env.robot.meta['stand_root_height'])
        self.joint_qpos=env.robot.qpos_ids[7:]
        self.joint_dof=env.robot.qvel_ids[6:]
        self.limits=self.model.jnt_range[env.robot.joints]
        self.limits=self.limits.copy()
        self.groups={side:np.array([i for i,n in enumerate(env.robot.meta['joint_names']) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])]) for side in ['left','right']}
        self.groups['legs']=np.arange(12)
        self.palms=[self.model.site('robot/'+s+'_palm').id for s in ['left','right']]
        self.feet=[self.model.body('robot/'+s+'_ankle_roll_link').id for s in ['left','right']]
        self.torso=self.model.body('robot/torso_link').id
        self.root_body=self.model.body('robot/pelvis').id;self.balance_support=None
        self.jcom=np.zeros((3,self.model.nv));self.preferred=self.q0.copy()
        self.jp=np.zeros((3,self.model.nv));self.jr=self.jp.copy()
        self.set(pose([0,0,self.height]),self.q0)
        self.foot_offsets=np.stack([self.data.xpos[b].copy() for b in self.feet])
        self.foot_quats=np.stack([self.data.xquat[b].copy() for b in self.feet])
        self.hand_offsets=np.stack([pose(self.data.site_xpos[s].copy(),quaternion_of_site(self.data,s)) for s in self.palms])

    def set(self,root,joints):
        self.data.qpos[self.robot.qpos_ids]=np.r_[root,joints]
        mujoco.mj_kinematics(self.model,self.data);mujoco.mj_comPos(self.model,self.data)

    def _residual(self,root,q,targets,*,jacobian):
        self.set(root,q);errors=[];rows=[]
        for site,index,target,rotation_weight in targets:
            current=self.data.site_xpos[index] if site else self.data.xpos[index]
            current_q=quaternion_of_site(self.data,index) if site else self.data.xquat[index]
            errors.extend([target[:3]-current,rotation_weight*orientation_error(target[3:],current_q)])
            if jacobian:
                jac=mujoco.mj_jacSite if site else mujoco.mj_jacBody
                jac(self.model,self.data,self.jp,self.jr,index)
                rows.extend([self.jp[:,self.joint_dof].copy(),rotation_weight*self.jr[:,self.joint_dof].copy()])
        # Shared torso orientation is a soft posture preference, not fixed angles.
        errors.append(.025*orientation_error(root[3:],self.data.xquat[self.torso]))
        if jacobian:
            mujoco.mj_jacBody(self.model,self.data,self.jp,self.jr,self.torso)
            rows.append(.025*self.jr[:,self.joint_dof].copy())
        if self.balance_support is not None:
            center,rotation=self.balance_support
            local=rotation.T@(self.data.subtree_com[self.root_body,:2]-center)
            clipped=np.clip(local,[-.035,-.12],[.075,.12]);active=np.abs(clipped-local)>1e-8
            errors.append(.8*(clipped-local))
            if jacobian:
                mujoco.mj_jacSubtreeCom(self.model,self.data,self.jcom,self.root_body)
                rows.append(.8*active[:,None]*(rotation.T@self.jcom[:2,self.joint_dof]))
        return np.concatenate(errors),np.concatenate(rows) if jacobian else None

    def solve(self,root,joints,feet=None,hands=None,iterations=16,arm_rotation_weight=.18):
        """One joint solve for both SE(3) hands, torso and support feet.

        Translation residuals are meters; SO(3) log residuals are radians scaled
        by a declared 0.18 m/rad characteristic length. Position-only hand tasks
        are deliberately unsupported. Actual model limits remain authoritative.
        """
        if hands is not None and arm_rotation_weight<.12:
            raise ValueError('Palm tasks require full SE(3), including orientation')
        q=np.asarray(joints).copy();targets=[]
        if feet is not None:targets.extend((False,b,p,.18) for b,p in zip(self.feet,feet))
        if hands is not None:targets.extend((True,s,p,arm_rotation_weight) for s,p in zip(self.palms,hands) if p is not None)
        for _ in range(iterations):
            error,J=self._residual(root,q,targets,jacobian=True)
            cost=float(error@error+2e-5*np.sum((q-self.preferred)**2))
            delta=np.linalg.solve(J.T@J+2.2e-4*np.eye(29),J.T@error+2e-5*(self.preferred-q))
            delta*=min(1.,.10/max(np.max(np.abs(delta)),1e-9))
            accepted=False
            for alpha in [1.,.5,.25,.125,.0625]:
                candidate=np.clip(q+alpha*delta,self.limits[:,0]+.012,self.limits[:,1]-.012)
                new_error,_=self._residual(root,candidate,targets,jacobian=False)
                new_cost=float(new_error@new_error+2e-5*np.sum((candidate-self.preferred)**2))
                if new_cost<cost:
                    q=candidate;accepted=True;break
            if not accepted or np.max(np.abs(alpha*delta))<2e-5:break
        self.set(root,q)
        if hands is not None:
            actual=self.eef(root,q)
            self.last_hand_position_error=np.linalg.norm(actual[:,:3]-np.asarray(hands)[:,:3],axis=1)
            self.last_hand_orientation_error=np.array([np.linalg.norm(orientation_error(t[3:],a[3:])) for t,a in zip(hands,actual)])
        return q

    def eef(self,root,joints):
        self.set(root,joints)
        return np.stack([pose(self.data.site_xpos[s].copy(),quaternion_of_site(self.data,s)) for s in self.palms])


def quaternion_of_site(data,site):
    q=np.empty(4);mujoco.mju_mat2Quat(q,data.site_xmat[site])
    return q
