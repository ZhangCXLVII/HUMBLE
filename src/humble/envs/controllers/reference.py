"""Online bounded references and numerical IK, ahead of the unchanged Sys0.

Walking uses a continuously parameterized alternating swing/stance primitive.
Its stride and heading are updated from feedback; no task path or demonstration
clip is played. Predictions operate only on a separate kinematic MjData.
"""
import numpy as np
from humble.envs.contracts import MotionReference, RootEEFReference
from humble.envs.controllers.geometry import pose, yaw_quat, yaw_of, wrap, matrix, interpolate, smoothstep, orientation_error, compose, relative, rotation_quat
from humble.envs.controllers.kinematics import G1Kinematics


class ReferenceAdapter:
    dt=.02

    def __init__(self,env,*,step_seconds=.45,max_speed=.55):
        self.env=env;self.ik=G1Kinematics(env)
        state=env.robot.state(env.data)
        self.q=state[7:36].copy();self.root=state[:7].copy()
        self.hands=self.ik.eef(state[:7],state[7:36])
        self.velocity=np.zeros(2);self.yaw_rate=0.;self.z_velocity=0.
        self.step_seconds=step_seconds;self.max_speed=max_speed;self.phase=0.;self.activity=0.
        self.last_walk=False
        self.step_height=.055;self.sway_amplitude=.045
        self.hand_correction=np.zeros((2,3))
        self.orientation_correction=np.zeros((2,3))
        self.base_correction=np.zeros(2)
        self.stance_width=float(abs(self.ik.foot_offsets[0,1]));self.desired_stance_width=self.stance_width
        self.anchors=np.stack([pose(env.data.xpos[b].copy(),env.data.xquat[b].copy()) for b in self.ik.feet])

    def clear_hand_feedback(self):
        """A new teleop hold starts without the previous contact's integral load.

        Joint references still pass through the same IK velocity limits; neither
        measured state nor the frozen policy is reset by this operation.
        """
        self.hand_correction[:]=0.;self.orientation_correction[:]=0.

    def track(self,command:RootEEFReference):
        measured=self.env.robot.state(self.env.data)[:7]
        root,hands=command.world_targets(measured)
        reference,world=self.window(root,hands,walk=command.walking,twist=command.root_twist_world)
        published=RootEEFReference.from_world(world[:7],world[7:].reshape(2,7),measured,walking=command.walking,root_twist_world=command.root_twist_world)
        return reference,published

    def window(self,root_goal,hand_goals,*,walk=True,twist=None):
        state=self.env.robot.state(self.env.data);actual=state[:7]
        if self.last_walk and not walk:
            self.anchors=np.stack([pose(self.env.data.xpos[b].copy(),yaw_quat(yaw_of(self.env.data.xquat[b]))) for b in self.ik.feet])
            self.anchors[:,2]=self.ik.foot_offsets[:,2]
        if not walk:
            # Re-anchor stance XY to the measured feet. This turns world pelvis
            # error into relative leg geometry even though Sys0 ignores world XY.
            for i,b in enumerate(self.ik.feet):
                self.anchors[i,:2]+=.20*(self.env.data.xpos[b,:2]-self.anchors[i,:2])
        self.last_walk=walk
        if walk:self.ik.balance_support=None
        else:self.ik.balance_support=(np.mean(self.anchors[:,:2],axis=0),matrix(yaw_quat(yaw_of(root_goal[3:])))[:2,:2])
        if not walk:
            self.base_correction=np.clip(self.base_correction+.45*(root_goal[:2]-actual[:2])*self.dt,-.06,.06)
        else:self.base_correction*=.9
        width_error=self.desired_stance_width-self.stance_width
        self.stance_width+=np.clip(width_error,-.10*self.dt,.10*self.dt)
        # Global position feedback is converted into a bounded stride command.
        # The trained tracker is not assumed to regulate an absolute world XY.
        twist=np.zeros(6) if twist is None else twist
        v=twist[:2]+2.8*(root_goal[:2]-actual[:2]) if walk else np.zeros(2)
        speed=np.linalg.norm(v)
        if speed>self.max_speed:v*=self.max_speed/speed
        self.velocity+=np.clip(v-self.velocity,-.9*self.dt,.9*self.dt)
        wanted_yaw=np.clip(twist[5]+3.*wrap(yaw_of(root_goal[3:])-yaw_of(actual[3:])),-.8,.8)
        self.yaw_rate+=np.clip(wanted_yaw-self.yaw_rate,-1.8*self.dt,1.8*self.dt)
        yaw=yaw_of(actual[3:])+self.yaw_rate*.12 if walk else yaw_of(self.root[3:])+self.yaw_rate*self.dt
        # Pelvis attitude stays upright during locomotion. Static squat goals may pitch.
        tilt=pose([0,0,0],root_goal[3:])
        tilt=compose(pose([0,0,0],yaw_quat(-yaw_of(root_goal[3:]))),tilt)
        target_orientation=compose(pose([0,0,0],yaw_quat(yaw)),tilt)[3:] if walk else root_goal[3:]
        zspeed=np.clip(3*(root_goal[2]-self.root[2]),-.30,.30)
        self.z_velocity+=np.clip(zspeed-self.z_velocity,-.8*self.dt,.8*self.dt)
        self.root[2]+=self.z_velocity*self.dt
        self.root[3:]=interpolate(pose([0,0,0],self.root[3:]),pose([0,0,0],target_orientation),.12)[3:]
        hand_vel=[];hand_angular=[]
        for i,goal in enumerate(hand_goals):
            old=self.hands[i].copy()
            distance=np.linalg.norm(goal[:3]-old[:3])
            alpha=min(1.,.50*self.dt/max(distance,1e-9))
            angle=np.linalg.norm(orientation_error(goal[3:],old[3:]))
            alpha_rotation=min(1.,1.8*self.dt/max(angle,1e-9))
            self.hands[i,:3]=old[:3]+alpha*(goal[:3]-old[:3])
            self.hands[i,3:]=interpolate(old,goal,alpha_rotation)[3:]
            hand_vel.append((self.hands[i,:3]-old[:3])/self.dt)
            hand_angular.append(orientation_error(self.hands[i,3:],old[3:])/self.dt)
        measured=self.ik.eef(actual,state[7:36])
        if np.max(np.linalg.norm(self.hands[:,:3]-measured[:,:3],axis=1))<.18:
            self.hand_correction=np.clip(self.hand_correction+.5*(self.hands[:,:3]-measured[:,:3])*self.dt,-.07,.07)
            for i in range(2):
                self.orientation_correction[i]+=.8*orientation_error(self.hands[i,3:],measured[i,3:])*self.dt
                norm=np.linalg.norm(self.orientation_correction[i])
                if norm>.65:self.orientation_correction[i]*=.65/norm
        desired_activity=min(1.,max(np.linalg.norm(self.velocity)/.18,abs(self.yaw_rate)/.35,1. if abs(width_error)>.006 else 0.)) if walk else 0.
        self.activity+=np.clip(desired_activity-self.activity,-3*self.dt,3*self.dt)
        if not walk:self.activity=0.
        if self.activity>.005:self.phase+=self.dt/self.step_seconds
        if self.activity<.01:
            self.anchors=np.stack([pose(self.env.data.xpos[b].copy(),self.env.data.xquat[b].copy()) for b in self.ik.feet]) if walk else self.anchors
        rows=[];high=[];q=self.q.copy()
        # Correct the measured/reference anchor mismatch once, not independently
        # at every predicted root. Future sway/turn/translation must remain in
        # the IK constraints so the arms counter-move and hold a world grasp.
        bridge_root=pose(np.r_[actual[:2] if walk else root_goal[:2]+self.base_correction,self.root[2]],self.root[3:].copy())
        for frame in range(11):
            tau=(frame+1)*self.dt
            center=np.r_[actual[:2]+self.velocity*tau if walk else root_goal[:2]+self.base_correction,self.root[2]+self.z_velocity*tau]
            root=pose(center,self.root[3:].copy())
            if walk:
                root[3:]=compose(pose([0,0,0],yaw_quat(self.yaw_rate*tau)),pose([0,0,0],self.root[3:]))[3:]
            rotation=matrix(root[3:]);cycle=self.phase+tau/self.step_seconds
            swing=int(np.floor(cycle))%2;u=cycle%1
            root[1]+=(-1 if swing==0 else 1)*self.sway_amplitude*self.activity*np.sin(np.pi*u)*rotation[1,1]
            root[0]+=(-1 if swing==0 else 1)*self.sway_amplitude*self.activity*np.sin(np.pi*u)*rotation[0,1]
            feet=[]
            for f in range(2):
                if self.activity>.005:
                    factor=-1+2*smoothstep(u)-u if f==swing else -u
                    offset=self.ik.foot_offsets[f].copy();offset[1]=(1 if f==0 else -1)*self.stance_width
                    fp=np.r_[center[:2],0.]+rotation@offset
                    fp[:2]+=self.velocity*(self.step_seconds*factor+.28)
                    fp[2]+=self.step_height*self.activity*np.sin(np.pi*u)**2 if f==swing else 0.
                    splay=.25*np.clip((self.stance_width-.118)/.08,0,1)*(1 if f==0 else -1)
                    fq=yaw_quat(yaw_of(root[3:])+splay+self.yaw_rate*self.step_seconds*factor)
                    feet.append(pose(fp,fq))
                else:feet.append(self.anchors[f].copy())
            hands=self.hands.copy();hands[:,:3]+=np.asarray(hand_vel)*min(tau,.10)
            ik_hands=hands.copy();ik_hands[:,:3]+=self.hand_correction+.5*(self.hands[:,:3]-measured[:,:3])
            for i in range(2):
                hands[i,3:]=compose(pose([0,0,0],rotation_quat(np.asarray(hand_angular[i])*min(tau,.10))),pose([0,0,0],hands[i,3:]))[3:]
                correction=self.orientation_correction[i]+.5*orientation_error(self.hands[i,3:],measured[i,3:])
                ik_hands[i,3:]=compose(pose([0,0,0],rotation_quat(correction)),pose([0,0,0],hands[i,3:]))[3:]
                # Full SE(3) bridge from measured pelvis to reference pelvis.
                # Sys0 executes relative joint geometry; world XY alone is not regulated.
                ik_hands[i]=compose(bridge_root,relative(actual,ik_hands[i]))
            previous=q.copy()
            solved=self.ik.solve(root,q,feet=feet,hands=ik_hands,iterations=12)
            velocity_limits=np.r_[np.full(12,5.),np.full(3,1.5),np.full(14,2.5)]
            q=previous+np.clip(solved-previous,-velocity_limits*self.dt,velocity_limits*self.dt)
            row=np.zeros(71);row[:36]=np.r_[root,q];rows.append(row)
            high.append(np.r_[root,hands.reshape(-1)])
        rows=np.stack(rows);high=np.stack(high)
        rows[:10,36:39]=np.diff(rows[:,:3],axis=0)/self.dt
        rows[:10,42:]=np.diff(rows[:,7:36],axis=0)/self.dt
        for i in range(10):rows[i,39:42]=orientation_error(rows[i+1,3:7],rows[i,3:7])/self.dt
        self.q=rows[0,7:36].copy()
        self.root[:2]=actual[:2]
        return MotionReference(rows[:10]),high[0]
