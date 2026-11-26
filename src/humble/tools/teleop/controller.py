"""Input-to-SE(3) references only. No joint commands, forces or constraints."""
import time
import tomllib
import numpy as np
from humble.envs.contracts import RootEEFReference
from humble.envs.motion.pose import pose, matrix, compose, relative, rotation_quat, yaw_quat, yaw_of, interpolate, orientation_error
from humble.envs.state import root_pose, eef_world
from humble.envs.motion.trajectory import pose_errors
from humble.benchmark.registry import registered_task

class TaskSpaceTeleop:
    def __init__(self,env,settings=None,task=None):
        self.env=env;self.settings=settings or tomllib.loads((env.paths.teleop_config).read_text())
        self.settings=dict(self.settings)
        if getattr(env.robot,'kind','g1')=='r1_pro':
            for key in ['body_speed_mps','body_yaw_speed_radps']:self.settings[key]=env.robot.settings[key]
            self.settings['pelvis_min_height_m']=env.robot.settings['root_min_height_m']
            self.settings['pelvis_max_height_m']=env.robot.settings['root_max_height_m']
        self.task=task or registered_task(env);self.phase_names=self.task.phases
        self.mode='keyboard_mouse_teleop';self.phase='idle';self.failure=None;self.done=False;self.events=[]
        self.active=0;self.interaction_index=0;self.bimanual=False;self.shift=False;self.follow_pelvis=True
        self.locked=False;self.lock_offsets=None;self.lock_adjustment=pose([0,0,0]);self.last_input=time.monotonic()
        self.keys=np.zeros(4);self.hand_closure=np.zeros(2);self.debug={}
        self.root_target=root_pose(env);self.hands_goal=eef_world(env);self.hands_filtered=self.hands_goal.copy();self.last_pelvis=self.root_target.copy()
        self.time=float(env.data.time);self.input_sequence=0
        self.group_active=False;self.group_hand=0;self.group_offsets=None
        self.was_translating=False
    @property
    def sites(self):return [self.env.model.site(n).id for n in self.task.interactions[self.interaction_index].sites]
    @property
    def success(self):return self.task.success()
    def frames(self,pre=False):return self.task.poses(self.interaction_index,pre=pre)
    def log(self,kind,**fields):self.events.append({'time':float(self.env.data.time),'kind':kind,**fields})
    def set_keys(self,forward,left,yaw,height,shift=False):
        self.keys=np.clip([forward,left,yaw,height],-1,1);self.shift=shift;self.last_input=time.monotonic()
    def select(self,side):
        self.active=int(side);self.group_active=False;self.log('selected_hand',side=self.active)
    def ensure_group(self,enabled):
        if enabled and (not self.group_active or self.group_hand!=self.active):
            self.hands_goal=self.hands_filtered.copy();anchor=self.hands_filtered[self.active]
            self.group_offsets=np.stack([relative(anchor,p) for p in self.hands_filtered]);self.group_hand=self.active
        self.group_active=enabled
    def set_phase(self,name):
        if name not in self.phase_names:raise ValueError(name)
        self.phase=name;self.log('phase',phase=name)
    def toggle_hand(self):
        self.set_hand(self.hand_closure[self.active]<=.5)
    def set_hand(self,closed):
        hands=range(2) if self.shift or self.bimanual else [self.active]
        value=1. if closed else 0.
        for h in hands:self.hand_closure[h]=value
        self.log('hand_closure',value=self.hand_closure.tolist())
    def toggle_lock(self):
        self.locked=not self.locked;self.lock_adjustment=pose([0,0,0])
        actual=eef_world(self.env);self.hands_goal=actual.copy();self.hands_filtered=actual.copy()
        if self.locked:
            frame=self.task.frame(self.interaction_index);self.lock_offsets=np.stack([relative(frame,p) for p in actual])
            self.log('contact_lock_on',interaction=self.interaction_index,offsets=self.lock_offsets.tolist())
        else:self.log('contact_lock_off')
        self.group_active=False
    def match_interaction(self,*,pre=False,orientation_only=False):
        if self.locked:self.toggle_lock()
        targets=self.frames(pre)
        both=self.shift or self.bimanual;self.ensure_group(both)
        old=self.hands_goal[self.active].copy();wanted=targets[self.active].copy()
        if orientation_only:wanted[:3]=old[:3]
        transform=compose(wanted,relative(old,pose([0,0,0])))
        for h in (range(2) if both else [self.active]):self.hands_goal[h]=compose(transform,self.hands_goal[h])
        self.log('match_interaction',pre=pre,orientation_only=orientation_only)
    def sync_targets(self):
        self.root_target=root_pose(self.env);self.hands_goal=eef_world(self.env);self.hands_filtered=self.hands_goal.copy()
        self.last_pelvis=self.root_target.copy();self.group_active=False;self.was_translating=False
        if self.locked:self.locked=False;self.toggle_lock()
        self.log('sync_targets')
    def pointer(self,dx=0.,dy=0.,wheel=0.,*,alt=False,shift=False,azimuth=135.):
        if not np.isfinite([dx,dy,wheel,azimuth]).all():
            self.log('ignored_invalid_pointer');return False
        s=self.settings;dx=float(np.clip(dx,-120,120));dy=float(np.clip(dy,-120,120));wheel=float(np.clip(wheel,-5,5))
        self.input_sequence+=1;both=shift or self.shift or self.bimanual or self.locked
        self.ensure_group(both)
        az=np.deg2rad(azimuth);right=np.array([np.sin(az),-np.cos(az),0]);forward=np.array([np.cos(az),np.sin(az),0])
        translation=(dx*right-dy*forward)*s['hand_drag_m_per_pixel']+np.array([0,0,wheel*s['hand_wheel_m_per_step']]) if not alt else np.zeros(3)
        rotation=np.array([wheel*s['roll_rad_per_step'],-dy*s['rotation_rad_per_pixel'],-dx*s['rotation_rad_per_pixel']]) if alt else np.zeros(3)
        if self.locked:
            frame=self.task.frame(self.interaction_index);self.lock_adjustment[:3]+=matrix(frame[3:]).T@translation
            self.lock_adjustment[3:]=compose(pose([0,0,0],rotation_quat(rotation)),pose([0,0,0],self.lock_adjustment[3:]))[3:]
            length=np.linalg.norm(self.lock_adjustment[:3]);limit=s['lock_max_translation_m']
            if length>limit:self.lock_adjustment[:3]*=limit/length
            vector=orientation_error(self.lock_adjustment[3:],[1.,0,0,0]);angle=np.linalg.norm(vector)
            if angle>s['lock_max_rotation_rad']:self.lock_adjustment[3:]=rotation_quat(vector*s['lock_max_rotation_rad']/angle)
            return
        if not alt:
            # A translation must not repeatedly multiply the current rotation.
            # Cubing a slightly non-unit quaternion per mouse event eventually
            # underflows/overflows during a continuous drag.
            for h in (range(2) if both else [self.active]):self.hands_goal[h,:3]+=translation
            return
        selected=self.hands_goal[self.active].copy()
        q_world=compose(pose([0,0,0],rotation_quat([0,0,rotation[2]])),pose([0,0,0],selected[3:]))[3:]
        new_q=compose(pose([0,0,0],q_world),pose([0,0,0],rotation_quat(rotation[:2].tolist()+[0.])))[3:]
        # Apply one rigid transform about the selected palm; the inter-hand SE(3)
        # relation is exactly preserved in bimanual mode.
        delta_q=compose(pose([0,0,0],new_q),relative(pose([0,0,0],selected[3:]),pose([0,0,0])))[3:]
        for h in (range(2) if both else [self.active]):
            self.hands_goal[h,:3]=selected[:3]+translation+matrix(delta_q)@(self.hands_goal[h,:3]-selected[:3])
            self.hands_goal[h,3:]=compose(pose([0,0,0],delta_q),pose([0,0,0],self.hands_goal[h,3:]))[3:]
    def predict(self,dt=.02):
        e=self.env;s=self.settings;actual=root_pose(e);measured=eef_world(e);self.time=float(e.data.time)
        keys=self.keys.copy() if time.monotonic()-self.last_input<s['input_timeout_seconds'] else np.zeros(4)
        R=matrix(yaw_quat(yaw_of(actual[3:])));v=R@np.array([keys[0],keys[1],0])*s['body_speed_mps'];omega=keys[2]*s['body_yaw_speed_radps']
        speed=np.linalg.norm(v[:2]);limit=s['body_speed_mps']
        if speed>limit:v*=limit/speed
        twist=np.r_[v[:2],keys[3]*s['pelvis_height_speed_mps'],0.,0.,omega]
        self.root_target[:2]+=v[:2]*dt;self.root_target[2]=np.clip(self.root_target[2]+keys[3]*s['pelvis_height_speed_mps']*dt,s['pelvis_min_height_m'],s['pelvis_max_height_m'])
        self.root_target[3:]=yaw_quat(yaw_of(self.root_target[3:])+omega*dt)
        # Keyboard locomotion is a velocity command. On key release, anchor XY
        # to the measured stance instead of stepping forever after an old world
        # waypoint that the frozen, root-relative tracker cannot regulate.
        translating=np.linalg.norm(v)>.001
        if not translating and self.was_translating:self.root_target[:2]=actual[:2]
        self.was_translating=translating
        lag=self.root_target[:2]-actual[:2];norm=np.linalg.norm(lag)
        if norm>s['max_body_tracking_lead_m']:self.root_target[:2]=actual[:2]+lag*s['max_body_tracking_lead_m']/norm
        if self.locked:
            anchor=self.task.frame(self.interaction_index);adjusted=compose(anchor,self.lock_adjustment)
            # A bounded velocity lead lets the body push through an actual
            # grasp. The baseline always follows the measured interaction frame.
            adjusted[:3]+=twist[:3]*s['lock_body_lead_seconds']
            adjusted[3:]=compose(pose([0,0,0],yaw_quat(omega*s['lock_body_lead_seconds'])),pose([0,0,0],adjusted[3:]))[3:]
            self.hands_goal=np.stack([compose(adjusted,p) for p in self.lock_offsets])
        elif self.follow_pelvis:
            for h in range(2):self.hands_goal[h]=compose(actual,relative(self.last_pelvis,self.hands_goal[h]))
        self.last_pelvis=actual.copy()
        group=self.locked or self.shift or self.bimanual
        self.ensure_group(group)
        if group:
            # Filter one rigid bimanual frame, never the two hands separately.
            # This preserves the captured inter-hand SE(3) even during SLERP.
            before=self.hands_filtered.copy();goal=self.hands_goal[self.active].copy()
            tracking=goal[:3]-measured[self.active,:3];length=np.linalg.norm(tracking)
            if length>s['max_hand_tracking_lead_m']:goal[:3]=measured[self.active,:3]+tracking*s['max_hand_tracking_lead_m']/length
            distance=max(np.linalg.norm(p[:3]-q[:3]) for p,q in zip(before,self.hands_goal))
            angle=max(np.linalg.norm(orientation_error(q[3:],p[3:])) for p,q in zip(before,self.hands_goal))
            u=min(1.,s['hand_speed_mps']*dt/max(distance,1e-9),s['hand_rotation_speed_radps']*dt/max(angle,1e-9))
            anchor=interpolate(before[self.active],goal,u)
            self.hands_filtered=np.stack([compose(anchor,p) for p in self.group_offsets])
        for h in range(2):
            if group:continue
            goal=self.hands_goal[h].copy();tracking=goal[:3]-measured[h,:3];length=np.linalg.norm(tracking)
            if length>s['max_hand_tracking_lead_m']:goal[:3]=measured[h,:3]+tracking*s['max_hand_tracking_lead_m']/length
            old=self.hands_filtered[h];dist=np.linalg.norm(goal[:3]-old[:3]);angle=np.linalg.norm(orientation_error(goal[3:],old[3:]))
            linear=min(1.,s['hand_speed_mps']*dt/max(dist,1e-9));angular=min(1.,s['hand_rotation_speed_radps']*dt/max(angle,1e-9))
            new=interpolate(old,goal,angular);new[:3]=old[:3]+linear*(goal[:3]-old[:3]);self.hands_filtered[h]=new
        p,r=pose_errors(measured,self.hands_filtered);self.debug={'eef_tracking_position_error':p,'eef_tracking_orientation_error':r,'teleop_goal_world':self.hands_goal.copy(),'teleop_root_goal_world':self.root_target.copy(),'teleop_lock':np.bool_(self.locked),'teleop_active_hand':np.int64(self.active),'teleop_bimanual':np.bool_(group),'teleop_input':keys.copy(),'teleop_input_sequence':np.int64(self.input_sequence),'interaction_anchor_world':self.task.frame(self.interaction_index),'lock_adjustment':self.lock_adjustment.copy(),'contact_lock_offsets':self.lock_offsets.copy() if self.lock_offsets is not None else np.stack([pose([0,0,0]),pose([0,0,0])])}
        walking=translating or abs(omega)>.001
        return RootEEFReference.from_world(self.root_target,self.hands_filtered,actual,walking=walking,root_twist_world=twist)
