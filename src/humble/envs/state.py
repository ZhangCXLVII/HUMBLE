"""Privileged extraction for the expert and archive, never a visual-policy input."""
import numpy as np
import mujoco
from humble.envs.motion.pose import pose, relative
from humble.envs.motion.pose import quaternion_of_site


CONTACT_NAMES=('left_hand_object','right_hand_object','left_foot_ground','right_foot_ground','object_ground','object_target')


def eef_world(env):
    return np.stack([pose(env.data.site('robot/'+side+'_palm').xpos.copy(),quaternion_of_site(env.data,env.model.site('robot/'+side+'_palm').id)) for side in ['left','right']])


def root_pose(env):
    return env.robot.state(env.data)[:7].copy()


def eef_pelvis(env,world=None):
    root=root_pose(env)
    return np.stack([relative(root,p) for p in eef_world(env) if world is None]) if world is None else np.stack([relative(root,p) for p in world])


def contacts(env):
    m,d=env.model,env.data;flags=np.zeros(6,bool);forces=np.zeros(6)
    cart=env.scene.startswith('cart');obj=set(np.flatnonzero(m.body_rootid==env.object_ids[0])) if cart else {env.object_ids[0]}
    target=env.object_ids[1] if not cart else m.body('task/corral').id
    for i,c in enumerate(d.contact[:d.ncon]):
        a,b=int(c.geom1),int(c.geom2);ba,bb=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
        na,nb=m.geom(a).name,m.geom(b).name;indices=[]
        for side,n in [('left',0),('right',1)]:
            if cart:
                def hand_geom(n):return n=='robot/'+side+'_hand_collision' or n.startswith('dex3/'+side+'_hand_') or n=='dex3/'+side+'/palm_collision' or n.startswith('r1/'+side+'_gripper')
                hand_object=(hand_geom(na) and nb=='cart/red_push_grip') or (hand_geom(nb) and na=='cart/red_push_grip')
            else:
                hand_object=((na=='robot/'+side+'_hand_collision' or na.startswith('dex3/'+side) or na.startswith('r1/'+side+'_gripper')) and bb in obj) or ((nb=='robot/'+side+'_hand_collision' or nb.startswith('dex3/'+side) or nb.startswith('r1/'+side+'_gripper')) and ba in obj)
            if hand_object:indices.append(n)
            if (side+'_foot' in na and bb==0) or (side+'_foot' in nb and ba==0):indices.append(n+2)
        if getattr(env.robot,'kind','g1')=='r1_pro' and ((na.startswith('r1/wheel_motor') and bb==0) or (nb.startswith('r1/wheel_motor') and ba==0)):indices.append(2)
        if (ba in obj and bb==0) or (bb in obj and ba==0):indices.append(4)
        if (ba in obj and bb==target) or (bb in obj and ba==target):indices.append(5)
        if indices:
            wrench=np.zeros(6);mujoco.mj_contactForce(m,d,i,wrench)
            for n in indices:flags[n]=True;forces[n]+=max(0.,wrench[0])
    return flags,forces


def object_states(env,objects=None):
    poses=[];velocities=[]
    bodies=env.object_ids if objects is None else [env.model.body(name).id for name in objects]
    for bid in bodies:
        # XBODY is centered on the body origin; MuJoCo returns angular then linear.
        velocity=np.zeros(6)
        mujoco.mj_objectVelocity(env.model,env.data,mujoco.mjtObj.mjOBJ_XBODY,bid,velocity,0)
        poses.append(pose(env.data.xpos[bid].copy(),env.data.xquat[bid].copy()))
        velocities.append(np.r_[velocity[3:],velocity[:3]])
    return np.stack(poses),np.stack(velocities)
