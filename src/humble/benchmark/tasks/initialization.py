"""Seeded physical initializations. No state is edited after episode reset."""
import numpy as np
from humble.envs.motion.pose import yaw_quat, matrix


def randomize_initial_state(env,rng):
    c=env.config;d=env.data;m=env.model
    if c['type']=='box_stack':
        robot=np.array(c['robot_xy'])+rng.uniform([-.10,-.08],[.10,.08])
        yaw=c['robot_yaw']+rng.uniform(-.08,.08)
        for name,section,extent in [('source_box','source',[.09,.09]),('target_box','target',[.15,.12])]:
            xy=np.array(c[section]['xy'])+rng.uniform(-np.array(extent),extent)
            angle=rng.uniform(-.12,.12)
            adr=int(m.jnt_qposadr[m.joint('task/'+name+'_free').id])
            d.qpos[adr:adr+2]=xy;d.qpos[adr+3:adr+7]=yaw_quat(angle)
            c[section]['xy']=xy.tolist()
    else:
        initial=np.array(c['cart']['xy'])+rng.uniform([-.12,-.16],[.12,.16])
        cart_yaw=c['cart']['yaw']+rng.uniform(-.10,.10)
        rotation=matrix(yaw_quat(cart_yaw))[:2,:2]
        robot=initial+rotation@np.array([-.95+rng.uniform(-.05,.05),rng.uniform(-.04,.04)])
        if getattr(env.robot,'kind','g1')=='r1_pro':robot-=rotation@np.array([.35,0.])
        yaw=cart_yaw+rng.uniform(-.05,.05)
        c['cart']['xy']=initial.tolist();c['cart']['yaw']=float(cart_yaw)
        if c['wheel_mode']=='fixed':
            bid=m.body('task/cart').id;m.body_pos[bid,:2]=initial;m.body_quat[bid]=yaw_quat(cart_yaw)
            goal=initial+rotation@np.array([2.15+rng.uniform(-.15,.15),0.])
            goal_yaw=cart_yaw
        else:
            adr=int(m.jnt_qposadr[m.joint('cart/free').id]);d.qpos[adr:adr+2]=initial;d.qpos[adr+3:adr+7]=yaw_quat(cart_yaw)
            goal=np.array(c['corral']['xy'])+rng.uniform([-.15,-.15],[.15,.15])
            goal_yaw=c['corral']['yaw']+rng.uniform(-.10,.10)
        bid=m.body('task/corral').id;m.body_pos[bid,:2]=goal;m.body_quat[bid]=yaw_quat(goal_yaw)
        c['corral']['xy']=goal.tolist();c['corral']['yaw']=float(goal_yaw)
    d.qpos[env.robot.qpos_ids[:2]]=robot;d.qpos[env.robot.qpos_ids[3:7]]=yaw_quat(yaw)
    c['robot_xy']=robot.tolist();c['robot_yaw']=float(yaw)
    return {'robot_xy':robot.tolist(),'robot_yaw':float(yaw),'config':c}
