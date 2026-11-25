"""Explicit palm contact and right-handed SE(3) task frames."""
import numpy as np
import mujoco
from humble.envs.scenes.geometry import add, fmt


def frame_sites(parent,name,position,quaternion,*,group=4,length=.055):
    p=np.asarray(position,float);q=np.asarray(quaternion,float)
    site=add(parent,'site',name=name,type='box',pos=p,quat=q,size=[.006,.004,.003],rgba=[1,1,1,.8],group=group)
    R=np.empty(9);mujoco.mju_quat2Mat(R,q);R=R.reshape(3,3)
    for i,(axis,color) in enumerate(zip('xyz',[[1,.15,.12,1],[.15,1,.2,1],[.15,.4,1,1]])):
        add(parent,'site',name=name+'/'+axis,type='capsule',fromto=[*p,*(p+R[:,i]*length)],
            size=[.0025],rgba=color,group=group)
    return site


def interaction_pair(parent,base_name,poses,*,clearance=.08,local_scale=1.):
    """Site pose is the desired palm pose; +Z points into the contacted object."""
    for side,(position,quaternion) in zip(['left','right'],poses):
        p=np.asarray(position,float);q=np.asarray(quaternion,float)
        frame_sites(parent,base_name+'_'+side,p,q)
        R=np.empty(9);mujoco.mju_quat2Mat(R,q)
        pre=p-R.reshape(3,3)[:,2]*clearance/local_scale
        frame_sites(parent,base_name+'_pre_'+side,pre,q,length=.035)
