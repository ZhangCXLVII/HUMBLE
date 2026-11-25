"""Display saved pelvis-relative commands as world frame axes, without physics."""
import numpy as np
import mujoco
from humble.envs.controllers.geometry import compose, matrix


def place_target_frames(model,pelvis_world,eef_pelvis):
    for n,side in enumerate(['left','right']):
        target=compose(pelvis_world,eef_pelvis[n]);R=matrix(target[3:])
        name='debug/'+side+'_eef_target';site=model.site(name).id
        model.site_pos[site]=target[:3];model.site_quat[site]=target[3:]
        for i,axis in enumerate('xyz'):
            aid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,name+'/'+axis)
            if aid<0:continue  # Legacy snapshots have no target axes.
            model.site_pos[aid]=target[:3]+R[:,i]*.0275
            q=np.empty(4);mujoco.mju_quatZ2Vec(q,R[:,i])
            model.site_quat[aid]=q
