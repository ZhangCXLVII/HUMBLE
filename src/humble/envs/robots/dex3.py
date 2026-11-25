"""14 independent position servos; no finger enters the 29D body controller."""
import tomllib
import numpy as np
from humble.envs.controllers.geometry import smoothstep

FINGERS=('thumb_0','thumb_1','thumb_2','middle_0','middle_1','index_0','index_1')

class Dex3Controller:
    def __init__(self,model,paths):
        self.model=model;self.settings=tomllib.loads((paths.configs/'dex3.toml').read_text())
        names=['dex3/'+side+'_hand_'+finger+'_joint' for side in ['left','right'] for finger in FINGERS]
        self.enabled=all(model.joint(n).id>=0 for n in names) if any(model.joint(j).name.startswith('dex3/') for j in range(model.njnt)) else False
        if not self.enabled:return
        self.joints=np.array([model.joint(n).id for n in names]);self.qpos=model.jnt_qposadr[self.joints];self.dofs=model.jnt_dofadr[self.joints]
        self.actuators=np.array([model.actuator(n).id for n in names]);self.open=np.r_[self.settings['left_open'],self.settings['right_open']];self.closed=np.r_[self.settings['left_closed'],self.settings['right_closed']]
        self.closure=np.zeros(2);self.target=self.open.copy()

    def reset(self,data):
        if not self.enabled:return
        self.closure[:]=0;self.target=self.open.copy();data.qpos[self.qpos]=self.open;data.ctrl[self.actuators]=self.target

    def command(self,closure,dt=.02):
        if not self.enabled:return
        wanted=np.broadcast_to(np.asarray(closure,float),(2,));rate=dt/self.settings['close_seconds']
        self.closure+=np.clip(wanted-self.closure,-rate,rate)
        u=np.repeat(smoothstep(self.closure),7);self.target=self.open+u*(self.closed-self.open)

    def apply(self,data):
        if self.enabled:data.ctrl[self.actuators]=self.target

    def state(self,data):
        return {'position':data.qpos[self.qpos].reshape(2,7).copy(),'velocity':data.qvel[self.dofs].reshape(2,7).copy(),'target':self.target.reshape(2,7).copy(),'closure':self.closure.copy()} if self.enabled else {}

    def grasp_contacts(self,data,handle_geom):
        """Actual finger/bar contacts and opposing normals; never inferred from commands."""
        import mujoco
        mask=np.zeros((2,3),bool);force=np.zeros((2,3));patches=[[[],[],[]],[[],[],[]]]
        for i,c in enumerate(data.contact[:data.ncon]):
            a,b=int(c.geom1),int(c.geom2)
            if handle_geom not in [a,b]:continue
            other=b if a==handle_geom else a;name=self.model.geom(other).name
            for h,side in enumerate(['left','right']):
                if not name.startswith('dex3/'+side+'_hand_'):continue
                for f,finger in enumerate(['thumb','middle','index']):
                    if finger in name:
                        wrench=np.empty(6);mujoco.mj_contactForce(self.model,data,i,wrench)
                        magnitude=max(0.,wrench[0]);force[h,f]+=magnitude
                        if magnitude>.1:
                            mask[h,f]=True;patches[h][f].append(c.frame[:3].copy()*(1 if a==handle_geom else -1))
        opposition=np.zeros(2,bool)
        for h in range(2):
            for f in [1,2]:
                # Inspect individual patches. Averaging normals can cancel the
                # two sides of a curved finger that already wraps around a bar.
                if any(n@m<-.25 for n in patches[h][0] for m in patches[h][f]):opposition[h]=True
        grasp=mask[:,0]&mask[:,1:].any(axis=1)&opposition
        return {'finger_contact':mask,'finger_normal_force':force,'opposing_contact':opposition,'grasp':grasp}
