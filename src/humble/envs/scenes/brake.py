"""Spring-handle dead-man wheel brake, with smooth resisting friction/damping."""
import numpy as np
from humble.envs.controllers.geometry import smoothstep

class DeadManBrake:
    def __init__(self,model,data,config):
        self.model=model;self.data=data;self.config=config.get('brake');self.enabled=bool(self.config) and any(model.joint(i).name=='cart/handle_press' for i in range(model.njnt))
        if not self.enabled:return
        self.joint=model.joint('cart/handle_press').id;self.qpos=int(model.jnt_qposadr[self.joint]);self.dof=int(model.jnt_dofadr[self.joint])
        names=[model.joint(i).name for i in range(model.njnt)]
        self.wheels=np.array([model.jnt_dofadr[model.joint(n).id] for n in names if n.startswith('cart/wheel_') and n.endswith('_roll')])
        self.base_friction=model.dof_frictionloss[self.wheels].copy();self.base_damping=model.dof_damping[self.wheels].copy();self.engagement=1.
        self.casters=np.array([model.jnt_dofadr[model.joint(n).id] for n in names if n.startswith('cart/caster_') and n.endswith('_yaw')])
        self.caster_friction=model.dof_frictionloss[self.casters].copy()

    def reset(self):
        if self.enabled:self.engagement=1.;self.apply(0.)

    def apply(self,dt):
        if not self.enabled:return
        c=self.config;travel=float(self.data.qpos[self.qpos])
        released=smoothstep((travel-c['release_onset_m'])/(c['fully_released_m']-c['release_onset_m']))
        target=1.-released;alpha=1-np.exp(-dt/c['response_seconds']) if dt else 1.
        self.engagement+=alpha*(target-self.engagement)
        self.model.dof_frictionloss[self.wheels]=self.base_friction+self.engagement*c['wheel_brake_torque_nm']
        self.model.dof_damping[self.wheels]=self.base_damping+self.engagement*c['wheel_brake_damping']
        self.model.dof_frictionloss[self.casters]=self.caster_friction+self.engagement*c.get('caster_brake_torque_nm',0.)

    def state(self):
        if not self.enabled:return {}
        return {'handle_position_m':float(self.data.qpos[self.qpos]),'handle_velocity_mps':float(self.data.qvel[self.dof]),'engagement':float(self.engagement),'released':bool(self.engagement<.1),'wheel_velocity_radps':self.data.qvel[self.wheels].copy(),'wheel_resisting_torque_nm':self.model.dof_frictionloss[self.wheels].copy()}
