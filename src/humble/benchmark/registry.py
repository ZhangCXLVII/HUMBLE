"""The only task-specific surface needed by the generic teleop tool."""
from dataclasses import dataclass
import numpy as np
from humble.envs.controllers.geometry import pose
from humble.envs.controllers.kinematics import quaternion_of_site

PHASES=('idle','approach','contact','grasp','press','manipulate','dock','release','retreat','success')

@dataclass(frozen=True)
class Interaction:
    name:str
    object_body:str
    frame_body:str
    sites:tuple[str,str]
    contact_geom:str|None=None

class TaskInterface:
    def __init__(self,env,interactions,objects=None,success_predicate=None,phases=PHASES):
        self.env=env;self.interactions=tuple(interactions);self.objects=tuple(objects or env.object_names)
        self.success_predicate=success_predicate or (lambda e:e.info()['is_success'])
        self.phases=tuple(phases)
        if not self.interactions:raise ValueError('Register at least one interaction')
        for body in self.objects:env.model.body(body)
        for interaction in self.interactions:
            env.model.body(interaction.object_body);env.model.body(interaction.frame_body)
            for site in interaction.sites:env.model.site(site)
    def frame(self,index):
        b=self.env.model.body(self.interactions[index].frame_body).id
        return pose(self.env.data.xpos[b].copy(),self.env.data.xquat[b].copy())
    def poses(self,index,pre=False):
        result=[]
        for name in self.interactions[index].sites:
            s=self.env.model.site(name).id
            p=pose(self.env.data.site_xpos[s].copy(),quaternion_of_site(self.env.data,s))
            if pre:p[:3]-=self.env.data.site_xmat[s].reshape(3,3)[:,2]*.12
            result.append(p)
        return np.stack(result)
    def success(self):return bool(self.success_predicate(self.env))

def registered_task(env):
    """Read task registration; new tasks only add this small config block."""
    definitions=env.config.get('teleop',{}).get('interactions',[])
    if not definitions:raise ValueError(f'{env.scene}: register teleop.interactions in the task config')
    interactions=[Interaction(d['name'],d['object_body'],d.get('frame_body',d['object_body']),tuple(d['sites']),d.get('contact_geom')) for d in definitions]
    return TaskInterface(env,interactions)
