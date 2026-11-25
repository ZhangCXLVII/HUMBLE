"""Object-centric SE(3) interaction frames, reusable by scripts or source demos."""
import numpy as np
from humble.envs.controllers.geometry import pose, relative, compose, matrix
from humble.envs.controllers.kinematics import quaternion_of_site

class InteractionFrames:
    def __init__(self,env,body_name,site_prefix,clearance=.12):
        self.env=env;self.body=env.model.body(body_name).id;self.clearance=clearance
        self.sites=[env.model.site(site_prefix+'_'+side).id for side in ['left','right']]
        self.contact_offsets=np.stack([pose([0,0,0]),pose([0,0,0])])
    def object_pose(self):return pose(self.env.data.xpos[self.body].copy(),self.env.data.xquat[self.body].copy())
    def raw_measured(self):return np.stack([pose(self.env.data.site_xpos[s].copy(),quaternion_of_site(self.env.data,s)) for s in self.sites])
    def measured(self):return np.stack([compose(p,offset) for p,offset in zip(self.raw_measured(),self.contact_offsets)])
    def bind_contact(self,measured_palms):
        """Capture the achieved stable full SE(3) grasp, including compliance."""
        self.contact_offsets=np.stack([relative(p,hand) for p,hand in zip(self.raw_measured(),measured_palms)])
    def local(self):return np.stack([relative(self.object_pose(),p) for p in self.measured()])
    def adapt(self,object_pose=None,*,normal_offset=0.,mechanism_translation=None):
        object_pose=self.object_pose() if object_pose is None else object_pose
        targets=np.stack([compose(object_pose,p) for p in self.local()])
        if mechanism_translation is not None:targets[:,:3]+=matrix(object_pose[3:])@np.asarray(mechanism_translation)
        offset=np.broadcast_to(np.asarray(normal_offset,float),(2,))
        for i in range(2):targets[i,:3]+=matrix(targets[i,3:])[:,2]*offset[i]
        return targets
    def precontact(self):return self.adapt(normal_offset=-self.clearance)
