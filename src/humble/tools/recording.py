"""50 Hz raw archive with pelvis-relative EEFs and an isolated 10 Hz RGB sink."""
import json
from pathlib import Path
import subprocess
import sys
import hashlib
import numpy as np
import mujoco
from humble.envs.motion.pose import relative
from humble.envs.state import root_pose, eef_world, object_states, contacts, CONTACT_NAMES
from humble.benchmark.registry import PHASES


class EpisodeRecorder:
    def __init__(self,env,episode_dir,seed,*,rgb=True,third_person=False,phase_names=None,include_world_eef=False,video_config=None):
        self.env=env;self.directory=Path(episode_dir);self.directory.mkdir(parents=True,exist_ok=False)
        self.rows=[];self.seed=seed;self.video=None;self.renderer=None;self.rgb_count=0
        self.body_pos=env.model.body_pos.copy();self.body_quat=env.model.body_quat.copy()
        self.phase_names=tuple(phase_names or PHASES);self.include_world_eef=include_world_eef
        self.start_sim_time=float(env.data.time);self.streams={};self.video_config=video_config or {}
        if rgb:
            # Encoding dependencies live exclusively in runtime/envs/data.
            python=env.paths.runtime/('envs/data/Scripts/python.exe' if sys.platform=='win32' else 'envs/data/bin/python')
            script=env.paths.package/'tools/video_sink.py'
            self.video=subprocess.Popen([str(python),str(script),str(self.directory/'head_rgb.mp4'),'640','480','10'],stdin=subprocess.PIPE)
            self.streams['head_rgb']=self.video
            if third_person:self.streams['third_person_rgb']=subprocess.Popen([str(python),str(script),str(self.directory/'third_person_rgb.mp4'),'640','480','10'],stdin=subprocess.PIPE)
            env.model.vis.global_.offwidth=max(640,env.model.vis.global_.offwidth)
            env.model.vis.global_.offheight=max(480,env.model.vis.global_.offheight)
            self.renderer=mujoco.Renderer(env.model,height=480,width=640)
            self.options=mujoco.MjvOption();self.options.geomgroup[3]=0;self.options.sitegroup[4:]=0
            self.third_camera=mujoco.MjvCamera();self.third_camera.distance=self.video_config.get('third_person_distance_m',2.8)
            self.third_camera.azimuth=self.video_config.get('third_person_azimuth_deg',135.);self.third_camera.elevation=self.video_config.get('third_person_elevation_deg',-20.)

    def append(self,expert,high,reference,sys0_target,sys0_action,*,action_valid=True):
        e=self.env;root=root_pose(e);actual=eef_world(e)
        self.object_names=list(expert.task.objects) if hasattr(expert,'task') else e.object_names
        objects,velocities=object_states(e,self.object_names)
        flags,forces=contacts(e);k=len(self.rows)
        actual_local=np.stack([relative(root,p) for p in actual]);target_local=high.eef_pelvis.copy()
        # The high-level interface stored for learning uses pelvis-relative EEFs.
        # World root is a command/label; it is not an observation input.
        state=e.robot.state(e.data);n=e.robot.body_dof
        root_velocity=np.empty(6);mujoco.mj_objectVelocity(e.model,e.data,mujoco.mjtObj.mjOBJ_XBODY,e.model.body(e.robot.root_body_name).id,root_velocity,0)
        row={
            'sim_tick':np.int64(k),'sim_time':np.float64(e.data.time),
            'timestamp':np.float64(k*.02),
            'observation.state':np.r_[state[7:7+n],state[13+n:]].astype(np.float32),
            'privileged.root_pose':root,'privileged.joint_position':state[7:7+n].copy(),
            'privileged.root_velocity_world':np.r_[root_velocity[3:],root_velocity[:3]],'privileged.joint_velocity':state[13+n:].copy(),
            'privileged.robot_qvel':state[7+n:].copy(),
            'privileged.object_pose':objects,'privileged.object_velocity':velocities,
            'privileged.target_pose':e.goal().astype(np.float64),
            'observation.eef_pose_pelvis':actual_local,
            'action':high.as_vector(),
            'action.eef_target_pelvis':target_local,
            'action.root_twist_world':high.root_twist_world.copy(),
            'debug.sys0_joint_target':np.asarray(sys0_target).copy(),
            'debug.sys0_action':np.asarray(sys0_action).copy(),
            'debug.reference_window':reference.frames.copy(),
            'privileged.sim_qpos':e.data.qpos.copy(),'privileged.sim_qvel':e.data.qvel.copy(),
            'privileged.sim_ctrl':e.data.ctrl.copy(),
            'phase':np.int64(self.phase_names.index(expert.phase)),'contact':flags,'contact_normal_force':forces,
            'done':np.bool_(expert.done),'success':np.bool_(getattr(expert,'success',expert.phase=='success')),
            'action_valid':np.bool_(action_valid),'rgb_frame_index':np.int64(k//5 if self.renderer is not None else -1),'rgb_timestamp':np.float64((k//5)/10 if self.renderer is not None else -1.),
        }
        if e.robot.kind!='g1':
            row['observation.eef_pose_root']=actual_local.copy()
            row['action.eef_target_root']=target_local.copy()
            row['debug.joint_target']=np.asarray(sys0_target).copy()
            row['debug.joint_command']=np.asarray(sys0_action).copy()
        if self.include_world_eef:
            row['debug.eef_pose_world']=actual.copy()
            row['debug.eef_target_world']=high.world_targets(root)[1]
        row['debug.interaction_pose_pelvis']=np.stack([relative(root,p) for p in expert.frames()])
        row['debug.precontact_pose_pelvis']=np.stack([relative(root,p) for p in expert.frames(pre=True)])
        for key,value in expert.debug.items():row['debug.'+key]=np.asarray(value).copy()
        if e.hands.enabled:
            hand=e.hands.state(e.data)
            row.update({'observation.hand_position':hand['position'],'observation.hand_velocity':hand['velocity'],
                        'action.hand_closure':np.asarray(getattr(expert,'hand_closure',np.zeros(2))).copy(),
                        'debug.hand_joint_target':hand['target']})
        if e.brake.enabled:
            brake=e.brake.state();grip=e.hands.grasp_contacts(e.data,e.model.geom('cart/red_push_grip').id)
            row.update({'mechanism.handle_position':np.float64(brake['handle_position_m']),
                        'mechanism.handle_velocity':np.float64(brake['handle_velocity_mps']),
                        'mechanism.brake_engagement':np.float64(brake['engagement']),
                        'mechanism.wheel_brake_torque':brake['wheel_resisting_torque_nm'],
                        'contact.finger':grip['finger_contact'],'contact.finger_force':grip['finger_normal_force'],'contact.grasp':grip['grasp']})
        if self.renderer is not None and k%5==0:
            self.renderer.update_scene(e.data,camera='head_rgb',scene_option=self.options)
            self.video.stdin.write(self.renderer.render().tobytes());self.rgb_count+=1
            if 'third_person_rgb' in self.streams:
                self.third_camera.lookat[:]=root[:3]+[.30,0,.10]
                self.renderer.update_scene(e.data,camera=self.third_camera,scene_option=self.options)
                self.streams['third_person_rgb'].stdin.write(self.renderer.render().tobytes())
        self.rows.append(row)

    def finish_video(self):
        for name,video in self.streams.items():
            video.stdin.close()
            if video.wait()!=0:raise RuntimeError(name+' encoder failed')
        if self.renderer is not None:self.renderer.close()

    def close(self,expert):
        self.finish_video()
        arrays={key:np.stack([row[key] for row in self.rows]) for key in self.rows[0]}
        np.savez_compressed(self.directory/'raw.npz',**arrays)
        np.savez_compressed(self.directory/'model_overrides.npz',body_pos=self.body_pos,body_quat=self.body_quat)
        e=self.env
        m={'schema':'humble/raw/3','scene':e.scene,'robot':e.robot.kind,'root_body':e.robot.root_body_name,'seed':self.seed,'success':bool(getattr(expert,'success',expert.phase=='success')),
           'failure':expert.failure,'frames':len(self.rows),'control_hz':50,'rgb_hz':10,'rgb_frames':self.rgb_count,
           'config':e.config,'events':expert.events,'phases':list(self.phase_names),'contact_names':list(CONTACT_NAMES) if e.robot.kind=='g1' else ['left_gripper_object','right_gripper_object','base_ground','unused','object_ground','object_target'],
           'start_sim_time':self.start_sim_time,'video_streams':{name:{'fps':10,'width':640,'height':480,'frames':self.rgb_count,'file':name+'.mp4'} for name in self.streams},
           'recording_mode':getattr(expert,'mode','scripted_expert'),
           'joint_names':e.robot.meta['joint_names'],'object_names':self.object_names,
           'pose_convention':'xyz, quaternion wxyz; SI units',
           'eef_frame':'current measured '+e.robot.root_body_name+'; actual and target share this root at the same tick; eef_*_pelvis columns are legacy aliases of eef_*_root',
           'action_layout':'root world xyz+quat_wxyz (7), left target in current pelvis (7), right target in current pelvis (7)',
           'velocity_convention':('robot_qvel is native MuJoCo' if e.robot.kind=='g1' else 'robot_qvel is root world linear[3], angular[3], 18 joint velocities')+'; object_velocity is world linear then angular at body origin',
           'timing':'pre-step state and the command applied during the following 20 ms; terminal row has action_valid=false',
           'privileged_fields_are_policy_inputs':False,'mujoco':mujoco.__version__,
           'weight_sha256':hashlib.sha256((e.paths.weights/'policy.onnx').read_bytes()).hexdigest() if e.robot.kind=='g1' else None,
           'model_build_id':json.loads((e.paths.scene_directory(e.scene,e.robot.kind)/'manifest.json').read_text())['build_id'],
           'camera':json.loads((e.paths.scene_directory(e.scene,e.robot.kind)/'manifest.json').read_text())['camera'],
           'interaction':json.loads((e.paths.scene_directory(e.scene,e.robot.kind)/'manifest.json').read_text())['interaction'],
           'palm_axes':{'x':'towards fingertips','y':'completes right-handed frame','z':'outward palm contact normal'},
           'interaction_axes':{'x':'cart forward for pushing; box downward for carrying','z':'required palm normal, pointing into the contacted object'},
           'interaction_sites':[e.model.site(s).name for s in expert.sites],
           'hands':e.hands.settings if e.hands.enabled else None,
           'hand_joint_names':[e.model.joint(j).name for j in e.hands.joints] if e.hands.enabled else [],
           'grasp_contact_offsets':expert.interaction.contact_offsets.tolist() if hasattr(expert,'interaction') else None,
           'body_controller_dof':e.robot.body_dof,'hand_controller_dof':len(e.hands.joints) if e.hands.enabled else 0,
           'hand_dof_per_side':len(e.hands.joints)//2 if e.hands.enabled else 0,'controller':e.robot.controller_name,
           'brake_control':'passive handle position -> continuous wheel resisting friction/damping; no expert brake switch',
           'metrics':e.metrics()}
        if e.robot.kind!='g1':
            m['palm_axes']={'x':'jaw opening direction','y':'completes right-handed frame','z':'gripper approach direction'}
            m['legacy_debug_aliases']='debug.sys0_* alias native joint servo commands for schema compatibility; no RealMimic policy is used by R1 Pro'
        (self.directory/'episode.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
        return m
