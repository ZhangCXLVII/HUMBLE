"""Validate immutable raw episodes, 50/10 Hz timing and independent EEF FK."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mujoco
from humble.envs.paths import WorkspacePaths
from humble.envs.robots.g1 import RobotMap
from humble.envs.controllers.geometry import pose, relative, orientation_error
from humble.envs.controllers.kinematics import quaternion_of_site


def check_episode(directory,paths=None):
    paths=paths or WorkspacePaths.discover();directory=Path(directory)
    metadata=json.loads((directory/'episode.json').read_text());a=dict(np.load(directory/'raw.npz'))
    n=metadata['frames'];m=len(metadata['object_names']);shapes={
        'sim_tick':(), 'sim_time':(), 'observation.state':(58,),
        'privileged.root_pose':(7,), 'privileged.joint_position':(29,),
        'privileged.robot_qvel':(35,), 'privileged.object_pose':(m,7),
        'privileged.object_velocity':(m,6), 'privileged.target_pose':(7,),
        'observation.eef_pose_pelvis':(2,7), 'action':(21,),
        'action.eef_target_pelvis':(2,7), 'contact':(6,),
        'contact_normal_force':(6,), 'debug.reference_window':(10,71),
        'debug.sys0_joint_target':(29,), 'debug.sys0_action':(29,)}
    if metadata.get('recording_mode')=='keyboard_mouse_teleop':
        shapes.update({'timestamp':(),'privileged.root_velocity_world':(6,),'privileged.joint_velocity':(29,),
            'observation.hand_position':(2,7),'observation.hand_velocity':(2,7),'action.hand_closure':(2,),
            'debug.hand_joint_target':(2,7),'debug.eef_pose_world':(2,7),'debug.eef_target_world':(2,7),
            'action.root_twist_world':(6,),'debug.teleop_goal_world':(2,7),'debug.teleop_root_goal_world':(7,),
            'debug.teleop_input':(4,),'debug.contact_lock_offsets':(2,7)})
    for key,shape in shapes.items():
        if a[key].shape!=(n,*shape):raise ValueError(f'{key}: {a[key].shape}, expected {(n,*shape)}')
    for key,value in a.items():
        if len(value)!=n or not np.isfinite(value).all():raise ValueError(f'Invalid rows: {key}')
    np.testing.assert_array_equal(a['sim_tick'],np.arange(n))
    np.testing.assert_allclose(a['sim_time'],a['sim_time'][0]+np.arange(n)/50,atol=1e-8,rtol=0)
    if 'timestamp' in a:np.testing.assert_allclose(a['timestamp'],np.arange(n)/50,atol=1e-10,rtol=0)
    if metadata['rgb_frames']:
        np.testing.assert_array_equal(a['rgb_frame_index'],np.arange(n)//5)
        np.testing.assert_allclose(a['rgb_timestamp'],(np.arange(n)//5)/10,atol=1e-10,rtol=0)
        if metadata['rgb_frames']!=(n-1)//5+1:raise ValueError('Incorrect 10 Hz RGB frame count')
    else:np.testing.assert_array_equal(a['rgb_frame_index'],np.full(n,-1))
    np.testing.assert_allclose(a['observation.state'][:,:29],a['privileged.joint_position'],atol=1e-6)
    np.testing.assert_allclose(a['observation.state'][:,29:],a['privileged.robot_qvel'][:,6:],atol=1e-6)
    np.testing.assert_array_equal(a['action'][:,7:].reshape(n,2,7),a['action.eef_target_pelvis'])
    if a['action_valid'][-1] or not a['action_valid'][:-1].all():raise ValueError('Incorrect terminal action alignment')
    for key in ['privileged.root_pose','privileged.object_pose','privileged.target_pose','observation.eef_pose_pelvis','action.eef_target_pelvis']+([k for k in ['debug.eef_pose_world','debug.eef_target_world'] if k in a]):
        np.testing.assert_allclose(np.linalg.norm(a[key][...,3:],axis=-1),1,atol=2e-6)
    model_file=paths.assets/metadata['model_snapshot']
    if hashlib.sha256(model_file.read_bytes()).hexdigest()!=metadata['model_sha256']:raise ValueError('Model snapshot checksum mismatch')
    model=mujoco.MjModel.from_binary_path(str(model_file));data=mujoco.MjData(model)
    overrides=np.load(directory/'model_overrides.npz');model.body_pos[:]=overrides['body_pos'];model.body_quat[:]=overrides['body_quat']
    robot=RobotMap(model,paths);sites=[model.site('robot/'+s+'_palm').id for s in ['left','right']]
    worst_position=0.;worst_rotation=0.
    # Every frame: reconstruct from root + 29 joints, independently of saved EEF.
    for i in range(n):
        data.qpos[robot.qpos_ids]=np.r_[a['privileged.root_pose'][i],a['privileged.joint_position'][i]]
        mujoco.mj_kinematics(model,data)
        for h,s in enumerate(sites):
            actual=relative(a['privileged.root_pose'][i],pose(data.site_xpos[s],quaternion_of_site(data,s)))
            saved=a['observation.eef_pose_pelvis'][i,h]
            worst_position=max(worst_position,float(np.linalg.norm(actual[:3]-saved[:3])))
            worst_rotation=max(worst_rotation,float(np.linalg.norm(orientation_error(actual[3:],saved[3:]))))
    if worst_position>1e-8 or worst_rotation>1e-7:raise ValueError(f'EEF FK mismatch: {worst_position} m, {worst_rotation} rad')
    result={'scene':metadata['scene'],'seed':metadata['seed'],'success':metadata['success'],'frames':n,
        'rgb_frames':metadata['rgb_frames'],'state_hz':50,'rgb_hz':10,'max_fk_position_error_m':worst_position,
        'max_fk_rotation_error_rad':worst_rotation,'all_raw_shapes_and_alignment_valid':True}
    (directory/'validation.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('episode',type=Path);args=parser.parse_args()
    print(json.dumps(check_episode(args.episode),indent=2))


if __name__=='__main__':main()
