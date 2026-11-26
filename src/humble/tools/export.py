"""Native-rate paired LeRobot v3 export, in the isolated data-validation env."""
import argparse
from contextlib import ExitStack
from itertools import zip_longest
import json
from pathlib import Path
import traceback
import numpy as np
import av
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from humble.envs.paths import WorkspacePaths


def schema(arrays):
    defaults={'timestamp','index','frame_index','episode_index','task_index'}
    return {key:{'dtype':str(array.dtype),'shape':tuple(array.shape[1:]) or (1,),'names':None}
            for key,array in arrays.items() if key not in defaults}


def frame_values(arrays,i,features):
    return {key:np.asarray(arrays[key][i]).reshape(feature['shape']).copy()
            for key,feature in features.items() if feature['dtype']!='video'}


def video_streams(source,metadata):
    streams=metadata.get('video_streams')
    if streams is not None:return streams
    return {'head_rgb':{'file':'head_rgb.mp4','frames':metadata['rgb_frames']}} if metadata.get('rgb_frames') else {}


def export_episodes(sources,destination):
    sources=[Path(s) for s in sources];root=Path(destination)
    if not sources:raise ValueError('No episodes selected')
    first=dict(np.load(sources[0]/'raw.npz'));features=schema(first)
    metadata=[json.loads((source/'episode.json').read_text()) for source in sources]
    signatures=[tuple(video_streams(source,meta)) for source,meta in zip(sources,metadata)]
    with_video=[s for s in signatures if s];streams=with_video[0] if with_video else ()
    if any(s!=streams for s in with_video):raise ValueError('Export videos with the same camera configuration together')
    scene=metadata[0]['scene']
    robots={m.get('robot','g1') for m in metadata}
    if len(robots)!=1:raise ValueError('Export different robot embodiments separately')
    robot_type='galaxea_r1_pro_a2_g1_grippers' if robots=={'r1_pro'} else 'unitree_g1_29dof_dex3_14dof'
    state=LeRobotDataset.create('local/'+scene+'-state-50hz',fps=50,features=features,
        root=root/'state_50hz',robot_type=robot_type,use_videos=False)
    rgb_keys=['sim_tick','sim_time','observation.state','observation.eef_pose_pelvis','action','action.eef_target_pelvis','phase','action_valid']
    rgb_keys += [k for k in ['observation.hand_position','observation.hand_velocity','action.hand_closure','action.root_twist_world'] if k in features]
    rgb_features={k:features[k] for k in rgb_keys}
    rgb_features['source_state_frame_index']={'dtype':'int64','shape':(1,),'names':None}
    image_keys={'head_rgb':'observation.images.head','third_person_rgb':'observation.images.third_person'}
    dimensions={}
    for source,meta in zip(sources,metadata):
        for name,stream in video_streams(source,meta).items():
            shape=(stream.get('height',480),stream.get('width',640),3)
            if name in dimensions and dimensions[name]!=shape:raise ValueError('Camera dimensions differ across episodes')
            dimensions[name]=shape
    for stream in streams:rgb_features[image_keys[stream]]={'dtype':'video','shape':dimensions[stream],'names':['height','width','channels']}
    video=LeRobotDataset.create('local/'+scene+'-rgb-10hz',fps=10,features=rgb_features,
        root=root/'rgb_10hz',robot_type=robot_type,use_videos=True,vcodec='h264',
        image_writer_threads=2,encoder_threads=2,video_backend='pyav') if streams else None
    mapping=[];rgb_episode=0
    try:
        for episode_index,(source,meta) in enumerate(zip(sources,metadata)):
            arrays=dict(np.load(source/'raw.npz'))
            if set(schema(arrays))!=set(features):raise ValueError('Episode schemas differ; export each scene/schema separately')
            for i in range(len(arrays['sim_tick'])):
                row=frame_values(arrays,i,features);row['task']=meta['config']['instruction'];state.add_frame(row)
            state.save_episode();count=0;available=video_streams(source,meta)
            if available:
                with ExitStack() as stack:
                    containers=[stack.enter_context(av.open(str(source/available[name]['file']))) for name in streams]
                    for j,decoded_frames in enumerate(zip_longest(*(c.decode(video=0) for c in containers))):
                        if any(frame is None for frame in decoded_frames):raise ValueError('RGB streams have different frame counts')
                        i=5*j
                        if i>=len(arrays['sim_tick']):raise ValueError('RGB extends beyond state archive')
                        row={k:np.asarray(arrays[k][i]).reshape(features[k]['shape']).copy() for k in rgb_keys}
                        row['source_state_frame_index']=np.array([i],dtype=np.int64)
                        for name,decoded in zip(streams,decoded_frames):row[image_keys[name]]=decoded.to_ndarray(format='rgb24')
                        row['task']=meta['config']['instruction'];video.add_frame(row);count+=1
                if count!=meta['rgb_frames']:raise ValueError('RGB frame count differs from metadata')
                video.save_episode()
            try:relative=str(source.relative_to(root))
            except ValueError:
                import os
                relative=os.path.relpath(source,root)
            mapping.append({'episode_index':episode_index,'state_episode_index':episode_index,'rgb_episode_index':rgb_episode if available else None,
                'source':relative,'seed':meta['seed'],'success':meta['success'],'state_frames':len(arrays['sim_tick']),'rgb_frames':count})
            if available:rgb_episode+=1
            print(json.dumps({'exported':scene,'episode':episode_index,'state_frames':len(arrays['sim_tick']),'rgb_frames':count,'cameras':list(available)}),flush=True)
    finally:
        state.finalize()
        if video is not None:video.finalize()
    provenance={'schema':'humble/paired-lerobot-v3/2','state_fps':50,'rgb_fps':10 if streams else None,
        'mapping':'RGB episode mapping is explicit; RGB frame j maps exactly to state frame 5*j in its corresponding episode',
        'robot':metadata[0].get('robot','g1'),'root_body':metadata[0].get('root_body','robot/pelvis'),
        'eef_frame':'current measured '+metadata[0].get('root_body','robot/pelvis')+'; pose xyz + quaternion wxyz','camera_keys':[image_keys[n] for n in streams],
        'policy_observation_allowlist':['observation.state','observation.hand_position','observation.hand_velocity','observation.eef_pose_pelvis','observation.images.head','task'],
        'third_person_is_policy_input':False,'privileged_columns_are_policy_inputs':False,'episodes':mapping}
    (root/'alignment.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    for path in [root/'state_50hz']+([root/'rgb_10hz'] if video else []):
        (path/'meta/collector.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    return provenance


def export_scene(root,*,include_failures=False):
    root=Path(root);collection=json.loads((root/'collection.json').read_text())
    if collection.get('quality_status','').startswith('legacy_') and not include_failures:raise ValueError('Legacy rigid-palm data is diagnostic only')
    paths=[x['path'] for x in collection['attempts']] if include_failures else collection['accepted']
    if not paths:raise ValueError('No accepted recordings; failed attempts are not successful demonstrations')
    return export_episodes([root/path for path in paths],root)


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-id',default='teleop_v1');p.add_argument('--scene');p.add_argument('--source',choices=['teleop','scripted_expert'],default='teleop')
    p.add_argument('--robot',choices=['g1','r1_pro'],default='g1')
    p.add_argument('--include-failures',action='store_true');p.add_argument('--episode',type=Path);p.add_argument('--status-file',type=Path);args=p.parse_args()
    status=args.status_file
    if status:status.write_text(json.dumps({'status':'exporting'})+'\n')
    try:
        if args.episode:result=export_episodes([args.episode],args.episode/'lerobot_v3')
        else:
            if not args.scene:raise ValueError('--scene is required for a collection export')
            if '/' in args.dataset_id or args.dataset_id.startswith('.'):raise ValueError('Invalid dataset id')
            root=WorkspacePaths.discover().dataset/args.source/args.dataset_id
            if args.robot!='g1':root=root/args.robot
            result=export_scene(root/args.scene,include_failures=args.include_failures)
        if status:status.write_text(json.dumps({'status':'complete','format':'LeRobot v3.0','episodes':len(result['episodes']),'path':'lerobot_v3'},indent=2)+'\n')
    except BaseException as exc:
        if status:status.write_text(json.dumps({'status':'error','message':str(exc),'raw_preserved':True},indent=2)+'\n')
        raise

if __name__=='__main__':main()
