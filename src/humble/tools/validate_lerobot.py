"""Official-reader round trip and native 50 Hz / 10 Hz cross-view checks."""
import argparse
import json
from pathlib import Path
import av
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from humble.envs.paths import WorkspacePaths


def check_scene(root):
    root=Path(root);alignment=json.loads((root/'alignment.json').read_text())
    state=LeRobotDataset('local/'+root.name+'-state-50hz',root=root/'state_50hz',video_backend='pyav')
    rgb=LeRobotDataset('local/'+root.name+'-rgb-10hz',root=root/'rgb_10hz',video_backend='pyav') if (root/'rgb_10hz').exists() else None
    assert state.fps==50 and (rgb is None or rgb.fps==10)
    assert state.num_episodes==len(alignment['episodes'])
    assert (rgb.num_episodes if rgb is not None else 0)==sum(m['rgb_frames']>0 for m in alignment['episodes'])
    state_offset=0;rgb_offset=0;reports=[]
    for mapping in alignment['episodes']:
        source=root/mapping['source'];a=dict(np.load(source/'raw.npz'));metadata=json.loads((source/'episode.json').read_text())
        n=len(a['sim_tick']);count=metadata['rgb_frames']
        # Read all numerical rows without decoding video at every 50 Hz tick.
        numerical=state.hf_dataset.select(range(state_offset,state_offset+n))
        for key in a:
            saved=np.asarray(numerical[key])
            original=a[key]
            if original.ndim==1:saved=saved.reshape(-1)
            np.testing.assert_allclose(saved,original,atol=2e-6,rtol=1e-6,err_msg=key)
        cameras=[]
        if count:
            assert mapping.get('rgb_episode_index',mapping['episode_index'])==len([r for r in reports if r['rgb_frames']])
            numeric_rgb=rgb.hf_dataset.select(range(rgb_offset,rgb_offset+count))
            indices=np.arange(count)*5
            np.testing.assert_array_equal(np.asarray(numeric_rgb['source_state_frame_index']).reshape(-1),indices)
            np.testing.assert_allclose(np.asarray(numeric_rgb['timestamp']).reshape(-1),a['timestamp'][indices],atol=2e-6)
            for key in ['sim_time','observation.eef_pose_pelvis','action','action.hand_closure']:
                if key not in a:continue
                saved=np.asarray(numeric_rgb[key]);original=a[key][indices]
                if original.ndim==1:saved=saved.reshape(-1)
                np.testing.assert_allclose(saved,original,atol=2e-6,rtol=1e-6,err_msg=key)
            streams=metadata.get('video_streams') or {'head_rgb':{'file':'head_rgb.mp4'}}
            for name,stream in streams.items():
                with av.open(str(source/stream['file'])) as video:
                    times=[float(frame.pts*frame.time_base) for frame in video.decode(video=0)]
                np.testing.assert_allclose(times,np.arange(count)/10,atol=1e-8)
                cameras.append('observation.images.head' if name=='head_rgb' else 'observation.images.third_person')
            for j in sorted({0,count//2,count-1}):
                sample=rgb[rgb_offset+j]
                for key in cameras:
                    shape=rgb.meta.features[key]['shape'];assert tuple(sample[key].shape)==(shape[2],shape[0],shape[1])
                assert tuple(sample['observation.eef_pose_pelvis'].shape)==(2,7)
        else:assert mapping.get('rgb_episode_index') is None
        reports.append({'episode_index':mapping['episode_index'],'seed':mapping['seed'],'success':mapping['success'],'state_frames':n,'rgb_frames':count,'cameras':cameras})
        state_offset+=n;rgb_offset+=count
    assert len(state)==state_offset and (len(rgb) if rgb is not None else 0)==rgb_offset
    result={'official_reader':'lerobot==0.4.4','format':'v3.0','state_hz':50,'rgb_hz':10 if rgb is not None else None,'all_rows_equal_raw':True,'video_pts_and_5_to_1_alignment_valid':True,'episodes':reports}
    (root/'validation.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-id',default='teleop_v1');p.add_argument('--scene');p.add_argument('--source',choices=['teleop','scripted_expert'],default='teleop');p.add_argument('--root',type=Path);p.add_argument('--robot',choices=['g1','r1_pro'],default='g1');a=p.parse_args()
    # Do not import the simulation collector in this isolated data environment.
    if a.root:root=a.root
    else:
        if not a.scene:p.error('--scene or --root is required')
        root=WorkspacePaths.discover().dataset/a.source/a.dataset_id
        if a.robot!='g1':root=root/a.robot
        root=root/a.scene
    print(json.dumps(check_scene(root),indent=2))


if __name__=='__main__':main()
