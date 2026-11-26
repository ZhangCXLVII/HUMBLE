"""User-owned demo lifecycle: record -> review -> save/discard, all external."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import os
import subprocess
import sys
import time
import numpy as np
from humble.tools.recording import EpisodeRecorder
from humble.tools.validate_data import check_episode

class DemoSession:
    def __init__(self,env,controller,*,dataset_id='teleop_v1',video=True,third_person=True):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',dataset_id):raise ValueError('Invalid dataset id')
        self.env=env;self.controller=controller;self.root=env.paths.dataset/'teleop'/dataset_id
        if env.robot.kind!='g1':self.root=self.root/env.robot.kind
        self.video=video;self.third_person=third_person;self.recorder=None;self.pending=None;self.last_saved=None;self.replay=None
        self.message='Ready';self.snapshot=None;self.snapshot_hash=None;self.counter=0
    @property
    def recording(self):return self.recorder is not None
    def start(self):
        if self.recording or self.pending:raise ValueError('Finish the current recording/review first')
        e=self.env;self.counter+=1;name=f'{time.time_ns()}-{self.counter:03d}'
        directory=self.root/e.scene/'staging'/name
        source=e.paths.scene_directory(e.scene,e.robot.kind)/'scene.mjb';digest=hashlib.sha256(source.read_bytes()).hexdigest()
        snapshot=e.paths.assets/'snapshots'/f'{digest}.mjb';snapshot.parent.mkdir(parents=True,exist_ok=True)
        if not snapshot.exists():shutil.copyfile(source,snapshot)
        self.snapshot=snapshot;self.snapshot_hash=digest
        self.controller.events=[];self.controller.log('record_start')
        self.recorder=EpisodeRecorder(e,directory,0,rgb=self.video,third_person=self.third_person,
                phase_names=self.controller.phase_names,include_world_eef=True,video_config=self.controller.settings)
        self.message='RECORDING'
    def append(self,high,reference,target,action,*,terminal=False):
        if self.recording:self.recorder.append(self.controller,high,reference,target,action,action_valid=not terminal)
    def stop(self,high,reference):
        if not self.recording:return
        if not self.recorder.rows:
            recorder=self.recorder;self.recorder=None;recorder.finish_video()
            destination=recorder.directory.parent.parent/'discarded'/recorder.directory.name
            destination.parent.mkdir(parents=True,exist_ok=True);recorder.directory.replace(destination)
            (destination/'episode.json').write_text(json.dumps({'review_status':'empty_recording','frames':0,'success':False})+'\n')
            self.message='No simulation frames recorded. Resume with P before recording.'
            return
        self.controller.log('record_stop');self.controller.done=True
        self.append(high,reference,np.zeros(self.env.robot.body_dof),np.zeros(self.env.robot.body_dof),terminal=True)
        recorder=self.recorder;self.recorder=None
        metadata=recorder.close(self.controller);self.controller.done=False
        metadata.update({'model_snapshot':str(self.snapshot.relative_to(self.env.paths.assets)),'model_sha256':self.snapshot_hash,
            'review_status':'pending','teleop_settings':self.controller.settings,'registered_interactions':[vars(x) for x in self.controller.task.interactions],
            'controller_source_sha256':hashlib.sha256((self.env.paths.robot_package(self.env.robot.kind)/('realmimic.py' if self.env.robot.kind=='g1' else 'controller.py')).read_bytes()).hexdigest()})
        if self.env.robot.kind=='g1':metadata['frozen_controller_sha256']=metadata['controller_source_sha256']
        (recorder.directory/'episode.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
        validation=check_episode(recorder.directory,self.env.paths)
        self.pending=recorder.directory;self.replay=dict(np.load(self.pending/'raw.npz'))
        self.message=f"Review: {metadata['frames']} frames / FK {validation['max_fk_position_error_m']:.2g} m"
    def decide(self,save):
        if not self.pending:return
        metadata=json.loads((self.pending/'episode.json').read_text());metadata['review_status']='saved_by_operator' if save else 'discarded_by_operator'
        (self.pending/'episode.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
        kind='episodes' if save else 'discarded';destination=self.pending.parent.parent/kind/self.pending.name;destination.parent.mkdir(parents=True,exist_ok=True)
        self.pending.replace(destination)
        if save:
            self.last_saved=destination
            index_file=destination.parent.parent/'collection.json';index=json.loads(index_file.read_text()) if index_file.exists() else {'scene':self.env.scene,'mode':'keyboard_mouse_teleop','attempts':[],'accepted':[]}
            rel=str(destination.relative_to(destination.parent.parent));index['attempts'].append({'path':rel,'success':metadata['success'],'frames':metadata['frames'],'source':'human_teleop'});index['accepted'].append(rel)
            tmp=index_file.with_suffix('.tmp');tmp.write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n');tmp.replace(index_file)
            if self.controller.settings.get('auto_export_lerobot_v3',True):self.export_async(destination)
        self.pending=None;self.replay=None;self.message=('Saved: ' if save else 'Discarded (recoverable): ')+str(destination)
        return destination
    def export_async(self,destination):
        """Keep data tooling out of the simulator and export after user save."""
        p=self.env.paths
        status=destination/'lerobot_export.json'
        status.write_text(json.dumps({'status':'queued'})+'\n')
        from humble.tools.setup import runtime_environment
        environment=runtime_environment(p);environment['OMP_NUM_THREADS']='1'
        log=p.runtime/'services'/('teleop-export-'+destination.name+'.console.log');log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('ab') as stream:
            subprocess.Popen([sys.executable,'-m','humble.cli','export','--episode',str(destination),'--status-file',str(status)],
                cwd=p.repo,env=environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
