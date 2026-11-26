"""Interactive replay of measured states. No controller or physics is run."""
from dataclasses import dataclass
import json
import time
import numpy as np
import mujoco
from mujoco.studio import app,launch_web,messages,plugin,sim,step_control,ux,viewer_protocol
from mujoco.studio.web import web_server
from mujoco.studio.dear_imgui import dear_imgui as ig
from humble.envs.paths import WorkspacePaths

from humble.envs.motion.pose import compose


@dataclass(frozen=True)
class ReplayCommand(messages.Event):
    kind:str
    value:int=0


@dataclass(frozen=True)
class ReplayStatus(messages.Snapshot):
    episode:int
    frame:int
    count:int
    elapsed:float
    phase:str
    success:bool
    left:tuple
    right:tuple
    fk_error:float


def catalog(paths,dataset_id,source='scripted_expert',robot=None):
    items=[]
    base=paths.dataset/source/dataset_id
    files=list(base.rglob('attempts/*/episode.json'))+list(base.rglob('episodes/*/episode.json'))
    for file in sorted(files):
        metadata=json.loads(file.read_text())
        if robot and metadata.get('robot','g1')!=robot:continue
        if (file.parent/'raw.npz').exists() and metadata.get('model_snapshot'):
            items.append((file.parent,metadata))
    if not items:raise FileNotFoundError('No recorded episodes to replay')
    return items

def apply_recorded_frame(env,raw,index):
    """Shared by saved replay and the teleop review UI. Never steps physics."""
    env.data.qpos[:]=raw['privileged.sim_qpos'][index];env.data.qvel[:]=raw['privileged.sim_qvel'][index]
    env.data.ctrl[:]=raw['privileged.sim_ctrl'][index];env.data.time=float(raw['sim_time'][index])
    from humble.envs.scenes.visuals import place_target_frames
    place_target_frames(env.model,raw['privileged.root_pose'][index],raw['action.eef_target_pelvis'][index])
    mujoco.mj_forward(env.model,env.data)


class ReplaySim(step_control.StepControl):
    def __init__(self,paths,items):
        super().__init__();self.paths=paths;self.items=items;self.episode=0;self.index=0;self.env=None
        self.next_tick=time.monotonic();self.last_report=0.;self.loop=True

    def model_path(self):
        return self.paths.assets/self.items[self.episode][1]['model_snapshot']

    @messages.handler(priority=0)
    def _on_post_model(self,event:messages.PostModelEvent):
        super()._on_post_model(event)
        from humble.envs.env import TaskEnv
        directory,metadata=self.items[self.episode]
        self.raw=dict(np.load(directory/'raw.npz'));self.metadata=metadata
        overrides=np.load(directory/'model_overrides.npz')
        event.model.body_pos[:]=overrides['body_pos'];event.model.body_quat[:]=overrides['body_quat']
        self.env=TaskEnv(metadata['scene'],paths=self.paths,model=event.model,data=event.data,robot=metadata.get('robot','g1'))
        self.env.config=metadata['config'];self.index=0;self.next_tick=time.monotonic();self.put_frame();self.report()

    def put_frame(self):
        apply_recorded_frame(self.env,self.raw,self.index)

    def report(self):
        if self.env is None:return
        from humble.envs.state import eef_pelvis
        actual=eef_pelvis(self.env);saved=self.raw['observation.eef_pose_pelvis'][self.index]
        error=float(np.max(np.linalg.norm(actual[:,:3]-saved[:,:3],axis=1)))
        self.handle.send_to_viewer(ReplayStatus(self.episode,self.index,len(self.raw['sim_tick']),float(self.env.data.time),
            self.metadata['phases'][int(self.raw['phase'][self.index])],self.metadata['success'],
            tuple(saved[0].tolist()),tuple(saved[1].tolist()),error))

    @messages.handler
    def on_command(self,event:ReplayCommand):
        if event.kind=='episode':
            self.episode=event.value;self.handle.dispatch(messages.LoadModelEvent(path=str(self.model_path())))
        elif event.kind=='seek' and self.env is not None:
            self.index=int(np.clip(event.value,0,len(self.raw['sim_tick'])-1));self.put_frame();self.report()

    @messages.handler(priority=0)
    def on_reset(self,event:messages.ResetEvent):
        if self.env is not None:self.index=0;self.put_frame();self.report()

    @messages.handler(priority=messages.Priority.INTERNAL)
    def _on_step(self,event:messages.StepEvent):
        if self.env is None:time.sleep(.003);return
        now=time.monotonic();single=self.step_control.consume_single_step_request()
        paused=self.step_control.get_pause_state()!=sim.PauseState.UNPAUSED
        if paused and not single:self.next_tick=now;time.sleep(.003)
        elif single or now>=self.next_tick:
            self.index=(self.index+1)%len(self.raw['sim_tick']);self.put_frame()
            self.next_tick=now+.02/max(.01,self.step_control.get_speed()/100)
        else:time.sleep(min(.003,self.next_tick-now))
        if now-self.last_report>.1:self.last_report=now;self.report()


class ReplayPanel(plugin.ViewerPlugin):
    def __init__(self,items):
        self.status=None;self.targets=True;self.camera=False
        self.names=[f"{m['scene']} | seed {m['seed']} | {'SUCCESS' if m['success'] else 'FAILED'}" for _,m in items]

    @messages.handler
    def on_status(self,event:ReplayStatus):self.status=event

    @messages.handler(priority=0)
    def on_model(self,event:messages.PostModelEvent):
        self.viewer.camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        self.viewer.camera.lookat[:]=[1.5,.2,.6];self.viewer.camera.distance=5.2;self.viewer.camera.azimuth=130;self.viewer.camera.elevation=-23
        self.viewer.vis_options.sitegroup[4]=1;self.viewer.vis_options.sitegroup[5]=1;self.viewer.vis_options.geomgroup[3]=0

    @messages.handler(priority=0)
    def on_gui(self,event:messages.BuildGuiEvent):
        ig.SetNextWindowPos(ig.Vec2(16,72),ig.Cond.FirstUseEver);ig.SetNextWindowSize(ig.Vec2(425,360),ig.Cond.FirstUseEver)
        expanded,_=ig.Begin('Recorded expert episodes')
        if expanded and self.status:
            s=self.status
            ig.Text('Measured-state replay | no physics/controller stepping')
            changed,value=ig.Combo('Episode',s.episode,self.names)
            if changed:self.viewer.send_to_sim(ReplayCommand('episode',value))
            changed,value=ig.SliderInt('Frame',s.frame,0,s.count-1)
            if changed:self.viewer.send_to_sim(ReplayCommand('seek',value))
            if ig.Button('Restart'):self.viewer.send_to_sim(ReplayCommand('seek',0))
            ig.SameLine()
            if ig.Button('Follow G1'):
                self.viewer.camera.type=mujoco.mjtCamera.mjCAMERA_TRACKING
                name='robot/pelvis' if mujoco.mj_name2id(self.viewer.model,mujoco.mjtObj.mjOBJ_BODY,'robot/pelvis')>=0 else 'robot/torso_link4'
                self.viewer.camera.trackbodyid=self.viewer.model.body(name).id
                self.viewer.camera.distance=2.8
            ig.SameLine()
            if ig.Button('Head RGB view'):
                self.viewer.camera.type=mujoco.mjtCamera.mjCAMERA_FIXED;self.viewer.camera.fixedcamid=self.viewer.model.camera('head_rgb').id
            ig.Text(f'Time {s.elapsed:.2f} s | phase: {s.phase}')
            ig.Text('Episode result: '+('SUCCESS' if s.success else 'FAILED / diagnostic'))
            ig.Text('EEF xyz relative to measured pelvis (meters)')
            ig.Text('Left : '+', '.join(f'{v:+.3f}' for v in s.left[:3]))
            ig.Text('Right: '+', '.join(f'{v:+.3f}' for v in s.right[:3]))
            ig.Text(f'FK reconstruction error: {s.fk_error:.3g} m')
            ig.Text('Frames: X red / Y green / Z blue = palm normal')
            changed,self.targets=ig.Checkbox('Show EEF targets / task goal',self.targets)
            if changed:self.viewer.vis_options.sitegroup[4]=int(self.targets)
            ig.TextWrapped('Space: pause/resume. Frame slider: seek. Simulation menu: speed. Cyan/magenta markers are commanded EEF poses.')
        ig.End()


def replay(dataset_id='teleop_v1',port=8082,open_browser=False,paths=None,source='teleop',robot=None):
    paths=paths or WorkspacePaths.discover();items=catalog(paths,dataset_id,source,robot);simulation=ReplaySim(paths,items)
    bind=web_server.bind_public_socket;web_server.bind_public_socket=lambda host,port=0:bind('127.0.0.1',port)
    settings=paths.runtime/'config/replay.ini';settings.parent.mkdir(parents=True,exist_ok=True)
    load,save,reset=ux.load_settings,ux.save_settings,ux.reset_config
    ux.load_settings=lambda ini_path='',def_theme=ux.GuiTheme.LIGHT:load(str(settings),def_theme)
    ux.save_settings=lambda theme,ini_path='':save(theme,str(settings))
    ux.reset_config=lambda ini_path='':reset(str(settings))
    configuration=viewer_protocol.ViewerConfig(title='HUMBLE - recorded expert data',gfx='web',http_port=port,open_browser=open_browser)
    launch_web.run(configuration,model_path=str(simulation.model_path()),plugins=[app.App(app.Config(show_options=False,show_inspector=False)),simulation,ReplayPanel(items)])
