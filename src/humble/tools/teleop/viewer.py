"""Keyboard/mouse frontend for the existing Studio viewer and TaskEnv."""
from dataclasses import dataclass
import time
import tomllib
import numpy as np
import mujoco
from mujoco.studio import app,messages,plugin,sim,launch_web,ux,viewer_protocol
from mujoco.studio.web import web_server
from mujoco.studio.dear_imgui import dear_imgui as ig
from humble.envs.viewer import SceneSim
from humble.envs.paths import WorkspacePaths
from humble.envs.scenes import SCENES, build_scene, load_config
from humble.envs.robots.g1.reference import ReferenceAdapter
from humble.envs.state import root_pose, eef_world, object_states, contacts
from humble.envs.motion.pose import yaw_of
from humble.envs.motion.pose import orientation_error
from humble.envs.scenes.visuals import place_target_frames
from humble.tools.replay import apply_recorded_frame
from humble.tools.teleop.controller import TaskSpaceTeleop
from humble.tools.teleop.session import DemoSession

@dataclass(frozen=True)
class TeleopKeys(messages.Snapshot):
    forward:float=0.;left:float=0.;yaw:float=0.;height:float=0.;shift:bool=False
@dataclass(frozen=True)
class TeleopPointer(messages.Event):
    dx:float=0.;dy:float=0.;wheel:float=0.;alt:bool=False;shift:bool=False;azimuth:float=135.
@dataclass(frozen=True)
class TeleopCommand(messages.Event):
    kind:str
    value:str=''
@dataclass(frozen=True)
class TeleopStatus(messages.Snapshot):
    scene:str
    payload:dict

class TeleopApp(app.App):
    """Reserve robot keys/mouse; no default camera shortcut or perturbation."""
    def handle_keyboard_events(self):pass
    def handle_mouse_events(self,*args,**kwargs):pass
    def handle_camera_tracking_mouse_events(self):pass
    def apply_perturb(self):pass

class TeleopSim(SceneSim):
    def __init__(self,scene,paths,settings,dataset_id,robot="g1"):
        super().__init__(scene,paths,robot=robot);self.settings=settings;self.dataset_id=dataset_id;self.controller=None;self.session=None
        self.last_high=None;self.last_reference=None;self.review_frame=0;self.review_play=False;self.error=''
    @messages.handler(priority=0)
    def _on_post_model(self,event:messages.PostModelEvent):
        super()._on_post_model(event)
        self.setup();self.report()
    def setup(self):
        from humble.envs.robots.registry import control_components
        self.controller=TaskSpaceTeleop(self.env,self.settings);self.tracker,self.adapter=control_components(self.env)
        self.tracker.reset(self.env.robot.state(self.env.data))
        self.session=DemoSession(self.env,self.controller,dataset_id=self.dataset_id,video=self.settings['video'],third_person=self.settings['third_person_video'])
        self.last_high=None;self.last_reference=None;self.review_frame=0;self.review_play=False;self.error=''
    def reset_live(self):
        self.env.reset();self.tracker.reset(self.env.robot.state(self.env.data));self.setup();self.next_tick=time.monotonic()
        self.step_control.set_pause_state(sim.PauseState.UNPAUSED)
    @messages.handler
    def on_keys(self,event:TeleopKeys):
        if self.controller and not self.session.pending:self.controller.set_keys(event.forward,event.left,event.yaw,event.height,event.shift)
    @messages.handler
    def on_pointer(self,event:TeleopPointer):
        if self.controller and not self.session.pending:self.controller.pointer(event.dx,event.dy,event.wheel,alt=event.alt,shift=event.shift,azimuth=event.azimuth)
    @messages.handler
    def on_teleop_command(self,event:TeleopCommand):
        if self.controller is None:return
        c=self.controller;s=self.session
        try:
            if event.kind=='select':c.select(int(event.value))
            elif event.kind=='close':c.toggle_hand()
            elif event.kind=='hand_open':c.set_hand(False)
            elif event.kind=='hand_close':c.set_hand(True)
            elif event.kind=='lock':c.toggle_lock();self.adapter.clear_hand_feedback()
            elif event.kind=='phase':c.set_phase(event.value)
            elif event.kind=='bimanual':c.bimanual=event.value=='1'
            elif event.kind=='follow':c.follow_pelvis=event.value=='1'
            elif event.kind=='interaction':
                if c.locked:c.toggle_lock()
                c.interaction_index=int(event.value)
            elif event.kind=='precontact':c.match_interaction(pre=True);self.adapter.clear_hand_feedback()
            elif event.kind=='contact_target':c.match_interaction();self.adapter.clear_hand_feedback()
            elif event.kind=='orientation':c.match_interaction(orientation_only=True);self.adapter.clear_hand_feedback()
            elif event.kind=='sync':c.sync_targets();self.adapter.clear_hand_feedback()
            elif event.kind=='record':
                if s.recording:
                    s.stop(self.last_high,self.last_reference)
                    if s.pending:self.review_frame=len(s.replay['sim_tick'])-1
                    self.review_play=False
                elif not s.pending:s.start()
            elif event.kind=='reset':
                if s.recording:
                    s.stop(self.last_high,self.last_reference);s.message+=' | choose Save/Discard before reset'
                elif not s.pending:self.reset_live()
            elif event.kind in ['save','discard']:
                saved=s.decide(event.kind=='save');message=s.message;self.reset_live();self.session.message=message;self.session.last_saved=saved if event.kind=='save' else None
            elif event.kind=='review_play':self.review_play=not self.review_play
            elif event.kind=='seek':self.review_frame=int(event.value);self.review_play=False
            elif event.kind=='scene':
                if s.recording or s.pending:raise ValueError('Save or discard the current recording before changing scene')
                self.scene=event.value;self.controller=None;self.handle.dispatch(messages.LoadModelEvent(path=str(build_scene(self.scene,self.paths,robot=self.robot_kind))))
            elif event.kind=='video':
                if s.recording or s.pending:raise ValueError('Change video settings between episodes')
                self.settings['video']=event.value=='1';s.video=self.settings['video']
            elif event.kind=='pause':
                state=self.step_control.get_pause_state();self.step_control.set_pause_state(sim.PauseState.UNPAUSED if state!=sim.PauseState.UNPAUSED else sim.PauseState.NORMAL_PAUSED)
        except Exception as exc:self.error=f'{type(exc).__name__}: {exc}'
        self.report()
    @messages.handler(priority=0)
    def on_reset(self,event:messages.ResetEvent):self.on_teleop_command(TeleopCommand('reset'))
    def report(self):
        if self.env is None or self.controller is None or self.session is None:return
        e=self.env;c=self.controller;s=self.session;flags,forces=contacts(e);grasp={};mechanism={}
        interaction=c.task.interactions[c.interaction_index]
        if interaction.contact_geom:
            grasp=e.hands.grasp_contacts(e.data,e.model.geom(interaction.contact_geom).id)
        if e.brake.enabled:mechanism=e.brake.state()
        payload={'robot':e.robot.kind,'controller':e.robot.controller_name,'time':float(e.data.time),'root':root_pose(e).tolist(),'active':c.active,'bimanual':bool(c.bimanual or c.shift),'locked':c.locked,
                 'phase':c.phase,'phases':c.phase_names,'success':c.success,'recording':s.recording,'pending':bool(s.pending),
                 'message':s.message,'error':self.error,'recorded_frames':len(s.recorder.rows) if s.recording else 0,
                 'review_frame':self.review_frame,'review_count':len(s.replay['sim_tick']) if s.replay else 0,'review_play':self.review_play,
                 'hands':e.hands.state(e.data),'hand_closure':c.hand_closure.tolist(),'contact':flags.tolist(),'forces':forces.tolist(),
                 'grasp':grasp,'mechanism':mechanism,'cart_velocity':object_states(e)[1][0].tolist(),'metrics':e.metrics(),
                 'interactions':[i.name for i in c.task.interactions],'interaction':c.interaction_index,'eef':eef_world(e).tolist(),
                 'eef_target':c.hands_filtered.tolist(),'follow':c.follow_pelvis,'video':s.video,'last_saved':str(s.last_saved or ''),
                 'sys0_ms':self.tracker.last_inference_ms}
        if s.pending:
            raw=s.replay;i=self.review_frame
            payload['phase']=c.phase_names[int(raw['phase'][i])]
            payload['hand_closure']=raw['action.hand_closure'][i].tolist()
            payload['eef_target']=raw['debug.eef_target_world'][i].tolist()
            payload['locked']=bool(raw['debug.teleop_lock'][i]);payload['active']=int(raw['debug.teleop_active_hand'][i])
            payload['bimanual']=bool(raw['debug.teleop_bimanual'][i])
            payload['success']=bool(raw['success'][i]);payload['contact']=raw['contact'][i].tolist();payload['forces']=raw['contact_normal_force'][i].tolist()
            if 'mechanism.handle_position' in raw:
                payload['mechanism']={'handle_position_m':float(raw['mechanism.handle_position'][i]),
                    'handle_velocity_mps':float(raw['mechanism.handle_velocity'][i]),'engagement':float(raw['mechanism.brake_engagement'][i])}
                payload['grasp']={'grasp':raw['contact.grasp'][i],'finger_contact':raw['contact.finger'][i]}
                payload['cart_velocity']=raw['privileged.object_velocity'][i,0].tolist()
        if s.last_saved:
            status=s.last_saved/'lerobot_export.json'
            if status.exists():
                import json
                try:payload['message']+=' | LeRobot v3: '+json.loads(status.read_text())['status']
                except (ValueError,KeyError):pass
        self.handle.send_to_viewer(TeleopStatus(self.scene,payload))
    @messages.handler(priority=messages.Priority.INTERNAL)
    def _on_step(self,event:messages.StepEvent):
        if self.controller is None:time.sleep(.003);return
        now=time.monotonic()
        if now<self.next_tick:time.sleep(min(.002,self.next_tick-now));return
        self.next_tick=now+.02
        if self.session.pending:
            if self.review_play:self.review_frame=(self.review_frame+1)%len(self.session.replay['sim_tick'])
            apply_recorded_frame(self.env,self.session.replay,self.review_frame)
        elif self.step_control.get_pause_state()==sim.PauseState.UNPAUSED:
            try:
                state=self.env.robot.state(self.env.data);command=self.controller.predict();reference,high=self.adapter.track(command)
                self.last_high=high;self.last_reference=reference
                self.env.hands.command(self.controller.hand_closure,.02);self.env.hands.apply(self.env.data)
                target=self.tracker.act(state,reference);self.env.robot.apply(self.env.data,target)
                self.session.append(high,reference,target,self.tracker._last_action)
                place_target_frames(self.env.model,state[:7],high.eef_pelvis)
                self.env.step(target);self.tracker.observe_transition(self.env.robot.state(self.env.data))
                if self.env.robot.state(self.env.data)[2]<self.env.robot.fallen_height+.02:
                    self.controller.failure='robot_fallen';self.step_control.set_pause_state(sim.PauseState.NORMAL_PAUSED);self.error='Robot fell; stop/review recording, then reset'
            except Exception as exc:
                self.error=f'{type(exc).__name__}: {exc}';self.step_control.set_pause_state(sim.PauseState.NORMAL_PAUSED)
        if now-self.last_report>.10:self.last_report=now;self.report()
    @messages.handler
    def on_exit(self,event:messages.ExitEvent):
        if self.session and self.session.recording and self.last_high is not None:
            self.session.message='Interrupted; retained in staging';self.session.stop(self.last_high,self.last_reference)

class TeleopPanel(plugin.ViewerPlugin):
    def __init__(self,paths):
        self.paths=paths;self.status=None;self.armed=True;self.frames=True;self.contacts=True;self.panel_rect=(12,48,430,660)
        self.scene_names=[load_config(s,paths)['name'] for s in SCENES]
        self.left_dragging=False
    @messages.handler
    def on_status(self,event:TeleopStatus):self.status=event
    def send(self,kind,value=''):self.viewer.send_to_sim(TeleopCommand(kind,str(value)))
    def overview(self,initial=False):
        c=self.viewer.camera;c.type=mujoco.mjtCamera.mjCAMERA_FREE;c.lookat[:]=[1.25,-.2,.65];c.distance=4.7;c.azimuth=130;c.elevation=-23
        if mujoco.mj_name2id(self.viewer.model,mujoco.mjtObj.mjOBJ_BODY,'robot/torso_link4')>=0:
            base=self.viewer.model.key('init_state').qpos[:3] if initial else self.viewer.data.body('robot/base_link').xpos
            c.lookat[:]=base+[-.35,-.25,.80];c.distance=4.5;c.elevation=-18
    @messages.handler(priority=0)
    def on_model(self,event:messages.PostModelEvent):
        self.overview(initial=True);self.viewer.vis_options.geomgroup[3]=0;self.viewer.vis_options.sitegroup[4:]=1
        self.viewer.vis_options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=1
    @messages.handler(priority=0)
    def on_gui(self,event:messages.BuildGuiEvent):
        ig.SetNextWindowPos(ig.Vec2(12,44),ig.Cond.FirstUseEver);ig.SetNextWindowSize(ig.Vec2(430,640),ig.Cond.FirstUseEver)
        opened,_=ig.Begin('HUMBLE task-space teleop')
        if opened and self.status:
            s=self.status.payload
            ig.Text('Select a hand, then move it with the mouse.')
            ig.Text(s['controller'])
            self.camera_buttons()
            changed,index=ig.Combo('Scene',SCENES.index(self.status.scene),self.scene_names)
            if changed:self.send('scene',SCENES[index])
            changed,self.armed=ig.Checkbox('Keyboard / mouse control enabled',self.armed)
            ig.Text(f"Selected: {'LEFT' if s['active']==0 else 'RIGHT'} | Both: {'YES' if s['bimanual'] else 'NO'} | G lock: {'ON' if s['locked'] else 'OFF'}")
            if ig.Button('Left hand (1)'):self.send('select',0)
            ig.SameLine()
            if ig.Button('Right hand (2)'):self.send('select',1)
            ig.SameLine()
            ig.Text('Selected fingers: '+('CLOSED' if s['hand_closure'][s['active']]>.5 else 'OPEN'))
            if ig.Button('Open hand'):self.send('hand_open')
            ig.SameLine()
            if ig.Button('Close hand'):self.send('hand_close')
            ig.SameLine()
            ig.Text('Space: toggle')
            ig.TextWrapped('Drag in the 3D scene: move hand. Wheel: raise/lower. Alt / Option + drag: rotate wrist.')
            changed,both=ig.Checkbox('Bimanual (or hold Shift)',s['bimanual'])
            if changed:self.send('bimanual',int(both))
            changed,follow=ig.Checkbox('Unlocked hands follow root',s['follow'])
            if changed:self.send('follow',int(follow))
            changed,i=ig.Combo('Interaction',s['interaction'],s['interactions'])
            if changed:self.send('interaction',i)
            if ig.Button('Contact lock (G)'):self.send('lock')
            ig.SameLine()
            if ig.Button('Sync targets to actual'):self.send('sync')
            if ig.Button('Match palm orientation'):self.send('orientation')
            ig.SameLine()
            if ig.Button('Pre-contact target'):self.send('precontact')
            ig.SameLine()
            if ig.Button('Interaction target'):self.send('contact_target')
            changed,i=ig.Combo('Phase',s['phases'].index(s['phase']),list(s['phases']))
            if changed:self.send('phase',s['phases'][i])
            ig.Separator()
            if s['pending']:
                ig.Text('REVIEW - physics is paused')
                changed,i=ig.SliderInt('Review frame',s['review_frame'],0,max(0,s['review_count']-1))
                if changed:self.send('seek',i)
                if ig.Button('Play / pause review'):self.send('review_play')
                if ig.Button('Save & reset'):self.send('save')
                ig.SameLine()
                if ig.Button('Discard & reset'):self.send('discard')
            else:
                if ig.Button('Stop recording (Enter)' if s['recording'] else 'Start recording (Enter)'):self.send('record')
                ig.SameLine()
                if ig.Button('Reset (Backspace)'):self.send('reset')
                changed,video=ig.Checkbox('Record ego + third-person RGB (10 Hz)',s['video'])
                if changed:self.send('video',int(video))
                ig.Text(f"{'RECORDING' if s['recording'] else 'Ready'} | {s['recorded_frames']} frames | success {s['success']}")
            ig.TextWrapped(s['message'])
            if s['error']:ig.TextWrapped(s['error'])
            root=s['root'];ig.Text(f"Root z {root[2]:.3f} m | yaw {np.rad2deg(yaw_of(root[3:])):+.1f} deg | control {s['sys0_ms']:.1f} ms")
            for h,side in enumerate(['L','R']):
                p=np.asarray(s['eef'][h]);g=np.asarray(s['eef_target'][h]);err=np.linalg.norm(p[:3]-g[:3])
                angle=np.rad2deg(np.linalg.norm(orientation_error(g[3:],p[3:])))
                ig.Text(f'{side} EEF {err*1000:.1f} mm / {angle:.1f} deg | fingers {s["hand_closure"][h]:.0f}')
            if s['mechanism']:
                b=s['mechanism'];ig.Text(f"Handle {b['handle_position_m']*1000:.1f} mm | brake {b['engagement']*100:.0f}%")
                v=s['cart_velocity'];ig.Text(f'Object vx/vy {v[0]:+.3f} / {v[1]:+.3f} m/s')
            if s['grasp']:
                ig.Text('Measured grasp L/R: '+str(s['grasp']['grasp'].tolist()))
                if 'finger_contact' in s['grasp']:
                    masks=s['grasp']['finger_contact'];ig.Text('Finger contact L/R: '+ ' / '.join(''.join('1' if v else '0' for v in hand) for hand in masks))
            metrics=s['metrics']
            if 'position_error' in metrics:ig.Text(f"Goal distance {metrics['position_error']:.2f} m | yaw error {np.rad2deg(metrics['yaw_error']):+.1f} deg")
            elif 'xy_error' in metrics:ig.Text(f"Goal XY {metrics['xy_error']:.2f} m | height error {metrics['stack_height_error']:+.2f} m")
            changed,self.frames=ig.Checkbox('Frames: X red / Y green / Z blue (palm normal)',self.frames)
            if changed:self.viewer.vis_options.sitegroup[4:]=int(self.frames)
            changed,self.contacts=ig.Checkbox('Contact points / forces',self.contacts)
            if changed:
                self.viewer.vis_options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=int(self.contacts)
                self.viewer.vis_options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE]=int(self.contacts)
            ig.TextWrapped('WASD body | QE yaw | RF height | 1/2 hand | Left drag XY | wheel Z | Alt-drag yaw/pitch | Alt-wheel roll | Shift both | Space fingers | G reference lock | Enter record | Backspace reset | P pause | Right drag camera | Ctrl-wheel zoom')
            ig.TextWrapped('G locks reference frames only. Physical grasp, fingers and passive brake remain simulated.')
        p=ig.GetWindowPos();size=ig.GetWindowSize();self.panel_rect=(p.x,p.y,size.x,size.y);ig.End()
        self.read_inputs()
        # Reserve these keys and drags from the web client's default camera.
        ig.SetNextFrameWantCaptureKeyboard(True);ig.SetNextFrameWantCaptureMouse(True)
    def camera_buttons(self):
        if ig.Button('Overview'):self.overview()
        ig.SameLine()
        if ig.Button('Follow robot'):
            c=self.viewer.camera;c.type=mujoco.mjtCamera.mjCAMERA_TRACKING
            name='robot/torso_link4' if self.status and self.status.payload.get('robot')=='r1_pro' else 'robot/pelvis'
            c.trackbodyid=self.viewer.model.body(name).id;c.distance=2.6
        ig.SameLine()
        if ig.Button('Ego RGB'):
            c=self.viewer.camera;c.type=mujoco.mjtCamera.mjCAMERA_FIXED;c.fixedcamid=self.viewer.model.camera('head_rgb').id
    def read_inputs(self):
        io=ig.GetIO();enabled=self.armed and not ig.IsAnyItemActive() and self.status is not None
        if enabled:
            down=lambda key:float(ig.IsKeyDown(key));pressed=lambda key:ig.IsKeyPressed(key,False)
            self.viewer.send_to_sim(TeleopKeys(down(ig.Key.W)-down(ig.Key.S),down(ig.Key.A)-down(ig.Key.D),down(ig.Key.Q)-down(ig.Key.E),down(ig.Key.R)-down(ig.Key.F),bool(io.KeyShift)))
            for key,kind,value in [(ig.Key.Space,'close',''),(ig.Key.G,'lock',''),(ig.Key.Enter,'record',''),(ig.Key.Backspace,'reset',''),(ig.Key.P,'pause','')]:
                if pressed(key):self.send(kind,value)
            # ImGui named digit keys are contiguous just before A.
            if pressed(ig.Key.N1):self.send('select',0)
            if pressed(ig.Key.N2):self.send('select',1)
            x,y=io.MousePos.x,io.MousePos.y;px,py,pw,ph=self.panel_rect;outside=not (px<=x<=px+pw and py<=y<=py+ph) and y>30
            if outside:
                dx,dy=io.MouseDelta.x,io.MouseDelta.y;wheel=io.MouseWheel
                if not np.isfinite([dx,dy,wheel]).all():self.left_dragging=False;return
                left_down=ig.IsMouseDown(ig.MouseButton.Left)
                dragging=left_down and self.left_dragging
                self.left_dragging=left_down
                if ig.IsMouseDown(ig.MouseButton.Right):
                    self.viewer.camera.type=mujoco.mjtCamera.mjCAMERA_FREE;self.viewer.camera.azimuth-=dx*.3;self.viewer.camera.elevation=float(np.clip(self.viewer.camera.elevation-dy*.3,-85,85))
                if io.KeyCtrl and wheel:self.viewer.camera.distance*=np.exp(-wheel*.1)
                elif dragging or wheel:
                    azimuth=self.viewer.camera.azimuth
                    if self.viewer.camera.type==mujoco.mjtCamera.mjCAMERA_FIXED:
                        direction=-self.viewer.data.cam_xmat[self.viewer.camera.fixedcamid].reshape(3,3)[:,2]
                        azimuth=float(np.rad2deg(np.arctan2(direction[1],direction[0])))
                    self.viewer.send_to_sim(TeleopPointer(dx if dragging else 0.,dy if dragging else 0.,wheel,bool(io.KeyAlt),bool(io.KeyShift),azimuth))
            else:self.left_dragging=False
        else:self.viewer.send_to_sim(TeleopKeys())

def teleop(scene='cart_brake_straight',port=8081,open_browser=False,paths=None,dataset_id='teleop_v1',video=None,robot='g1'):
    paths=paths or WorkspacePaths.discover();settings=tomllib.loads((paths.teleop_config).read_text())
    if video is not None:settings['video']=video
    bind=web_server.bind_public_socket;web_server.bind_public_socket=lambda host,port=0:bind('127.0.0.1',port)
    ini=paths.runtime/('config/teleop.ini' if robot=='g1' else 'config/teleop-'+robot+'.ini');ini.parent.mkdir(parents=True,exist_ok=True);load,save,reset=ux.load_settings,ux.save_settings,ux.reset_config
    ux.load_settings=lambda ini_path='',def_theme=ux.GuiTheme.LIGHT:load(str(ini),def_theme)
    ux.save_settings=lambda theme,ini_path='':save(theme,str(ini));ux.reset_config=lambda ini_path='':reset(str(ini))
    simulator=TeleopSim(scene,paths,settings,dataset_id,robot=robot)
    config=viewer_protocol.ViewerConfig(title='HUMBLE - task-space teleop',gfx='web',http_port=port,open_browser=open_browser)
    try:launch_web.run(config,model_path=str(build_scene(scene,paths,robot=robot)),plugins=[TeleopApp(app.Config(show_options=False,show_inspector=False)),simulator,TeleopPanel(paths)])
    finally:
        if simulator.session and simulator.session.recording and simulator.last_high is not None:simulator.session.stop(simulator.last_high,simulator.last_reference)
