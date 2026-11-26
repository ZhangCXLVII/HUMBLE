"""Native MuJoCo task-scene inspector; frozen Sys0 only keeps G1 standing."""
from dataclasses import dataclass
import time
import mujoco
import numpy as np
from mujoco.studio import app,launch_web,messages,plugin,sim,sim_history,step_control,ux,viewer_protocol
from mujoco.studio.web import web_server
from mujoco.studio.dear_imgui import dear_imgui as ig
from humble.envs.paths import WorkspacePaths
from humble.envs.scenes import SCENES, build_scene, load_config
from humble.envs.env import TaskEnv


@dataclass(frozen=True)
class SceneCommand(messages.Event):
    kind: str
    value: str=""


@dataclass(frozen=True)
class SceneStatus(messages.Snapshot):
    scene: str
    elapsed: float
    pelvis_height: float
    inference_ms: float
    metrics: dict
    mechanism: dict
    grasp: dict
    phase: str


class SceneSim(step_control.StepControl):
    def __init__(self,scene,paths,robot="g1"):
        super().__init__()
        self.scene=scene;self.paths=paths
        self.robot_kind=robot;self.tracker=None
        self.env=None;self.next_tick=time.monotonic();self.last_report=0.0;self.last_speed=100.0
        self.manual_closure=0.

    @messages.handler(priority=0)
    def _on_post_model(self,event:messages.PostModelEvent):
        super()._on_post_model(event)
        self.env=TaskEnv(self.scene,paths=self.paths,model=event.model,data=event.data,robot=self.robot_kind)
        from humble.envs.robots.registry import control_components
        self.tracker,self.adapter=control_components(self.env)
        self.tracker.reset(self.env.robot.state(self.env.data))
        self.manual_closure=0.
        self.next_tick=time.monotonic()
        self.report()

    def report(self):
        if self.env is None:return
        e=self.env;mechanism={};grasp={}
        if e.brake.enabled:
            from humble.envs.state import object_states
            mechanism=e.brake.state();mechanism['cart_velocity']=object_states(e)[1][0].tolist()
            grasp=e.hands.grasp_contacts(e.data,e.model.geom('cart/red_push_grip').id)
        phase='standing / manual fingers'
        self.handle.send_to_viewer(SceneStatus(self.scene,e.data.time,
            float(e.robot.state(e.data)[2]),self.tracker.last_inference_ms,e.metrics(),mechanism,grasp,phase))

    @messages.handler
    def on_command(self,event:SceneCommand):
        if event.kind=="scene":
            self.scene=event.value
            self.handle.dispatch(messages.LoadModelEvent(path=str(build_scene(self.scene,self.paths,robot=self.robot_kind))))
        elif event.kind=="reset" and self.env is not None:
            self.env.reset();self.tracker.reset(self.env.robot.state(self.env.data));self.next_tick=time.monotonic()
            self.manual_closure=0.
        elif event.kind=='closure':self.manual_closure=float(event.value)
        self.report()

    @messages.handler(priority=0)
    def on_reset(self,event:messages.ResetEvent):
        if self.env is not None:
            self.env.reset();self.tracker.reset(self.env.robot.state(self.env.data));self.next_tick=time.monotonic()
            self.manual_closure=0.

    @messages.handler(priority=messages.Priority.INTERNAL)
    def _on_step(self,event:messages.StepEvent):
        if self.env is None:time.sleep(.004);return
        now=time.monotonic();speed=self.step_control.get_speed()
        single=self.step_control.consume_single_step_request()
        paused=self.step_control.get_pause_state()!=sim.PauseState.UNPAUSED
        if speed!=self.last_speed:self.next_tick=now;self.last_speed=speed
        if paused and not single:
            self.next_tick=now;time.sleep(.004)
        elif single or now>=self.next_tick:
            state=self.env.robot.state(self.env.data)
            reference=self.tracker.standing_reference(state);closure=self.manual_closure
            action=self.tracker.act(state,reference)
            self.env.step(action,closure)
            self.tracker.observe_transition(self.env.robot.state(self.env.data))
            period=.02/max(.01,speed/100);self.next_tick+=period
            if now-self.next_tick>.2:self.next_tick=now+period
        else:time.sleep(min(.003,self.next_tick-now))
        if now-self.last_report>.15:self.last_report=now;self.report()


class ScenePanel(plugin.ViewerPlugin):
    def __init__(self,paths,robot='g1'):
        self.paths=paths;self.robot_kind=robot;self.status=None;self.collisions=False
        self.frames=False;self.contacts=False;self.closure=0.
        self.names=[load_config(s,paths)["name"] for s in SCENES]

    @messages.handler
    def on_status(self,event:SceneStatus):self.status=event

    def overview(self):
        c=self.viewer.camera;c.type=mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:]=[1.45,.20,.45];c.distance=5.3;c.azimuth=130;c.elevation=-26

    @messages.handler(priority=0)
    def on_model(self,event:messages.PostModelEvent):
        self.overview();self.viewer.vis_options.geomgroup[3]=int(self.collisions)
        self.viewer.vis_options.sitegroup[4]=0

    @messages.handler(priority=0)
    def on_gui(self,event:messages.BuildGuiEvent):
        ig.SetNextWindowPos(ig.Vec2(16,72),ig.Cond.FirstUseEver)
        ig.SetNextWindowSize(ig.Vec2(405,575),ig.Cond.FirstUseEver)
        expanded,_=ig.Begin("Humanoid interaction inspector")
        if expanded:
            ig.Text("HUMBLE | MuJoCo 4.0.1")
            ig.Text("G1 body 29D (frozen Sys0) + Dex3 14D" if self.robot_kind=='g1' else "R1 Pro: torso 4D + arms 14D + parallel grippers")
            ig.Separator()
            if self.status:
                s=self.status
                changed,index=ig.Combo("Scene",SCENES.index(s.scene),self.names)
                if changed:self.viewer.send_to_sim(SceneCommand("scene",SCENES[index]))
                if ig.Button("Reset scene"):self.viewer.send_to_sim(SceneCommand("reset"))
                ig.SameLine()
                if ig.Button("Overview"):self.overview()
                if s.scene.startswith("cart"):
                    if ig.Button("Inspect cart"):
                        bid=self.viewer.model.body("task/cart").id
                        self.viewer.camera.lookat[:]=self.viewer.data.xpos[bid]+[0,0,.52]
                        self.viewer.camera.distance=2.2;self.viewer.camera.azimuth=130;self.viewer.camera.elevation=-18
                    ig.Text("Fixed: forward/back only" if s.scene=="cart_fixed" else "Swivel: 4 steering joints + 4 wheel joints")
                    ig.Text("Green outline = steel return bay")
                    ig.Text(f"To bay: {s.metrics.get('position_error',0):.2f} m")
                else:
                    ig.Text("Task: RED box onto BLUE box")
                    ig.Text("Initial state: both boxes on the floor")
                ig.Text(f"Time: {s.elapsed:.1f} s | pelvis: {s.pelvis_height:.3f} m")
                ig.Text(f"Sys0 inference: {s.inference_ms:.2f} ms")
                ig.TextWrapped('Phase: '+s.phase)
                if s.mechanism:
                    b=s.mechanism;g=s.grasp
                    if ig.Button('Inspect hands / brake handle'):
                        ids=[self.viewer.model.site('task/cart_handle_'+side).id for side in ['left','right']]
                        self.viewer.camera.type=mujoco.mjtCamera.mjCAMERA_FREE
                        self.viewer.camera.lookat[:]=self.viewer.data.site_xpos[ids].mean(axis=0)
                        self.viewer.camera.distance=1.1;self.viewer.camera.azimuth=135;self.viewer.camera.elevation=-18
                    ig.Text(f"Handle: {b['handle_position_m']*1000:.1f} mm | brake: {b['engagement']*100:.0f}%")
                    v=b['cart_velocity'];ig.Text(f'Cart vx/vy: {v[0]:+.3f} / {v[1]:+.3f} m/s | yaw: {v[5]:+.3f} rad/s')
                    for h,side in enumerate(['Left','Right']):
                        fingers='/'.join('1' if flag else '0' for flag in g['finger_contact'][h])
                        ig.Text(f"{side}: thumb/middle/index {fingers} | grasp {'YES' if g['grasp'][h] else 'NO'}")
                    ig.Text('Brake release: physical handle travel only')
                changed,self.closure=ig.SliderFloat('Manual fingers',self.closure,0.,1.)
                if changed:self.viewer.send_to_sim(SceneCommand('closure',str(self.closure)))
            changed,self.collisions=ig.Checkbox("Show collision shapes",self.collisions)
            if changed:self.viewer.vis_options.geomgroup[3]=int(self.collisions)
            changed,self.frames=ig.Checkbox('Show palm / interaction / target frames',self.frames)
            if changed:self.viewer.vis_options.sitegroup[4]=int(self.frames);self.viewer.vis_options.sitegroup[5]=int(self.frames)
            changed,self.contacts=ig.Checkbox('Show contact points and forces',self.contacts)
            if changed:
                self.viewer.vis_options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=int(self.contacts)
                self.viewer.vis_options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE]=int(self.contacts)
            ig.Separator()
            ig.TextWrapped("Space: pause/resume. Drag: orbit. Scroll: zoom. Reset returns every dynamic object to its initial state.")
            ig.TextWrapped("The brake follows actual handle travel. Reset restores the initial scene.")
        ig.End()


def view(scene="cart_brake_straight",port=8080,open_browser=False,paths=None,robot='g1'):
    paths=paths or WorkspacePaths.discover()
    scene_path=build_scene(scene,paths,robot=robot)
    bind=web_server.bind_public_socket
    web_server.bind_public_socket=lambda host,port=0:bind("127.0.0.1",port)
    settings=paths.runtime/"config/scenes.ini";settings.parent.mkdir(parents=True,exist_ok=True)
    load,save,reset=ux.load_settings,ux.save_settings,ux.reset_config
    ux.load_settings=lambda ini_path="",def_theme=ux.GuiTheme.LIGHT:load(str(settings),def_theme)
    ux.save_settings=lambda theme,ini_path="":save(theme,str(settings))
    ux.reset_config=lambda ini_path="":reset(str(settings))
    config=viewer_protocol.ViewerConfig(title="HUMBLE - task scenes",gfx="web",http_port=port,open_browser=open_browser)
    print(f"Scene {scene}: http://localhost:{port}/",flush=True)
    launch_web.run(config,model_path=str(scene_path),plugins=[app.App(app.Config(show_options=False,show_inspector=False)),
        SceneSim(scene,paths,robot=robot),sim_history.SimHistory(),ScenePanel(paths,robot=robot)])
