"""Task simulation interface. Only step() advances physics; no scripted object motion."""
from __future__ import annotations
import copy
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from humble.envs.paths import WorkspacePaths
from humble.envs.robots.g1 import RobotMap
from humble.envs.scenes import build_scene, load_config


class TaskEnv(gym.Env):
    metadata = {"render_modes": [], "render_fps": 50}

    def __init__(self, scene="box_stack", *, paths=None, model=None, data=None, robot="g1"):
        self.paths=paths or WorkspacePaths.discover()
        self.scene=scene
        self.config=load_config(scene,self.paths)
        self.robot_kind=robot
        if robot != "g1":
            self.config['robot']=robot
            yaw=self.config['robot_yaw']
            self.config['robot_xy']=(np.array(self.config['robot_xy'])-.35*np.array([np.cos(yaw),np.sin(yaw)])).tolist()
        self.model=model if model is not None else mujoco.MjModel.from_binary_path(str(build_scene(scene,self.paths,robot=robot)))
        self.data=data if data is not None else mujoco.MjData(self.model)
        self._base_config=copy.deepcopy(self.config)
        self._body_pos=self.model.body_pos.copy();self._body_quat=self.model.body_quat.copy()
        from humble.envs.robots.registry import robot_components
        from humble.envs.scenes.brake import DeadManBrake
        self.robot,self.hands=robot_components(self.model,self.paths,robot)
        self.brake=DeadManBrake(self.model,self.data,self.config)
        self.dt=.02
        self.decimation=round(self.dt/self.model.opt.timestep)
        if abs(self.model.opt.timestep*self.decimation-self.dt)>1e-12:
            raise ValueError("Task control period must be 20 ms")
        self.object_names=["task/source_box","task/target_box"] if self.config["type"]=="box_stack" else ["task/cart"]
        self.object_ids=[self.model.body(n).id for n in self.object_names]
        self.action_space=spaces.Box(-np.inf,np.inf,(self.robot.body_dof,),np.float32)
        self.observation_space=spaces.Dict({
            "robot_state":spaces.Box(-np.inf,np.inf,(self.robot.state_dimension,),np.float32),
            "object_poses":spaces.Box(-np.inf,np.inf,(len(self.object_ids),7),np.float32),
            "goal":spaces.Box(-np.inf,np.inf,(7,),np.float32),
        })
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.config=copy.deepcopy(self._base_config)
        self.model.body_pos[:]=self._body_pos;self.model.body_quat[:]=self._body_quat
        mujoco.mj_resetDataKeyframe(self.model,self.data,self.model.key("init_state").id)
        self.initialization=None
        if options and options.get('randomize'):
            from humble.benchmark.tasks.initialization import randomize_initial_state
            self.initialization=randomize_initial_state(self,self.np_random)
        self.hands.reset(self.data);self.brake.reset()
        if self.robot.kind == 'r1_pro':
            self.robot._steer_target[:]=0.;self.robot._drive_twist[:]=0.;self.robot.drive(self.data,np.zeros(6))
        mujoco.mj_forward(self.model,self.data)
        self.held_seconds=0.0
        return self.observation(),self.info()

    def goal(self):
        if self.config["type"]=="box_stack":
            target=self.data.xpos[self.object_ids[1]]
            h=self.config["source"]["half_size"][2]+self.config["target"]["half_size"][2]
            return np.array([*target[:2],target[2]+h,1,0,0,0],dtype=np.float32)
        c=self.config["corral"]
        return np.array([*c["xy"],0,np.cos(c["yaw"]/2),0,0,np.sin(c["yaw"]/2)],dtype=np.float32)

    def observation(self):
        poses=np.stack([np.r_[self.data.xpos[i],self.data.xquat[i]] for i in self.object_ids])
        return {"robot_state":self.robot.state(self.data).astype(np.float32),
                "object_poses":poses.astype(np.float32),"goal":self.goal()}

    def _body_speed(self, body):
        velocity=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,body,velocity,0)
        return float(np.linalg.norm(velocity[3:]))

    def metrics(self):
        limits=self.config["success"]
        if self.config["type"]=="box_stack":
            source,target=self.object_ids
            a,b=self.data.xpos[source],self.data.xpos[target]
            xy=float(np.linalg.norm(a[:2]-b[:2]))
            dz=float(a[2]-self.config["source"]["half_size"][2]-(b[2]+self.config["target"]["half_size"][2]))
            touch=False
            for contact in self.data.contact[:self.data.ncon]:
                pair={int(self.model.geom_bodyid[contact.geom1]),int(self.model.geom_bodyid[contact.geom2])}
                if pair=={source,target}:
                    touch=True;break
            speed=self._body_speed(source)
            upright=float(self.data.xmat[source].reshape(3,3)[2,2])>.96
            at_goal=xy<limits["xy_tolerance"] and abs(dz)<limits["height_tolerance"] and speed<limits["speed_tolerance"] and touch and upright
            return {"xy_error":xy,"stack_height_error":dz,"box_contact":touch,"object_speed":speed,"at_goal":bool(at_goal)}
        cart=self.object_ids[0];pose=self.data.xpos[cart]
        q=self.data.xquat[cart];w,x,y,z=q
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        target=self.config["corral"]
        xy=float(np.linalg.norm(pose[:2]-target["xy"]))
        dyaw=float(np.arctan2(np.sin(yaw-target["yaw"]),np.cos(yaw-target["yaw"])))
        speed=self._body_speed(cart)
        upright=float(self.data.xmat[cart].reshape(3,3)[2,2])>.96
        at_goal=xy<limits["position_tolerance"] and abs(dyaw)<limits["yaw_tolerance"] and speed<limits["speed_tolerance"] and upright
        return {"position_error":xy,"yaw_error":dyaw,"object_speed":speed,"at_goal":bool(at_goal),"wheel_mode":self.config["wheel_mode"]}

    def info(self):
        return {"scene":self.scene,"instruction":self.config["instruction"],"metrics":self.metrics(),
                "is_success":self.held_seconds>=self.config["success"]["hold_seconds"],"control_dt":self.dt,
                "robot":self.robot.kind,"root_body":self.robot.root_body_name}

    def step(self, action, hand_closure=None):
        self.robot.apply(self.data,action)
        if hand_closure is not None:self.hands.command(hand_closure,self.dt)
        self.hands.apply(self.data)
        for _ in range(self.decimation):
            self.brake.apply(self.model.opt.timestep)
            mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("Non-finite simulation state")
        metrics=self.metrics()
        self.held_seconds=self.held_seconds+self.dt if metrics["at_goal"] else 0.0
        success=self.held_seconds>=self.config["success"]["hold_seconds"]
        state=self.robot.state(self.data)
        # Deep, upright squats are required to pick a floor-level box.
        failed=state[2]<self.robot.fallen_height or self.data.xmat[self.model.body(self.robot.root_body_name).id,8]<.50
        terminated=bool(success or failed)
        truncated=bool(self.data.time>=self.config["episode_seconds"])
        info=self.info();info["robot_fallen"]=bool(failed)
        return self.observation(),float(success),terminated,truncated,info

    def close(self):
        pass


class HumanoidEnv:
    """50 Hz pelvis + bimanual SE(3) actions, executed by frozen RealMimic.

    The default observation contains proprioception only. Simulator world state
    stays inside the environment and the demonstration recorder.
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, task="box_stack", *, paths=None, render_mode=None, robot="g1"):
        self.sim = TaskEnv(task, paths=paths, robot=robot)
        self.render_mode = render_mode
        self.renderer = None
        self.reset()

    def reset(self, *, seed=None, options=None):
        from humble.envs.robots.registry import control_components
        self.sim.reset(seed=seed, options=options)
        self.tracker,self.adapter=control_components(self.sim)
        self.tracker.reset(self.sim.robot.state(self.sim.data))
        return self.observation(), self.sim.info()

    def observation(self):
        from humble.envs.state import eef_pelvis
        state = self.sim.robot.state(self.sim.data)
        n = self.sim.robot.body_dof
        hands = self.sim.hands.state(self.sim.data)
        return {"state": np.r_[state[7:7+n], state[13+n:]].astype(np.float32),
                "eef_pose_pelvis": eef_pelvis(self.sim).astype(np.float32),
                "hand_position": hands["position"].astype(np.float32),
                "hand_velocity": hands["velocity"].astype(np.float32)}

    def hold_action(self):
        """Measured-state hold reference for initialization and smoke tests.

        This convenience reference is not an observation for a visual policy.
        """
        from humble.envs.contracts import RootEEFReference
        from humble.envs.state import root_pose, eef_pelvis
        return RootEEFReference(root_pose(self.sim), eef_pelvis(self.sim))

    def step(self, action, hand_closure=(0., 0.)):
        from humble.envs.contracts import RootEEFReference
        if not isinstance(action, RootEEFReference):
            raise TypeError("Expected RootEEFReference(root_world[7], eef_pelvis[2,7])")
        closure = np.asarray(hand_closure, dtype=float)
        if closure.shape != (2,) or not np.isfinite(closure).all() or np.any((closure < 0) | (closure > 1)):
            raise ValueError("hand_closure must contain left/right values in [0,1]")
        reference, _ = self.adapter.track(action)
        target = self.tracker.act(self.sim.robot.state(self.sim.data), reference)
        _, reward, terminated, truncated, info = self.sim.step(target, closure)
        self.tracker.observe_transition(self.sim.robot.state(self.sim.data))
        return self.observation(), reward, terminated, truncated, info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.sim.model, height=480, width=640)
        self.renderer.update_scene(self.sim.data, camera="head_rgb")
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.sim.close()
