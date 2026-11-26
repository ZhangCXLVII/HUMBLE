"""Engineering checks of scene physics, not demonstrations or motion datasets."""
import json
import time
import numpy as np
import mujoco
from humble.envs.env import TaskEnv
from humble.envs.robots.g1.realmimic import FrozenRealMimic
from humble.envs.scenes import SCENES
from humble.envs.paths import WorkspacePaths


def check_scenes(names=SCENES):
    tracker=FrozenRealMimic();results=[]
    for name in names:
        env=TaskEnv(name);obs,info=env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert not info["is_success"] and not info["metrics"]["at_goal"]
        assert env.model.nu==43 and len(env.robot.actuator_ids)==29 and env.model.neq==0
        names_all=[env.model.joint(i).name for i in range(env.model.njnt)]
        if name=="box_stack":
            for i,section in enumerate(["source","target"]):
                assert abs(obs["object_poses"][i,2]-env.config[section]["half_size"][2])<.002
                body=env.object_ids[i]
                geoms=np.flatnonzero(env.model.geom_bodyid==body)
                assert len(geoms)==1,"Each colored cube must have exactly one solid geom"
                g=geoms[0]
                assert env.model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX
                assert np.allclose(env.model.geom_size[g],env.model.geom_size[g,0])
                assert np.allclose(env.model.geom_rgba[g],env.config[section]["rgba"])
        else:
            assert len([n for n in names_all if n.startswith("cart/wheel_") and n.endswith("_roll")])==4
            nswivel=len([n for n in names_all if n.startswith("cart/caster_") and n.endswith("_yaw")])
            assert nswivel==(4 if env.config['wheel_mode']=="swivel" else 0)
            assert len([env.model.geom(i).name for i in range(env.model.ngeom) if env.model.geom(i).name.startswith("cart/wire_")])>100
        tracker.reset(obs["robot_state"]);minimum=10.0
        start=time.perf_counter()
        for _ in range(250):
            state=env.robot.state(env.data)
            action=tracker.act(state,tracker.standing_reference(state))
            obs,*_=env.step(action);tracker.observe_transition(env.robot.state(env.data))
            minimum=min(minimum,float(obs["robot_state"][2]))
        assert minimum>.65
        assert not any(w.number for w in env.data.warning)
        assert not env.info()["is_success"]
        result={"scene":name,"stable_sim_seconds":5,"wall_seconds":time.perf_counter()-start,"min_pelvis_height":minimum,
                "nq":env.model.nq,"nv":env.model.nv,"ngeom":env.model.ngeom,"passed":True}
        if name.startswith("cart"):
            scale=env.config["cart"].get("scale",1.0)
            cart=env.object_ids[0]
            mass=float(env.model.body_mass[env.model.body_rootid==cart].sum())
            assert np.isclose(mass,env.config["cart"]["mass"])
            handle_ids=[env.model.site("task/cart_handle_"+side).id for side in ["left","right"]]
            handle=env.data.site_xpos[handle_ids].mean(axis=0)
            waist=env.data.xpos[env.model.body("robot/waist_roll_link").id]
            assert .02 < handle[2]-waist[2] < .12,"Handle must be just above G1's waist"
            assert .40 < handle[0]-env.robot.state(env.data)[0] < .65,"Initial handle needs clearance for lifting and preshaping the hands"
            wheel=env.model.geom("cart/wheel_FL_contact").id
            assert np.isclose(env.model.geom_size[wheel,0],.0625*scale)
            corral_scale=env.config["corral"].get("scale",scale)
            rails=[i for i in range(env.model.ngeom) if env.model.geom(i).name.startswith("corral/ground_rail_")]
            width=float(np.ptp(env.model.geom_pos[rails,1]))
            assert np.isclose(width,env.config["corral"]["inner_width"]*corral_scale)
            assert width > .54*scale+.10
            result.update({"cart_scale":scale,"cart_mass_kg":mass,"handle_height_m":float(handle[2]),
                           "waist_height_m":float(waist[2]),"bay_inner_width_m":width,
                           "bay_length_m":env.config["corral"]["length"]*corral_scale})
            if env.brake.enabled:
                result.update({'brake':env.brake.state()})
                result['brake']['wheel_velocity_radps']=result['brake']['wheel_velocity_radps'].tolist()
                result['brake']['wheel_resisting_torque_nm']=result['brake']['wheel_resisting_torque_nm'].tolist()
                results.append(result);print(json.dumps(result),flush=True);continue
            # Real force/torque tests of passive joints; no kinematic teleport or trajectory output.
            cart=env.object_ids[0];start_xy=env.data.xpos[cart,:2].copy()
            for _ in range(50):
                env.data.xfrc_applied[cart,:3]=[12,8,0] if name=="cart_fixed" else [8,8,0]
                env.data.xfrc_applied[cart,5]=0 if name=="cart_fixed" else 1.5
                state=env.robot.state(env.data);a=tracker.act(state,tracker.standing_reference(state))
                env.step(a);tracker.observe_transition(env.robot.state(env.data))
            displacement=env.data.xpos[cart,:2]-start_xy
            angles={n:float(env.data.qpos[env.model.jnt_qposadr[env.model.joint(n).id]]) for n in names_all if n.startswith("cart/") and (n.endswith("_roll") or n.endswith("_yaw"))}
            assert np.max(np.abs([v for k,v in angles.items() if k.endswith("_roll")]))>.05
            if name=="cart_fixed":assert displacement[0]>.02 and abs(displacement[1])<1e-10
            else:assert max(abs(v) for k,v in angles.items() if k.endswith("_yaw"))>.02
            assert np.isfinite(env.data.qpos).all() and not any(w.number for w in env.data.warning)
            result.update({"force_test_xy_displacement":displacement.tolist(),"passive_joint_angles":angles})
        results.append(result);print(json.dumps(result),flush=True)
    paths=WorkspacePaths.discover();report=paths.runtime/"checks/scenes/validation.json";report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps({"mujoco":mujoco.__version__,"purpose":"scene and API validation only","results":results},indent=2)+"\n",encoding="utf8")
    return results
