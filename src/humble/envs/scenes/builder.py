"""Compile deterministic native MuJoCo scenes from small versioned task configs."""
from pathlib import Path
import hashlib
import json
import tomllib
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from humble.envs.paths import WorkspacePaths
from humble.envs.robots.g1 import RobotMap
from humble.envs.scenes.geometry import add, materials, add_crate, add_cart, add_corral
from humble.envs.scenes.interaction import frame_sites

from humble.benchmark.tasks import TASKS as SCENES, load_config


def build_scene(scene, paths=None, *, force=False):
    paths=paths or WorkspacePaths.discover()
    config=load_config(scene,paths)
    config_bytes=(paths.task_configs/f"{scene}.toml").read_bytes()
    camera_bytes=(paths.configs/"cameras/head.toml").read_bytes()
    interaction_bytes=(paths.configs/"interaction.toml").read_bytes()
    interactions=tomllib.loads(interaction_bytes.decode())
    dex3_bytes=(paths.configs/'dex3.toml').read_bytes()
    dex3=tomllib.loads(dex3_bytes.decode())
    source_bytes=Path(__file__).read_bytes()+Path(__file__).with_name("geometry.py").read_bytes()+Path(__file__).with_name('interaction.py').read_bytes()
    robot_hash=hashlib.sha256(paths.robot.read_bytes()).hexdigest()
    cart_bytes=(paths.cart/"geometry.json").read_bytes() if config["type"]=="cart_park" else b""
    hand_source=(paths.package/'envs/robots/dex3_mjcf.py').read_bytes()
    hand_manifest=(paths.configs/'dex3-resources.json').read_bytes()
    fingerprint=hashlib.sha256(config_bytes+camera_bytes+interaction_bytes+dex3_bytes+hand_source+hand_manifest+source_bytes+cart_bytes+robot_hash.encode()+mujoco.__version__.encode()).hexdigest()
    output=paths.scenes/scene
    mjb, manifest=output/"scene.mjb",output/"manifest.json"
    if not force and mjb.exists() and manifest.exists() and json.loads(manifest.read_text()).get("build_id")==fingerprint:
        return mjb
    if not paths.robot.exists():
        raise FileNotFoundError(f"G1 assets missing: {paths.robot}")
    tree=ET.parse(paths.robot, parser=ET.XMLParser(encoding="utf-8"))
    root=tree.getroot();root.set("model","HUMBLE / "+scene)
    root.find('option').set('iterations','50')
    from humble.envs.robots.dex3_mjcf import configure_dex3
    configure_dex3(root,paths,dex3)
    base_key=root.find("keyframe/key")
    base_q=np.fromstring(base_key.get("qpos"),sep=" ")
    root.remove(root.find("keyframe"))
    world=root.find("worldbody");asset=root.find("asset")
    camera=tomllib.loads(camera_bytes.decode())
    mount=next(b for b in world.iter('body') if b.get('name')==camera['body'])
    pitch=np.deg2rad(camera['downward_pitch_deg'])
    add(mount,'camera',name=camera['name'],pos=camera['position'],
        xyaxes=[0,-1,0,np.sin(pitch),0,np.cos(pitch)],fovy=camera['vertical_fov_deg'])
    for side,color in [('left',[.1,.8,.95,.8]),('right',[.95,.2,.7,.8])]:
        target=frame_sites(world,'debug/'+side+'_eef_target',[0,0,0],[1,0,0,0],group=4)
        target.set('rgba',' '.join(map(str,color)))
    materials(asset)
    ground=next(g for g in world.iter("geom") if g.get("type")=="plane")
    ground.set("size","8 6 0.1");ground.set("rgba","0.64 0.68 0.71 1")
    ground.attrib.pop("material",None)
    if config["type"]=="box_stack":
        add_crate(world,"source_box",config["source"],interactions)
        add_crate(world,"target_box",config["target"],interactions)
        goal_z=2*config["target"]["half_size"][2]+config["source"]["half_size"][2]
        add(world,"site",name="task/stack_goal",type="box",size=config["source"]["half_size"],
            pos=[*config["target"]["xy"],goal_z],rgba=[.2,.9,.3,.12],group=4)
    else:
        add_cart(world,asset,config,paths.cart,interactions)
        add_corral(world,config)
    # A small storage-lab floor marking, not an obstacle or trajectory.
    for y in [-1.65,2.15]:
        add(world,"geom",type="box",size=[3.2,.018,.001],pos=[1.55,y,.0015],rgba=[.87,.73,.27,1],group=2,contype=0,conaffinity=0)
    spec=mujoco.MjSpec.from_string(ET.tostring(root,encoding="unicode"))
    compiled=spec.compile()
    robot=RobotMap(compiled,paths)
    qpos=compiled.qpos0.copy();qpos[robot.qpos_ids]=base_q
    yaw=config["robot_yaw"]
    qpos[robot.qpos_ids[:2]]=config["robot_xy"]
    qpos[robot.qpos_ids[3:7]]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    ctrl=np.zeros(compiled.nu);ctrl[robot.actuator_ids]=qpos[robot.qpos_ids[7:]][robot.target_joint_order]
    from humble.envs.robots.dex3 import Dex3Controller
    hands=Dex3Controller(compiled,paths)
    qpos[hands.qpos]=hands.open;ctrl[hands.actuators]=hands.open
    spec.add_key(name="init_state",qpos=qpos,qvel=np.zeros(compiled.nv),ctrl=ctrl)
    model=spec.compile()
    output.mkdir(parents=True,exist_ok=True)
    # Generated XML and compiled binary are large artifacts and never enter Git.
    xml_temp=output/"scene.tmp.xml";spec.to_file(str(xml_temp));xml_temp.replace(output/"scene.xml")
    mjb_temp=output/"scene.tmp.mjb";mujoco.mj_saveModel(model,str(mjb_temp),None);mjb_temp.replace(mjb)
    metadata={"scene":scene,"build_id":fingerprint,"mujoco":mujoco.__version__,"config":config,
              "nq":model.nq,"nv":model.nv,"nu":model.nu,"nbody":model.nbody,"ngeom":model.ngeom,
              "robot_source_sha256":robot_hash,"camera":camera,"interaction":interactions,"hands":dex3,"stage":"mechanism_validation", "policy_task_success_claimed":False}
    manifest.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return mjb
