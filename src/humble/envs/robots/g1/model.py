"""Compile deterministic native MuJoCo scenes from small versioned task configs."""
from pathlib import Path
import hashlib
import copy
import json
import tomllib
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from humble.envs.paths import WorkspacePaths
from humble.envs.robots.g1 import RobotMap
from humble.envs.scenes.geometry import add, fmt, materials
from humble.envs.scenes.builder import populate_task
from humble.envs.scenes.interaction import frame_sites

from humble.benchmark.tasks import TASKS as SCENES, load_config


def build_g1_scene(scene, paths=None, *, force=False):
    paths=paths or WorkspacePaths.discover()
    config=load_config(scene,paths)
    config_bytes=(paths.task_configs/f"{scene}.toml").read_bytes()
    camera_bytes=paths.robot_config('g1').read_bytes()
    interaction_bytes=paths.interaction_config.read_bytes()
    interactions=tomllib.loads(interaction_bytes.decode())
    dex3_bytes=camera_bytes
    dex3=tomllib.loads(dex3_bytes.decode())['gripper']
    source_bytes=Path(__file__).read_bytes()+b''.join((paths.package/'envs/scenes'/name).read_bytes() for name in ['builder.py','geometry.py','interaction.py'])
    robot_hash=hashlib.sha256(paths.robot.read_bytes()).hexdigest()
    cart_bytes=(paths.cart/"geometry.json").read_bytes() if config["type"]=="cart_park" else b""
    hand_source=Path(__file__).read_bytes()
    hand_manifest=paths.robot_resources('g1').read_bytes()
    fingerprint=hashlib.sha256(config_bytes+camera_bytes+interaction_bytes+dex3_bytes+hand_source+hand_manifest+source_bytes+cart_bytes+robot_hash.encode()+mujoco.__version__.encode()).hexdigest()
    output=paths.scene_directory(scene,'g1')
    mjb, manifest=output/"scene.mjb",output/"manifest.json"
    if not force and mjb.exists() and manifest.exists() and json.loads(manifest.read_text()).get("build_id")==fingerprint:
        return mjb
    if not paths.robot.exists():
        raise FileNotFoundError(f"G1 assets missing: {paths.robot}")
    tree=ET.parse(paths.robot, parser=ET.XMLParser(encoding="utf-8"))
    root=tree.getroot();root.set("model","HUMBLE / "+scene)
    root.find('option').set('iterations','50')
    configure_dex3(root,paths,dex3)
    base_key=root.find("keyframe/key")
    base_q=np.fromstring(base_key.get("qpos"),sep=" ")
    root.remove(root.find("keyframe"))
    world=root.find("worldbody");asset=root.find("asset")
    camera=tomllib.loads(camera_bytes.decode())['camera']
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
    populate_task(world,asset,config,paths,interactions)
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
    from humble.envs.robots.g1.gripper import Dex3Controller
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


def configure_dex3(root,paths,settings):
    source=ET.parse(paths.assets/'robots/unitree_g1/dex3_1/official-g1-with-dex3.xml').getroot()
    meshdir=paths.assets/'robots/unitree_g1/dex3_1/meshes'
    asset=root.find('asset');actuator=root.find('actuator')
    for mesh in source.findall('asset/mesh'):
        if '_hand_' not in mesh.get('name',''):continue
        m=copy.deepcopy(mesh);m.set('name','dex3/'+m.get('name'));m.set('file',str(meshdir/m.get('file')));asset.append(m)
    for side in ['left','right']:
        wrist=next(b for b in root.iter('body') if b.get('name')=='robot/'+side+'_wrist_yaw_link')
        official=next(b for b in source.iter('body') if b.get('name')==side+'_wrist_yaw_link')
        # The original static hand and its mass are replaced by the official palm
        # aggregate inertia and articulated fingers. No upstream body joint changes.
        for child in list(wrist):
            if child.tag in ['inertial','site'] or child.tag=='geom' and (child.get('name','').endswith('_hand_collision') or child.get('name') in (['visual/26'] if side=='left' else ['visual/34'])):
                wrist.remove(child)
        wrist.insert(0,copy.deepcopy(official.find('inertial')))
        for g in official.findall('geom'):
            if '_hand_palm_' not in g.get('mesh',''):continue
            geom=copy.deepcopy(g);geom.set('mesh','dex3/'+g.get('mesh'));geom.set('density','0')
            visual=g.get('contype')=='0';geom.set('group','2' if visual else '3')
            geom.set('name','dex3/'+side+('/palm_visual' if visual else '/palm_collision'))
            if not visual:
                geom.set('condim','4');geom.set('friction',fmt(settings['friction']));geom.set('solref','0.012 1')
            wrist.append(geom)
        for body in official.findall('body'):
            subtree=copy.deepcopy(body)
            for element in subtree.iter():
                if 'name' in element.attrib:element.set('name','dex3/'+element.get('name'))
                if 'mesh' in element.attrib:element.set('mesh','dex3/'+element.get('mesh'))
                if element.tag=='joint':
                    element.set('armature',str(settings['joint_armature']));element.set('damping',str(settings['joint_damping']))
                    element.set('solreflimit','0.01 1');element.set('solimplimit','0.99 0.999 0.001')
                    name=element.get('name');limits=element.get('range');effort=fmt([float(x)*settings['effort_scale'] for x in element.get('actuatorfrcrange').split()])
                    add(actuator,'position',name=name,joint=name,kp=[settings['finger_kp']],kv=[settings['finger_kv']],ctrllimited='true',ctrlrange=limits,forcelimited='true',forcerange=effort)
                elif element.tag=='geom':
                    visual=element.get('contype')=='0';element.set('group','2' if visual else '3');element.set('density','0')
                    if not visual:
                        element.set('condim','4');element.set('friction',fmt(settings['friction']));element.set('solref','0.012 1')
            # Name collision geoms explicitly for per-finger contact observations.
            for link in subtree.iter('body'):
                for i,geom in enumerate(link.findall('geom')):geom.set('name',link.get('name')+('/visual' if geom.get('contype')=='0' else '/collision')+str(i))
                if link.get('name').endswith('_1_link') and ('index' in link.get('name') or 'middle' in link.get('name')):
                    add(link,'site',name=link.get('name')+'/tip',pos=[.043,0,0],size=[.004],rgba=[1,.7,.1,1],group=5)
                elif link.get('name').endswith('thumb_2_link'):
                    add(link,'site',name=link.get('name')+'/tip',pos=[0,-.043 if side=='left' else .043,0],size=[.004],rgba=[1,.7,.1,1],group=5)
            wrist.append(subtree)
        frame_sites(wrist,'robot/'+side+'_palm',settings[side+'_palm_position_wrist'],settings[side+'_palm_quaternion_wrist'],group=5,length=.05)

