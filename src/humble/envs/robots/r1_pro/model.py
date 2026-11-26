"""Convert the pinned official URDF into MuJoCo; generated files stay in Assets.

URDF link transforms, masses, inertias and arm/torso/gripper limits are kept.
The upstream manipulation simulator fixes the six chassis joints. Here those
same joints are actuated as three steering/rolling modules for mobile teleop.
"""
import hashlib
import json
from pathlib import Path
import tomllib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from humble.envs.scenes.geometry import add, materials
from humble.envs.scenes.builder import populate_task
from humble.envs.scenes.interaction import frame_sites
from humble.benchmark.tasks import load_config


def rpy_quaternion(text="0 0 0"):
    r, p, y = np.fromstring(text, sep=" ") / 2
    cr, cp, cy = np.cos([r, p, y]); sr, sp, sy = np.sin([r, p, y])
    return [cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
            cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy]


def stl_bounds(path):
    content = Path(path).read_bytes()
    count = int.from_bytes(content[80:84], "little")
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    vertices = np.frombuffer(content, dtype=dtype, count=count, offset=84)["vertices"].reshape(-1, 3)
    return vertices.min(axis=0), vertices.max(axis=0)


def build_r1_scene(scene, paths, *, force=False):
    from .robot import R1ProRobot
    from .gripper import ParallelGrippers
    upstream = paths.assets / "robots/galaxea_r1_pro/upstream"
    source = upstream / "robot.urdf"
    if not source.exists():
        raise FileNotFoundError("R1 Pro assets missing. Run: python run.py setup --robot r1_pro")
    settings = tomllib.loads(paths.robot_config('r1_pro').read_text())
    config = load_config(scene, paths)
    # The R1 chassis is wider/deeper than G1. Leave room to raise the grippers
    # before approaching the shared task objects.
    yaw=config['robot_yaw'];config['robot_xy']=(np.array(config['robot_xy'])-.35*np.array([np.cos(yaw),np.sin(yaw)])).tolist()
    interactions = tomllib.loads(paths.interaction_config.read_text())
    config["robot"] = "r1_pro"
    sources = [Path(__file__), paths.robot_config('r1_pro'), paths.robot_resources('r1_pro'),
               paths.task_configs / (scene + ".toml"), paths.interaction_config,paths.package/'envs/scenes/builder.py',
               paths.package / "envs/scenes/geometry.py", paths.package / "envs/scenes/interaction.py"]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources) + mujoco.__version__.encode()).hexdigest()
    output = paths.scene_directory(scene,'r1_pro')
    binary = output / "scene.mjb"; manifest = output / "manifest.json"
    if not force and binary.exists() and manifest.exists() and json.loads(manifest.read_text()).get("build_id") == digest:
        return binary
    root = ET.Element("mujoco", model="HUMBLE / R1 Pro / " + scene)
    add(root, "compiler", angle="radian", autolimits="true", meshdir=str(upstream / "meshes"))
    add(root, "option", timestep=.002, integrator="implicitfast", iterations=80, cone="elliptic")
    default = add(root, "default")
    add(default, "joint", damping=.5, armature=.015)
    add(default, "geom", friction=[.8, .01, .001], condim=4, solref=[.008, 1])
    visual = add(root, "visual");add(visual, "global", offwidth=640, offheight=480)
    asset = add(root, "asset"); materials(asset)
    world = add(root, "worldbody")
    add(world, "light", pos=[0, -2, 4], dir=[0, .2, -1], diffuse=[.8, .8, .8])
    add(world, "light", pos=[1, 3, 4], dir=[0, -.2, -1], diffuse=[.5, .5, .5])
    add(world, "geom", name="floor", type="plane", size=[8, 6, .1], rgba=[.64, .68, .71, 1])
    actuator = add(root, "actuator");equality = add(root, "equality")
    urdf = ET.parse(source).getroot()
    links = {l.get("name"): l for l in urdf.findall("link")}
    children = {}
    for joint in urdf.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    used_meshes = set(); body_elements = {}

    def mesh_asset(filename):
        name = Path(filename).stem
        if name not in used_meshes:
            add(asset, "mesh", name="r1/" + name, file=name + ".STL")
            used_meshes.add(name)
        return "r1/" + name

    def build_link(name, parent, joint=None):
        origin = joint.find("origin") if joint is not None else None
        position = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else [0, 0, .003]
        quaternion = rpy_quaternion(origin.get("rpy", "0 0 0")) if origin is not None else [1, 0, 0, 0]
        body = add(parent, "body", name="robot/" + name, pos=position, quat=quaternion)
        body_elements[name] = body
        link = links[name]
        inertial = link.find("inertial")
        if inertial is not None:
            o = inertial.find("origin"); inertia = inertial.find("inertia")
            # Rotate the URDF tensor into the link frame; MuJoCo fullinertia
            # cannot be combined with an explicit inertial quaternion.
            q = rpy_quaternion(o.get("rpy", "0 0 0"));R = np.empty(9);mujoco.mju_quat2Mat(R, np.array(q))
            I = np.array([[float(inertia.get("i" + "".join(sorted(a + b)))) for b in "xyz"] for a in "xyz"])
            I = R.reshape(3, 3) @ I @ R.reshape(3, 3).T
            add(body, "inertial", pos=np.fromstring(o.get("xyz", "0 0 0"), sep=" "),
                mass=float(inertial.find("mass").get("value")),
                fullinertia=[I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
        if joint is None:
            add(body, "freejoint", name="robot/floating_base_joint")
        else:
            jname = joint.get("name");kind = joint.get("type")
            chassis = jname.startswith(("steer_motor_joint", "wheel_motor_joint"))
            if kind != "fixed" or chassis:
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                attrs = dict(name="robot/" + jname, type="slide" if kind == "prismatic" else "hinge", axis=axis)
                limit = joint.find("limit")
                if not chassis:
                    attrs["range"] = [float(limit.get("lower")), float(limit.get("upper"))]
                else:
                    attrs.update(damping=.1, armature=.005)
                add(body, "joint", **attrs)
                if jname.startswith("wheel_motor"):
                    add(actuator, "velocity", name="robot/" + jname, joint="robot/" + jname,
                        kv=8, ctrlrange=[-12, 12], forcerange=[-20, 20])
                elif "gripper_finger" not in jname:
                    effort = float(limit.get("effort"))
                    torso = jname.startswith("torso")
                    add(actuator, "position", name="robot/" + jname, joint="robot/" + jname,
                        kp=1600 if torso else 600 if not chassis else 180,
                        kv=90 if torso else 35 if not chassis else 18,
                        forcerange=[-effort, effort])
                elif jname.endswith("1"):
                    add(actuator, "position", name="robot/" + jname, joint="robot/" + jname,
                        kp=1800, kv=20, ctrlrange=[0, .05], forcerange=[-75, 75])
        for i, v in enumerate(link.findall("visual")):
            mesh = v.find("geometry/mesh")
            if mesh is None:continue
            o = v.find("origin")
            add(body, "geom", name="r1/" + name + "/visual" + str(i), type="mesh", mesh=mesh_asset(mesh.get("filename")),
                pos=np.fromstring(o.get("xyz", "0 0 0"), sep=" ") if o is not None else [0, 0, 0],
                quat=rpy_quaternion(o.get("rpy", "0 0 0")) if o is not None else [1, 0, 0, 0],
                contype=0, conaffinity=0, group=2,
                rgba=[.10, .11, .12, 1] if "wheel" in name or "gripper_finger" in name else [.77, .79, .81, 1])
        if name.startswith("wheel_motor_link"):
            add(body, "geom", name="r1/" + name + "/collision", type="cylinder", size=[settings["wheel_radius_m"], settings["wheel_half_width_m"]],
                quat=rpy_quaternion("1.5707963267948966 0 0"), friction=[1.2, .004, .0005], rgba=[.1, .1, .1, 1], group=3)
        else:
            for i, c in enumerate(link.findall("collision")):
                mesh = c.find("geometry/mesh")
                if mesh is None:continue
                o = c.find("origin")
                common = dict(name="r1/" + name + "/collision" + str(i), group=3, rgba=[.3, .4, .5, .35])
                if "gripper_finger" in name:
                    add(body, "geom", type="mesh", mesh=mesh_asset(name + ".STL"), friction=[1.2, .01, .001], **common)
                else:
                    low, high = stl_bounds(upstream / "meshes" / Path(mesh.get("filename")).name)
                    center = (low + high) / 2
                    if o is not None:center += np.fromstring(o.get("xyz", "0 0 0"), sep=" ")
                    add(body, "geom", type="box", pos=center, size=np.maximum((high-low)/2, .001),
                        quat=rpy_quaternion(o.get("rpy", "0 0 0")) if o is not None else [1, 0, 0, 0], **common)
        for child_joint in children.get(name, []):
            build_link(child_joint.find("child").get("link"), body, child_joint)
        return body

    build_link("base_link", world)
    # Disable only immediate and rigidly attached neighbour contacts. Distal
    # arm/torso, left/right arms and all robot/task collisions remain active.
    contact = add(root, "contact")
    for joint in urdf.findall("joint"):
        add(contact, "exclude", body1="robot/" + joint.find("parent").get("link"), body2="robot/" + joint.find("child").get("link"))
    for side in ["left", "right"]:
        a = "robot/" + side + "_gripper_finger_joint"
        add(equality, "joint", joint1=a + "2", joint2=a + "1", polycoef=[0, 1, 0, 0, 0], solref=[.005, 1])
        palm = body_elements[side + "_gripper_link"]
        frame_sites(palm, "robot/" + side + "_palm", settings["eef_position_in_gripper"], settings["eef_quaternion_in_gripper"])
        frame_sites(world, "debug/" + side + "_eef_target", [0, 0, 0], [1, 0, 0, 0])
    # Official R1 Pro camera mount; a native MuJoCo RGB camera, no ROS stack.
    head = body_elements.get("zed_link", body_elements["torso_link4"])
    # Galaxea's optical mount: +X right, +Y down, +Z forward. The URDF
    # already supplies the head's downward pitch; do not rotate it twice.
    add(head, "camera", name="head_rgb", pos=[0, 0, 0], xyaxes=[1, 0, 0, 0, -1, 0], fovy=69)
    for side in ["left", "right"]:
        mount = body_elements.get(side + "_realsense_link")
        if mount is not None:add(mount, "camera", name=side + "_wrist_rgb", xyaxes=[0, -1, 0, -.984807753, 0, .173648178], fovy=44)
    populate_task(world,asset,config,paths,interactions)
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    model = spec.compile();robot = R1ProRobot(model, paths);hands = ParallelGrippers(model, paths)
    qpos = model.qpos0.copy();qpos[robot.qpos_ids[7:]] = robot.meta["default_joint_pos"]
    qpos[robot.qpos_ids[:2]] = config["robot_xy"]
    qpos[robot.qpos_ids[3:7]] = rpy_quaternion("0 0 " + str(config["robot_yaw"]))
    qpos[hands.qpos] = hands.open
    ctrl = np.zeros(model.nu);ctrl[robot.actuator_ids] = robot.meta["default_joint_pos"];ctrl[hands.actuators] = .05
    spec.add_key(name="init_state", qpos=qpos, qvel=np.zeros(model.nv), ctrl=ctrl)
    model = spec.compile();output.mkdir(parents=True, exist_ok=True)
    spec.to_file(str(output / "scene.xml"));mujoco.mj_saveModel(model, str(binary), None)
    manifest.write_text(json.dumps({"scene": scene, "robot": "r1_pro", "build_id": digest, "mujoco": mujoco.__version__,
        "config": config, "nq": model.nq, "nv": model.nv, "nu": model.nu,
        "camera": {"name": "head_rgb", "mount": "zed_link", "wrist_cameras": ["left_wrist_rgb", "right_wrist_rgb"]},
        "interaction": interactions, "robot_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "controller": "coupled_se3_ik_position_servos", "realmimic": False}, indent=2) + "\n")
    return binary
