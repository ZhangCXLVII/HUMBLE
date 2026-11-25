"""Reusable task objects. Visual cart meshes are CC0; joints are native MuJoCo."""
from __future__ import annotations
import json
import itertools
import xml.etree.ElementTree as ET
import numpy as np


def fmt(value):
    return " ".join(format(float(x), ".10g") for x in np.asarray(value).reshape(-1))


def add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: v if isinstance(v, str) else fmt(v) for k, v in attrs.items()})


def rod(parent, name, start, end, radius=.012, material="cart_metal", *, collision=True, group=2):
    return add(parent, "geom", name=name, type="capsule", fromto=[*start, *end], size=[radius],
               material=material, density=0, group=group, contype=int(collision), conaffinity=int(collision),
               friction=[.75, .005, .0002])


def materials(asset):
    for name, rgba, metallic, rough in [
        ("cart_metal", [.64,.69,.74,1], .88, .22), ("cart_wire", [.62,.67,.72,1], .9, .25),
        ("cart_rubber", [.10,.115,.13,1], .05, .82), ("cart_grip", [.72,.035,.045,1], .05, .48),
        ("corral_metal", [.38,.43,.48,1], .78, .3), ("goal_green", [.16,.58,.34,1], .0, .8),
        ("paint_white", [.86,.89,.90,1], .0, .8), ("paint_yellow", [.91,.62,.08,1], .0, .7),
    ]:
        add(asset, "material", name=name, rgba=rgba, metallic=metallic, roughness=rough)


def add_crate(world, name, config, interactions=None):
    half = np.asarray(config["half_size"])
    if half.shape != (3,) or np.any(half <= 0) or not np.allclose(half,half[0]):
        raise ValueError("Task boxes must be solid cubes with equal, positive half sizes")
    body = add(world, "body", name="task/" + name, pos=[*config["xy"], half[2] + .001])
    add(body, "freejoint", name="task/" + name + "_free")
    mass = config["mass"]
    add(body, "inertial", pos=[0,0,0], mass=mass,
        diaginertia=mass/3 * np.array([half[1]**2+half[2]**2, half[0]**2+half[2]**2, half[0]**2+half[1]**2]))
    add(body, "geom", name="task/" + name + "_collision", type="box", size=half,
        rgba=config["rgba"], group=2, density=0, friction=[.85,.01,.001])
    # Hidden surface reference sites are metadata, not handles or protruding geometry.
    for side in [-1,1]:
        add(body, "site", name=f"task/{name}_grasp_{'left' if side>0 else 'right'}", type="sphere",
            pos=[0,side*half[1],0], size=[.006], rgba=[.9,.9,.9,.4], group=4)
    if interactions is not None:
        from humble.envs.scenes.interaction import interaction_pair
        z=min(interactions['box_carry_height'],half[2]-.045)
        interaction_pair(body,'task/'+name+'_carry',[
            ([0,half[1],z],[.5,.5,.5,-.5]),
            ([0,-half[1],z],[.5,-.5,.5,.5])],clearance=interactions['precontact_clearance'])
    return body


def _gltf_to_mujoco(points):
    # glTF Y-up, +Z forward -> MuJoCo Z-up, +X forward. Proper rotation.
    return np.asarray(points)[..., [2,0,1]]


def _wire_quad(parent, corners, counter):
    # Replace alpha-textured quads with true cylindrical metal wires and open holes.
    a,b,c,d = corners
    nu = max(2, int(np.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-d))/.043)))
    nv = max(2, int(np.ceil(max(np.linalg.norm(d-a), np.linalg.norm(c-b))/.043)))
    for u in np.linspace(0,1,nu+1):
        rod(parent,f"cart/wire_{next(counter)}",a*(1-u)+b*u,d*(1-u)+c*u,.0022,"cart_wire")
    for v in np.linspace(0,1,nv+1):
        rod(parent,f"cart/wire_{next(counter)}",a*(1-v)+d*v,b*(1-v)+c*v,.0022,"cart_wire")


def add_cart(world, asset, config, cart_dir, interactions=None):
    geometry = json.loads((cart_dir / "geometry.json").read_text())
    mode = config["wheel_mode"]
    c = config["cart"]
    scale = float(c.get("scale",1.0))
    reference_mass = 12.0
    mass = float(c.get("mass",reference_mass*scale**3))
    massscale=mass/reference_mass
    wheel_mass=c.get('wheel_mass_kg',.13*massscale)/massscale
    handle_mass=.35 if config.get('brake') else 0.
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(mass) or mass <= 0:
        raise ValueError("Cart scale and total mass must be finite and positive")
    # Native MuJoCo 4 scaling covers meshes, rods, sites, joints, masses and inertias.
    # The frame's world placement is not scaled; authored cart coordinates stay reusable.
    frame = add(world,"frame",name="cart/scale_frame",pos=[*c["xy"],.003],
                quat=[np.cos(c["yaw"]/2),0,0,np.sin(c["yaw"]/2)],
                scale=scale,massscale=mass/reference_mass,scaling="geometry")
    body = add(frame, "body", name="task/cart")
    if mode == "fixed":
        # Fixed heading and no lateral translation. Vertical compliance keeps wheels grounded.
        add(body,"joint",name="cart/forward",type="slide",axis=[1,0,0],damping=.12)
        add(body,"joint",name="cart/heave",type="slide",axis=[0,0,1],damping=2)
    else:
        add(body,"freejoint",name="cart/free")
    add(body,"inertial",mass=reference_mass-.55-4*.12-4*wheel_mass-handle_mass,pos=[0,0,.50],diaginertia=[1.1,1.3,.8])
    counter = itertools.count()

    def emit(node_id, parent):
        node = geometry["nodes"][node_id]
        name = node["name"]
        if "rotation" in node or "matrix" in node:
            raise ValueError("Unexpected transform in pinned shopping-cart asset")
        position = _gltf_to_mujoco(node.get("translation", [0,0,0]))
        moving = name in [f"caster_{k}" for k in ["FL","FR","RL","RR"]] or name in [f"wheel_{k}" for k in ["FL","FR","RL","RR"]] or name=="gate"
        if moving:
            parent = add(parent,"body",name="cart/"+name,pos=position)
            if name.startswith("caster_"):
                if mode=="swivel":
                    add(parent,"joint",name="cart/"+name+"_yaw",type="hinge",axis=[0,0,1],damping=c.get('caster_damping',.006),frictionloss=c.get('caster_friction',0.),armature=.0002)
                add(parent,"inertial",mass=.12,pos=[-.01,0,-.05],diaginertia=[.0002,.0002,.0002])
            elif name.startswith("wheel_"):
                # Bearing breakaway / rolling resistance scales with cart weight.
                # Native scaling='geometry' preserves the authored friction torque.
                rolling_torque=mass*9.81*c.get('rolling_resistance_coefficient',.012)*(.0625*scale)/4
                add(parent,"joint",name="cart/"+name+"_roll",type="hinge",axis=[0,1,0],damping=.001,frictionloss=rolling_torque,armature=.0001)
                transverse=wheel_mass*(.0625**2/4+.016**2/3)
                add(parent,"inertial",mass=wheel_mass,pos=[0,0,0],diaginertia=[transverse,wheel_mass*.0625**2/2,transverse])
                add(parent,"geom",name="cart/"+name+"_contact",type="cylinder",size=[.0625,.016],
                    quat=[.7071067812,.7071067812,0,0],material="cart_rubber",density=0,group=3,
                    condim=4,friction=[1.0,.004,.0002],solref=[.015,1])
                add(parent,"geom",name="cart/"+name+"_hub",type="cylinder",size=[.020,.017],
                    quat=[.7071067812,.7071067812,0,0],material="cart_metal",density=0,group=2,contype=0,conaffinity=0)
            else:
                add(parent,"joint",name="cart/gate_hinge",type="hinge",axis=[0,1,0],limited="true",range=[-1.25,.02],damping=.15,stiffness=1.5)
                add(parent,"inertial",mass=.55,pos=[0,0,-.16],diaginertia=[.009,.012,.006])
        if "mesh" in node:
            mesh = geometry["meshes"][node["mesh"]]
            for primitive in mesh["primitives"]:
                vertices = np.asarray(primitive["vertices"]).reshape(-1,3)
                vertices = _gltf_to_mujoco(vertices*np.asarray(node.get("scale",[1,1,1])) + node.get("translation",[0,0,0]))
                if primitive["material"] == 1:
                    for offset in range(0,len(vertices),4):
                        _wire_quad(parent,vertices[offset:offset+4],counter)
                else:
                    name_id=f"cart_mesh_{next(counter)}"
                    add(asset,"mesh",name=name_id,vertex=vertices.reshape(-1),face=primitive["faces"])
                    add(parent,"geom",name="cart/visual_"+name_id,type="mesh",mesh=name_id,
                        material="cart_rubber" if "tyre" in name else "cart_metal",density=0,group=2,contype=0,conaffinity=0)
        for child in node.get("children",[]):
            emit(child,parent)

    for node_id in geometry["roots"]:
        emit(node_id, body)
    # Plastic grip sleeve and folded child seat, at real cart dimensions.
    grip=body
    if config.get('brake'):
        brake=config['brake']
        grip=add(body,'body',name='cart/press_handle',gravcomp=[1])
        add(grip,'inertial',mass=[handle_mass],pos=[-.506,0,1.025],diaginertia=[.007,.00012,.007])
        add(grip,'joint',name='cart/handle_press',type='slide',axis=[0,0,-1],limited='true',range=[0,brake['travel_m']/scale],
            stiffness=[brake['spring_stiffness']],damping=[brake['spring_damping']],armature=[.005],springref=[0],solreflimit=[.01,1],solimplimit=[.99,.999,.001])
        for y in [-.23,.23]:
            rod(body,f'cart/handle_slider_{y}',[-.506,y,.94],[-.506,y,1.025],.009,'corral_metal')
            rod(grip,f'cart/handle_collar_{y}',[-.506,y,1.003],[-.506,y,1.025],.015,'cart_rubber')
    rod(grip,"cart/red_push_grip",[-.506,-.238,1.025],[-.506,.238,1.025],.018,"cart_grip")
    for y in [-.252,.252]:
        add(grip,"geom",name=f"cart/grip_end_{y}",type="sphere",size=[.023],pos=[-.506,y,1.025],
            material="cart_grip",density=0,contype=0,conaffinity=0,group=2)
    add(body,"geom",name="cart/child_seat",type="box",size=[.10,.175,.012],pos=[-.28,0,.74],
        material="cart_grip",density=0,contype=0,conaffinity=0,group=2)
    # Chassis collision rods are separate from the concave visual mesh, never one box hull.
    for y in [-.215,.215]:
        rod(body,f"cart/chassis_{y}",[-.40,y,.20],[.42,y*.75,.20],.014,group=3)
        rod(body,f"cart/upright_{y}",[-.39,y,.23],[-.50,y,1.00],.014,group=3)
    spacing=interactions.get('bar_grasp_half_spacing_m',.164)/scale if interactions else .20
    for y,label in [(spacing,"left"),(-spacing,"right")]:
        add(grip,"site",name="task/cart_handle_"+label,pos=[-.506,y,1.025],type="sphere",size=[.007],rgba=[.9,.9,.1,.5],group=4)
    if interactions is not None:
        from humble.envs.scenes.interaction import interaction_pair
        offset=np.asarray(interactions['bar_grasp_palm_offset'])/scale
        interaction_pair(grip,'task/cart_interaction',[
            (np.array([-.506,spacing,1.025])+offset,[0,1,0,0]),
            (np.array([-.506,-spacing,1.025])+offset,[0,1,0,0])],
            clearance=interactions['precontact_clearance'],local_scale=scale)
    return body


def add_corral(world, config):
    c = config["corral"]
    yaw = c["yaw"]
    scale=float(c.get("scale",config["cart"].get("scale",1.0)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Corral scale must be finite and positive")
    frame=add(world,"frame",name="corral/scale_frame",pos=[*c["xy"],0],
              quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)],scale=scale,scaling="geometry")
    body=add(frame,"body",name="task/corral")
    half, width=c["length"]/2,c["inner_width"]/2
    # Open entry at -X, side wheel guides at floor height, a U-shaped steel rack.
    for y in [-width,width]:
        rod(body,f"corral/ground_rail_{y}",[-half,y,.034],[half,y,.034],.024,"corral_metal")
        rod(body,f"corral/side_rail_{y}",[-half,y,.58],[half,y,.58],.026,"corral_metal")
        for x in [-half,half]:
            rod(body,f"corral/post_{x}_{y}",[x,y,.035],[x,y,.58],.026,"corral_metal")
            add(body,"geom",name=f"corral/foot_{x}_{y}",type="box",size=[.075,.055,.008],pos=[x,y,.008],material="corral_metal")
    rod(body,"corral/back_rail",[half,-width,.58],[half,width,.58],.026,"corral_metal")
    rod(body,"corral/wheel_stop",[half,-width,.07],[half,width,.07],.024,"corral_metal")
    # Paint lies above the floor but has no contact, unlike all of the steel rails.
    for y in [-width-.07,width+.07]:
        add(body,"geom",name=f"corral/paint_{y}",type="box",size=[half+.1,.018,.001],pos=[0,y,.0015],
            material="goal_green",contype=0,conaffinity=0,group=2)
    for end in [-1,1]:
        add(body,"geom",name=f"corral/paint_end_{end}",type="box",size=[.018,width+.09,.001],pos=[end*(half+.1),0,.0015],
            material="goal_green",contype=0,conaffinity=0,group=2)
    for y in [-.13,.13]:
        rod(body,f"corral/arrow_{y}",[-.25,y,.006],[0,0,.006],.012,"paint_white",collision=False)
    rod(body,"corral/arrow_stem",[-.35,0,.006],[.12,0,.006],.012,"paint_white",collision=False)
    add(body,"site",name="task/parking_goal",type="box",size=[.54,.30,.006],pos=[0,0,.02],rgba=[.1,.8,.3,.18],group=4)
    return body
