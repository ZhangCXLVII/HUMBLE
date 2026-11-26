"""Shared task assembly and robot-specific model dispatch."""
from humble.envs.scenes.geometry import add, add_crate, add_cart, add_corral
from humble.envs.paths import WorkspacePaths
from humble.benchmark.tasks import TASKS as SCENES, load_config


def populate_task(world,asset,config,paths,interactions):
    if config["type"]=="box_stack":
        add_crate(world,"source_box",config["source"],interactions)
        add_crate(world,"target_box",config["target"],interactions)
        goal_z=2*config["target"]["half_size"][2]+config["source"]["half_size"][2]
        add(world,"site",name="task/stack_goal",type="box",size=config["source"]["half_size"],
            pos=[*config["target"]["xy"],goal_z],rgba=[.2,.9,.3,.12],group=4)
    else:
        add_cart(world,asset,config,paths.cart,interactions)
        add_corral(world,config)


def build_scene(scene,paths=None,*,force=False,robot="g1"):
    paths=paths or WorkspacePaths.discover()
    if robot=="g1":
        from humble.envs.robots.g1.model import build_g1_scene
        return build_g1_scene(scene,paths,force=force)
    if robot=="r1_pro":
        from humble.envs.robots.r1_pro.model import build_r1_scene
        return build_r1_scene(scene,paths,force=force)
    raise ValueError("Unknown robot: "+robot)
