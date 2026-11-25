"""Versioned task definitions and physical scene constraints."""
import tomllib
import numpy as np
from humble.envs.paths import WorkspacePaths

TASKS = ("box_stack", "cart_fixed", "cart_brake_straight", "cart_swivel")


def load_config(scene, paths=None):
    paths = paths or WorkspacePaths.discover()
    if scene not in TASKS:
        raise ValueError(f"Unknown scene {scene}; choose {TASKS}")
    config=tomllib.loads((paths.task_configs / f"{scene}.toml").read_text(encoding="utf8"))
    if config.get("wheel_mode")=="fixed":
        start=np.asarray(config["cart"]["xy"]);goal=np.asarray(config["corral"]["xy"])
        yaw=config["cart"]["yaw"];forward=np.array([np.cos(yaw),np.sin(yaw)])
        offset=goal-start
        if abs(float(offset@np.array([-forward[1],forward[0]])))>1e-8 or offset@forward<=0 or abs(config["corral"]["yaw"]-yaw)>1e-8:
            raise ValueError("A fixed-wheel cart needs a return bay directly ahead with the same heading")
    return config

