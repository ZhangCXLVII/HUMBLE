"""Small embodiment boundary; no robot-specific dependencies in teleop input."""
ROBOTS = ("g1", "r1_pro")


def robot_components(model, paths, kind="g1"):
    if kind == "g1":
        from .g1 import RobotMap
        from .g1.gripper import Dex3Controller
        return RobotMap(model, paths), Dex3Controller(model, paths)
    if kind == "r1_pro":
        from .r1_pro.robot import R1ProRobot
        from .r1_pro.gripper import ParallelGrippers
        return R1ProRobot(model, paths), ParallelGrippers(model, paths)
    raise ValueError("Unknown robot: " + kind)


def control_components(env):
    if env.robot.kind == "r1_pro":
        from humble.envs.robots.r1_pro.controller import R1ProController, R1ProAdapter
        return R1ProController(env), R1ProAdapter(env)
    from humble.envs.robots.g1.realmimic import FrozenRealMimic
    from humble.envs.robots.g1.reference import ReferenceAdapter
    return FrozenRealMimic(env.paths), ReferenceAdapter(env)
