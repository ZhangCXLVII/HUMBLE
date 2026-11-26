"""Public HUMBLE command line. Heavy data dependencies are loaded separately."""
import argparse
import importlib
import json
from pathlib import Path


def main():
    from humble import __version__
    from humble.benchmark.tasks import TASKS, load_config
    from humble.envs.robots.registry import ROBOTS
    parser = argparse.ArgumentParser(prog="humble", description="HUMBLE: MuJoCo task-space teleoperation")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("setup", help="Download pinned runtime assets and policy; no training data")
    p.add_argument("--no-video", action="store_true");p.add_argument("--data", action="store_true")
    p.add_argument("--asset-bundle", type=Path)
    p.add_argument("--robot", choices=ROBOTS, default="g1")
    p = commands.add_parser("doctor", help="Check resources, controller identity and optional standing smoke tests")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--robot", choices=ROBOTS, default="g1")
    commands.add_parser("robots", help="List supported robot configurations")
    commands.add_parser("tasks", help="List tasks and instructions")
    commands.add_parser("paths", help="Show code/assets/dataset/checkpoint/runtime locations")
    for name in ["build", "check"]:
        p = commands.add_parser(name)
        p.add_argument("--task", "--scene", choices=TASKS);p.add_argument("--all", action="store_true")
        p.add_argument("--robot", choices=ROBOTS, default="g1")
        if name == "build":p.add_argument("--force", action="store_true")
        else:p.add_argument("--contracts-only", action="store_true")
    for name in ["teleop", "view", "manage"]:
        p = commands.add_parser(name, help="Keyboard/mouse task-space control" if name == "teleop" else None)
        if name == "manage":p.add_argument("action", choices=["start", "stop", "status"])
        p.add_argument("--task", "--scene", choices=TASKS, default="cart_fixed")
        p.add_argument("--port", type=int, default=8081 if name != "view" else 8080)
        p.add_argument("--open", action="store_true");p.add_argument("--dataset-id", default="teleop_v1")
        p.add_argument("--no-video", action="store_true")
        p.add_argument("--robot", choices=ROBOTS, default="g1")
        if name == "manage":
            p.add_argument("--teleop", action="store_true", help=argparse.SUPPRESS)
            p.add_argument("--inspect", action="store_true")
    p = commands.add_parser("replay", help="Replay measured robot/object states")
    p.add_argument('--robot',choices=ROBOTS)
    p.add_argument("--dataset-id", default="teleop_v1");p.add_argument("--port", type=int, default=8082)
    p.add_argument("--source", choices=["teleop", "scripted_expert"], default="teleop");p.add_argument("--open", action="store_true")
    p = commands.add_parser("export", help="Export a saved recording as native-rate LeRobot v3 datasets")
    p.add_argument('--robot',choices=ROBOTS,default='g1')
    p.add_argument("--episode", type=Path);p.add_argument("--task", "--scene", choices=TASKS)
    p.add_argument("--dataset-id", default="teleop_v1");p.add_argument("--status-file", type=Path)
    p = commands.add_parser("evaluate", help="Evaluate a module:callable policy over seeded initial states")
    p.add_argument("--policy", required=True);p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4]);p.add_argument("--max-steps", type=int)
    p.add_argument("--output", type=Path)
    args = parser.parse_args()
    from humble.envs.paths import WorkspacePaths
    paths = WorkspacePaths.discover()
    if args.command == "setup":
        from humble.tools.setup import install
        install(video=not args.no_video, data=args.data, asset_bundle=args.asset_bundle, robot=args.robot);return
    if args.command == "doctor":
        from humble.tools.setup import doctor
        result = doctor(smoke=args.smoke, robot=args.robot);print(json.dumps(result, indent=2))
        if not result["ok"]:raise SystemExit("Run python run.py setup to prepare missing resources")
        return
    if args.command == "robots":
        print(json.dumps([{"id":"g1","body_dof":29,"gripper":"Dex3-1","controller":"frozen RealMimic"},
            {"id":"r1_pro","body_dof":18,"gripper":"Galaxea G1 parallel (2 commands)","chassis_dof":6,"controller":"coupled SE(3) IK + native joint servos"}],indent=2));return
    if args.command == "tasks":
        print(json.dumps([{"id": t, "name": load_config(t)["name"], "instruction": load_config(t)["instruction"],
                           "teleop": True, "complete_task_demonstrations_validated": False} for t in TASKS], ensure_ascii=False, indent=2));return
    if args.command == "paths":
        print(json.dumps({n: str(getattr(paths, n)) for n in ["repo", "assets", "dataset", "ckpt", "runtime"]}, indent=2));return
    if args.command == "teleop":
        if not args.no_video:
            from humble.tools.setup import ensure_profile
            ensure_profile("video", paths)
        from humble.tools.teleop.viewer import teleop
        teleop(args.task, args.port, args.open, dataset_id=args.dataset_id, video=not args.no_video, robot=args.robot);return
    if args.command == "view":
        from humble.envs.viewer import view
        view(args.task, args.port, args.open, robot=args.robot);return
    if args.command == "manage":
        from humble.tools.service import manage
        manage(args.action, args.task, args.port, args.open, mode="view" if args.inspect else "teleop",
               dataset_id=args.dataset_id, video=False if args.no_video else None, robot=args.robot);return
    if args.command == "replay":
        from humble.tools.replay import replay
        replay(args.dataset_id, args.port, args.open, source=args.source, robot=args.robot);return
    if args.command == "export":
        from humble.tools.setup import run_data_module
        arguments = ["--episode", str(args.episode)] if args.episode else ["--scene", args.task or "box_stack", "--dataset-id", args.dataset_id,"--robot",args.robot]
        if args.status_file:arguments += ["--status-file", str(args.status_file)]
        run_data_module("humble.tools.export", arguments);return
    if args.command == "evaluate":
        from humble.benchmark.evaluate import evaluate
        module, sep, name = args.policy.partition(":")
        if not sep:parser.error("--policy must be module:callable")
        policy = getattr(importlib.import_module(module), name)
        output = args.output or paths.runtime / "evaluations" / (args.task + ".json")
        print(json.dumps(evaluate(policy, args.task, args.seeds, max_steps=args.max_steps, output=output), indent=2));return
    selected = TASKS if args.all else [args.task or "box_stack"]
    if args.command == "build":
        from humble.envs.scenes import build_scene
        for task in selected:print(build_scene(task, force=args.force, robot=args.robot))
    elif args.contracts_only:
        import unittest
        suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(paths.repo / "tests/unit"), pattern=pattern)
                                   for pattern in ["test_contracts.py", "test_release.py"])
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
    else:
        if args.robot != 'g1':
            from humble.tools.setup import doctor
            report=doctor(smoke=True,robot=args.robot);print(json.dumps(report,indent=2))
            if not report['ok']:raise SystemExit(1)
            return
        from humble.tools.validate import check_scenes
        check_scenes(selected)


if __name__ == "__main__":
    main()
