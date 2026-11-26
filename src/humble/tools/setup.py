"""Prepare local assets and optional isolated data tools using existing manifests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

from humble.envs.paths import WorkspacePaths


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def uv_path(paths):
    bundled = paths.runtime / "tools" / ("uv.exe" if os.name == "nt" else "uv")
    found = str(bundled) if bundled.exists() else shutil.which("uv")
    if not found:
        raise RuntimeError("Run 'python run.py setup' to install the isolated runtime first.")
    return found


def runtime_environment(paths):
    env = os.environ.copy()
    for name, value in {"HOME": paths.repo.parent, "REPO_ROOT": paths.repo,
                        "ASSETS_ROOT": paths.assets, "DATASET_ROOT": paths.dataset,
                        "CKPT_ROOT": paths.ckpt, "RUNTIME_ROOT": paths.runtime}.items():
        env["HUMBLE_" + name] = str(value)
    for name, value in {"UV_CACHE_DIR": paths.runtime / "cache/uv",
                        "UV_PYTHON_INSTALL_DIR": paths.runtime / "python",
                        "UV_PYTHON_BIN_DIR": paths.runtime / "tools",
                        "XDG_CACHE_HOME": paths.runtime / "cache",
                        "XDG_CONFIG_HOME": paths.runtime / "config"}.items():
        env[name] = str(value)
    env.update(PYTHONNOUSERSITE="1", UV_PYTHON_PREFERENCE="only-managed", UV_NO_MODIFY_PATH="1")
    for name in ["VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"]:
        env.pop(name, None)
    return env


def ensure_profile(profile, paths=None):
    paths = paths or WorkspacePaths.discover()
    names = {"video": "data", "lerobot": "data-validation"}
    if profile not in names:
        raise ValueError("Unknown data profile")
    root = paths.runtime / "envs" / names[profile]
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    project = paths.package / "tools/environments" / profile
    digest = hashlib.sha256((project / "uv.lock").read_bytes()).hexdigest()
    receipt = root / ".humble-lock"
    if python.exists() and receipt.exists() and receipt.read_text().strip() == digest:
        return python
    env = runtime_environment(paths);env["UV_PROJECT_ENVIRONMENT"] = str(root)
    subprocess.run([uv_path(paths), "--no-config", "sync", "--frozen", "--project", str(project)],
                   check=True, env=env)
    receipt.write_text(digest + "\n")
    return python


def run_data_module(module, arguments, *, profile="lerobot", paths=None):
    paths = paths or WorkspacePaths.discover()
    python = ensure_profile(profile, paths)
    # Load only HUMBLE from the simulator's package, keeping NumPy/PyAV/Torch
    # resolution within the data environment, even for a wheel installation.
    bootstrap = (
        "import importlib.util,pathlib,runpy,sys;"
        "p=pathlib.Path(sys.argv.pop(1));m=sys.argv.pop(1);"
        "s=importlib.util.spec_from_file_location('humble',p/'__init__.py',submodule_search_locations=[str(p)]);"
        "h=importlib.util.module_from_spec(s);sys.modules['humble']=h;s.loader.exec_module(h);"
        "sys.argv[0]=m;runpy.run_module(m,run_name='__main__')"
    )
    subprocess.run([str(python), "-c", bootstrap, str(paths.package), module, *arguments],
                   check=True, env=runtime_environment(paths))


def download(entry, destination):
    destination = Path(destination)
    if destination.exists() and sha256(destination) == entry["sha256"]:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    try:
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "HUMBLE/0.1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256(temporary) != entry["sha256"]:
            raise ValueError("Resource checksum mismatch: " + destination.name)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def extract_assets(archive, destination):
    """Only regular files/directories under assets are accepted from a bundle."""
    destination = Path(destination).resolve();destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination) or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe asset bundle member: " + member.name)
        bundle.extractall(destination, filter="data")


def install(*, video=True, data=False, asset_bundle=None, paths=None, robot="g1"):
    paths = paths or WorkspacePaths.discover()
    if robot == 'r1_pro':
        install_r1_pro(paths,video=video,data=data)
        return
    manifest = json.loads(paths.robot_resources('g1').read_text())
    ready = all((paths.assets / e["path"]).is_file() and sha256(paths.assets / e["path"]) == e["sha256"]
                for e in manifest["prepared_files"])
    if not ready:
        entry = manifest["asset_bundle"]
        if asset_bundle is None:
            archive = download(entry, paths.runtime / "cache/downloads" / entry["file"])
        else:
            archive = Path(asset_bundle)
            if sha256(archive) != entry["sha256"]:
                raise ValueError("Asset bundle checksum mismatch")
        extract_assets(archive, paths.assets)
    for entry in manifest["resources"]:
        download(entry, paths.resource_root(entry["root"]) / entry["path"])
    for entry in manifest["prepared_files"]:
        if sha256(paths.assets / entry["path"]) != entry["sha256"]:
            raise ValueError("Installed asset checksum mismatch: " + entry["path"])
    if video:
        ensure_profile("video", paths)
    if data:
        ensure_profile("lerobot", paths)
    from humble.envs.scenes import SCENES, build_scene
    for task in SCENES:
        build_scene(task, paths)
    receipt = paths.runtime / "resource-receipts/v0.1.0.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"version": "0.1.0", "manifest": manifest,
                                   "asset_root": str(paths.assets)}, indent=2) + "\n")
    print("HUMBLE is ready. Next: python run.py teleop --task cart_fixed --open")


def install_r1_pro(paths, *, video=True, data=False):
    manifest=json.loads(paths.robot_resources('r1_pro').read_text())
    destination=paths.assets/'robots/galaxea_r1_pro/upstream'
    with ThreadPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(lambda entry:download(entry,destination/entry['path']),manifest['files']))
    (destination/'SOURCE.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Task objects are shared with G1, but no G1 policy/weights are required.
    if not (paths.cart/'geometry.json').exists():
        shared=json.loads(paths.robot_resources('g1').read_text())['asset_bundle']
        archive=download(shared,paths.runtime/'cache/downloads'/shared['file'])
        extract_assets(archive,paths.assets)
    if video:ensure_profile('video',paths)
    if data:ensure_profile('lerobot',paths)
    from humble.envs.scenes import SCENES,build_scene
    for task in SCENES:build_scene(task,paths,robot='r1_pro')
    print('R1 Pro is ready. Next: python run.py teleop --robot r1_pro --task cart_fixed --port 8083 --open')


def doctor(*, smoke=False, paths=None, robot="g1"):
    import importlib.metadata
    paths = paths or WorkspacePaths.discover()
    result = {"version": "0.1.0", "python": sys.version.split()[0],
              "packages": {name: importlib.metadata.version(name) for name in
                           ["mujoco", "numpy", "onnxruntime", "gymnasium"]},
              "paths": {name: str(getattr(paths, name)) for name in ["repo", "assets", "dataset", "ckpt", "runtime"]}}
    result['robot']=robot
    manifest = json.loads(paths.robot_resources(robot).read_text())
    if robot=='r1_pro':
        entries=[(paths.assets/'robots/galaxea_r1_pro/upstream'/e['path'],e) for e in manifest['files']]
    else:
        entries = [(paths.assets / e["path"], e) for e in manifest["prepared_files"]]
        entries += [(paths.resource_root(e["root"]) / e["path"], e) for e in manifest["resources"]]
    result["resources_valid"] = all(p.is_file() and sha256(p) == e["sha256"] for p, e in entries)
    if robot=='g1':
        from humble.envs.robots.g1 import realmimic
        result["frozen_controller_valid"] = sha256(realmimic.__file__) == manifest["frozen_controller_sha256"]
    else:
        result['frozen_controller_valid']=None
        result['controller']='coupled SE(3) IK + joint servos (no RealMimic)'
    if smoke and result["resources_valid"]:
        from humble.envs.env import TaskEnv
        from humble.envs.robots.registry import control_components
        from humble.benchmark.tasks import TASKS
        scenes = []
        for task in TASKS:
            env = TaskEnv(task, paths=paths,robot=robot);tracker,_ = control_components(env)
            tracker.reset(env.robot.state(env.data));minimum = 10.
            for _ in range(100):
                state = env.robot.state(env.data)
                target = tracker.act(state, tracker.standing_reference(state))
                env.step(target);tracker.observe_transition(env.robot.state(env.data))
                minimum = min(minimum, float(env.robot.state(env.data)[2]))
            scenes.append({"task": task, "sim_seconds": 2., "min_pelvis_height": minimum,
                           "actuators": int(env.model.nu), "passed": minimum > .65})
        result["smoke"] = scenes
    result["ok"] = result["resources_valid"] and (robot=='r1_pro' or result["frozen_controller_valid"]) and all(s["passed"] for s in result.get("smoke", []))
    return result
