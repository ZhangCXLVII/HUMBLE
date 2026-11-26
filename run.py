#!/usr/bin/env python3
"""HUMBLE quick start (Python 3.9+; all packages use an isolated uv runtime).

    python run.py setup
    python run.py teleop --task cart_fixed --open
    python run.py doctor --smoke
    python run.py --help
"""
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

UV_VERSION = '0.13.9'


def get_uv(runtime):
    filename = 'uv.exe' if os.name == 'nt' else 'uv'
    destination = runtime / 'tools' / filename
    if destination.is_file():
        return destination
    existing = shutil.which('uv')
    if existing:
        return Path(existing)
    machine = platform.machine().lower()
    architecture = 'aarch64' if machine in ['arm64', 'aarch64'] else 'x86_64' if machine in ['amd64', 'x86_64'] else None
    systems = {'Darwin': 'apple-darwin', 'Linux': 'unknown-linux-gnu', 'Windows': 'pc-windows-msvc'}
    if architecture is None or platform.system() not in systems:
        raise SystemExit('Unsupported uv platform. Install uv from https://docs.astral.sh/uv/ first.')
    suffix = '.zip' if os.name == 'nt' else '.tar.gz'
    asset_name = 'uv-' + architecture + '-' + systems[platform.system()] + suffix
    request = urllib.request.Request('https://api.github.com/repos/astral-sh/uv/releases/tags/' + UV_VERSION,
                                     headers={'User-Agent': 'HUMBLE/0.1.0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    asset = next((a for a in release['assets'] if a['name'] == asset_name), None)
    if not asset or not asset.get('digest', '').startswith('sha256:'):
        raise SystemExit('Unable to verify uv release metadata; install uv from its official site.')
    print('Installing an isolated uv runtime...', flush=True)
    with urllib.request.urlopen(asset['browser_download_url'], timeout=90) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != asset['digest'].split(':', 1)[1]:
        raise SystemExit('uv archive checksum mismatch')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if suffix == '.zip':
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            candidates = [n for n in archive.namelist() if n.rsplit('/', 1)[-1] == filename]
            if len(candidates) != 1:
                raise SystemExit('Unexpected uv archive layout')
            binary = archive.read(candidates[0])
    else:
        with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as archive:
            candidates = [m for m in archive.getmembers() if m.isfile() and m.name.rsplit('/', 1)[-1] == filename]
            if len(candidates) != 1:
                raise SystemExit('Unexpected uv archive layout')
            binary = archive.extractfile(candidates[0]).read()
    temporary = destination.with_name(filename + '.partial')
    temporary.write_bytes(binary);temporary.chmod(0o755);temporary.replace(destination)
    return destination


def main():
    if sys.version_info < (3, 9):
        raise SystemExit('The launcher needs Python 3.9+. It will manage Python 3.12 for the simulator.')
    repo = Path(__file__).resolve().parent
    def setting(name, default):
        return os.environ.get('HUMBLE_' + name, os.environ.get('AH_' + name, default))
    workspace = Path(setting('HOME', repo.parent)).resolve()
    runtime = Path(setting('RUNTIME_ROOT', workspace / 'runtime')).resolve()
    arguments = sys.argv[1:]
    if arguments and arguments[0] in ['humble', 'ah-scenes']:
        arguments = arguments[1:]
    if not arguments:
        print(__doc__)
        return 0
    env = os.environ.copy()
    roots = {'HOME': workspace, 'REPO_ROOT': repo, 'RUNTIME_ROOT': runtime,
             'ASSETS_ROOT': Path(setting('ASSETS_ROOT', repo / 'assets')).resolve(),
             'DATASET_ROOT': Path(setting('DATASET_ROOT', workspace / 'Dataset')).resolve(),
             'CKPT_ROOT': Path(setting('CKPT_ROOT', workspace / 'CKPT')).resolve()}
    if roots['ASSETS_ROOT']==repo or (roots['ASSETS_ROOT'].is_relative_to(repo) and roots['ASSETS_ROOT']!=repo/'assets'):
        raise SystemExit('In-repository assets must use HUMBLE/assets.')
    if any(p == repo or p.is_relative_to(repo) for k, p in roots.items() if k in ['DATASET_ROOT','CKPT_ROOT','RUNTIME_ROOT']):
        raise SystemExit('Datasets, checkpoints and runtime must be outside the source repository.')
    for name, value in roots.items():
        env['HUMBLE_' + name] = str(value)
    for name, value in {'UV_CACHE_DIR': runtime / 'cache/uv', 'UV_PYTHON_INSTALL_DIR': runtime / 'python',
                        'UV_PYTHON_BIN_DIR': runtime / 'tools', 'UV_PROJECT_ENVIRONMENT': runtime / 'envs/sim',
                        'XDG_CACHE_HOME': runtime / 'cache', 'XDG_CONFIG_HOME': runtime / 'config'}.items():
        env[name] = str(value)
    env.update(UV_PYTHON_PREFERENCE='only-managed', UV_NO_MODIFY_PATH='1', PYTHONNOUSERSITE='1')
    for name in ['VIRTUAL_ENV', 'PYTHONHOME', 'PYTHONPATH']:
        env.pop(name, None)
    uv = get_uv(runtime)
    command = [str(uv), '--no-config', 'run', '--frozen']
    if arguments[0] == 'python':
        command += arguments
    else:
        command += ['humble', *arguments]
    return subprocess.call(command, cwd=repo, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
