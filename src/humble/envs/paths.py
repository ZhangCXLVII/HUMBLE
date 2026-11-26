"""The single authority for code, data and runtime paths."""
from dataclasses import dataclass
from pathlib import Path
import os
import re


@dataclass(frozen=True)
class WorkspacePaths:
    repo: Path
    assets: Path
    dataset: Path
    ckpt: Path
    runtime: Path

    @classmethod
    def discover(cls):
        def setting(name,default):return os.environ.get('HUMBLE_'+name,os.environ.get('AH_'+name,default))
        package=Path(__file__).resolve().parents[1]
        source_checkout=package.parent.name=='src'
        repo = Path(setting('REPO_ROOT',package.parent.parent if source_checkout else Path.cwd())).resolve()
        home = Path(setting('HOME',repo.parent if source_checkout else Path.home()/'.humble')).resolve()
        paths = cls(repo,
                    Path(setting('ASSETS_ROOT', repo / 'assets')).resolve(),
                    Path(setting('DATASET_ROOT', home / 'Dataset')).resolve(),
                    Path(setting('CKPT_ROOT', home / 'CKPT')).resolve(),
                    Path(setting('RUNTIME_ROOT', home / 'runtime')).resolve())
        if paths.assets == repo or (paths.assets.is_relative_to(repo) and paths.assets != repo/'assets'):
            raise ValueError('In-repository assets must use the dedicated assets directory')
        for p in [paths.dataset, paths.ckpt, paths.runtime]:
            if p == repo or p.is_relative_to(repo):
                raise ValueError(f"Datasets, checkpoints and runtime must be outside the source repository: {p}")
        return paths

    @property
    def package(self):return Path(__file__).resolve().parents[1]

    def robot_package(self, robot):
        if robot not in ('g1','r1_pro'):raise ValueError('Unknown robot: '+robot)
        return self.package/'envs/robots'/robot

    def robot_config(self, robot):return self.robot_package(robot)/'config.toml'

    def robot_resources(self, robot):return self.robot_package(robot)/'resources.json'

    @property
    def interaction_config(self):return self.package/'envs/scenes/interaction.toml'

    @property
    def task_configs(self):return self.package/'benchmark/tasks'

    @property
    def teleop_config(self):return self.package/'tools/teleop/config.toml'

    @property
    def robot(self):
        return self.assets / "robots/unitree_g1/mujoco4/g1.xml"

    @property
    def weights(self):
        return self.ckpt / "realmimic/g1_86k"

    @property
    def cart(self):
        return self.assets / "objects/shopping_cart/tevy_v1"

    @property
    def scenes(self):
        return self.assets / "scenes"

    def scene_directory(self, scene, robot="g1"):
        return self.scenes / robot / scene

    def resource_root(self, kind):
        roots = {"assets": self.assets, "dataset": self.dataset, "ckpt": self.ckpt, "runtime": self.runtime}
        if kind not in roots:
            raise ValueError(f"Unknown resource root: {kind}")
        return roots[kind]

    def run_paths(self, run_id):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
            raise ValueError("run_id must be a simple identifier, never a path")
        # Resolve future experiment paths only; never create directories here.
        experiment = self.ckpt / "sys2" / run_id
        return {"checkpoints": experiment,
                "logs": experiment / "logs",
                "artifacts": experiment / "artifacts"}
