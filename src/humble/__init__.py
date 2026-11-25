"""HUMBLE: humanoid loco-manipulation with a fixed whole-body controller."""
__version__ = "0.1.0"


def make(task="box_stack", **kwargs):
    """Create the high-level environment; see examples/minimal_env.py."""
    from .envs.env import HumanoidEnv
    return HumanoidEnv(task, **kwargs)


def list_tasks():
    from .benchmark.tasks import TASKS
    return TASKS


def __getattr__(name):
    if name == "RootEEFReference":
        from .envs.contracts import RootEEFReference
        return RootEEFReference
    raise AttributeError(name)
