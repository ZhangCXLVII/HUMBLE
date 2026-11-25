"""Evaluate a callable policy using fixed tasks, seeds and physical success."""
import json
from pathlib import Path
import numpy as np


def evaluate(policy, task, seeds=(0, 1, 2, 3, 4), *, max_steps=None, output=None):
    """policy(observation) returns a RootEEFReference or (reference, closure).

    The policy receives no root/object world state. Reset randomization is seeded.
    Results report measured success, including failures, without filtering them.
    """
    import humble
    seeds = tuple(seeds)
    if not seeds or (max_steps is not None and max_steps < 1):
        raise ValueError('Evaluation needs at least one seed and a positive step budget')
    env = humble.make(task)
    episodes = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=int(seed), options={"randomize": True})
            if hasattr(policy, "reset"):
                policy.reset()
            budget = max_steps or round(env.sim.config["episode_seconds"] / env.sim.dt)
            terminated = truncated = False
            for step in range(budget):
                command = policy(observation)
                reference, closure = command if isinstance(command, tuple) else (command, (0., 0.))
                observation, _, terminated, truncated, info = env.step(reference, closure)
                if terminated or truncated:
                    break
            episodes.append({"seed": int(seed), "steps": step + 1, "success": bool(info["is_success"]),
                             "robot_fallen": bool(info.get("robot_fallen", False)),
                             "terminated": bool(terminated), "truncated": bool(truncated or step + 1 == budget),
                             "metrics": info["metrics"]})
    finally:
        env.close()
    result = {"version": humble.__version__, "task": task, "control_hz": 50,
              "success_rate": float(np.mean([e["success"] for e in episodes])), "episodes": episodes}
    if output is not None:
        path = Path(output);path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    return result
