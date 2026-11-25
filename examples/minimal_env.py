"""Run after setup: python run.py python examples/minimal_env.py

The example holds the measured initial pose. It is not a successful task policy.
"""
import humble

env = humble.make("cart_fixed")
try:
    observation, info = env.reset(seed=0)
    action = env.hold_action()
    for _ in range(100):
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    print({"task": info["scene"], "success": info["is_success"], "observation_shapes": {k: v.shape for k, v in observation.items()}})
finally:
    env.close()
