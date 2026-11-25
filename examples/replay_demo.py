"""python run.py python examples/replay_demo.py --dataset-id teleop_v1

Replays saved measured states, without advancing physics or the controller.
"""
import argparse
from humble.tools.replay import replay

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", default="teleop_v1")
    args = parser.parse_args()
    replay(args.dataset_id, open_browser=True, source="teleop")
