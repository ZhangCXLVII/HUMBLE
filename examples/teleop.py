"""python run.py python examples/teleop.py --robot r1_pro --task cart_fixed

1/2 select left/right. Drag in the scene to move the hand; wheel changes height.
Option/Alt+drag rotates the wrist; Option/Alt+wheel rolls it. Space opens/closes
the selected gripper. WASD/QE/RF move the body. Enter starts/stops
recording, followed by review and Save/Discard. Backspace resets.
"""
import argparse
from humble.tools.teleop.viewer import teleop

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robot',choices=['g1','r1_pro'],default='g1')
    p.add_argument('--task',default='cart_fixed');p.add_argument('--no-video',action='store_true')
    args=p.parse_args()
    from humble.tools.setup import ensure_profile
    if not args.no_video:ensure_profile('video')
    teleop(args.task,robot=args.robot,port=8083 if args.robot=='r1_pro' else 8081,
           video=not args.no_video,open_browser=True)
