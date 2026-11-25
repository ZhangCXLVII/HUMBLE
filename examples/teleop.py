"""python run.py python examples/teleop.py

1/2 select left/right. Drag in the scene to move the hand; wheel changes height.
Option/Alt+drag rotates the wrist; Option/Alt+wheel rolls it. Space opens/closes
the selected three-finger hand. WASD/QE/RF move the body. Enter starts/stops
recording, followed by review and Save/Discard. Backspace resets.
"""
from humble.tools.teleop.viewer import teleop

if __name__ == "__main__":
    teleop("cart_fixed", open_browser=True)
