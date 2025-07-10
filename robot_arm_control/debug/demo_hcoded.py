#!/usr/bin/env python3
"""
right_arm_pick_and_place.py
───────────────────────────
• Pose 1  →  open gripper
• Pose 2  →  close gripper
• Pose 3  →  move only
• Pose 4  →  open gripper again, then finish
"""

import time, math
from typing import Tuple, List

import numpy as np
import pinocchio as pin           # only for nicely formatted rpy
from G1_cartsian_commander import CartesianArmInterface
from Dex3_controller      import Dex3Gripper
from move_basic          import G1Controller
# ── init DDS ──────────────────────────────────────────────────────────
from unitree_sdk2py.core.channel import ChannelFactoryInitialize


# ── helpers ──────────────────────────────────────────────────────────
def _mat_to_rpy_deg(R: np.ndarray) -> Tuple[float, float, float]:
    """3×3 rotation → (roll, pitch, yaw) *degrees*."""
    return tuple(map(math.degrees, pin.rpy.matrixToRpy(R)))


def nice_pose(T: np.ndarray) -> str:
    xyz = T[:3, 3]
    rpy = _mat_to_rpy_deg(T[:3, :3])
    return (f"xyz=({xyz[0]: .3f} {xyz[1]: .3f} {xyz[2]: .3f})  "
            f"rpy=({rpy[0]:6.1f} {rpy[1]:6.1f} {rpy[2]:6.1f})°")


# ── right-arm Cartesian targets (x y z r p y deg) ───────────────────
poses: List[Tuple[float, ...]] = [
    (0.10435, 0.52256, 0.25462,   7.2,   5.4, -37.0),   # 1 – open
    (0.33816, 0.23061, 0.22635,   1.2,  -3.7,  -9.4),   # 2 – close
    (0.23032, 0.29179, 0.46744,  24.0, -42.9, -34.9),   # 3
    (0.10435, 0.52256, 0.25462,   7.2,   5.4, -37.0)    # 4 – open again
]

# which gripper action at each index?  None / "open" / "close"
grip_cmd = ["open", "close", None, "open"]


# ── bring up arms + gripper ──────────────────────────────────────────
arm   = CartesianArmInterface()     # IK wrapper
grip  = Dex3Gripper()               # finger controller

time.sleep(2.0)                     # let DDS populate

# freeze LEFT wrist where it is (optional)
TL0, _ = arm.current_ee_pose()
arm.go_to_pose_single("left",
                      x=TL0[0, 3], y=TL0[1, 3], z=TL0[2, 3],
                      roll=0, pitch=0, yaw=0,
                      max_cart_step=0.005, hz=120)

# ── run the sequence ────────────────────────────────────────────────
for k, (target, action) in enumerate(zip(poses, grip_cmd), 1):
    x, y, z, roll, pitch, yaw = target
    print(f"\nPose {k}  →  {target}")

    # 1) move right wrist
    arm.go_to_pose_single("right",
                          x=x, y=y, z=z,
                          roll=roll, pitch=pitch, yaw=yaw,
                          max_cart_step=0.005, hz=120)

    # 2) possible gripper action after the move
    if action == "open":
        print("   gripper: OPEN")
        grip.open_hand("right", duration=1.5)
    elif action == "close":
        print("   gripper: CLOSE")
        grip.close_hand("right", duration=1.5)
    time.sleep(1)                 # small dwell
    # 3) display actual right-hand FK
    _, TR = arm.current_ee_pose()
    print("   reached :", nice_pose(TR))

    time.sleep(0.5)                 # small dwell


# ── tidy up ──────────────────────────────────────────────────────────
print("\nSequence done – releasing finger torque …")
grip.release_hand("right")          # or release_all() for both
print("Finished.")
