#!/usr/bin/env python3
"""
debug_zero_torque_capture.py

Streams the wrists in zero-torque mode and prints / logs

    • world-frame  (W)  xyz rpy[deg]
    • camera-frame (C)  xyz rpy[deg]

Press  s <Enter>  to save the current pose,
       q <Enter>  to quit (saved poses are printed on exit).
"""
from __future__ import annotations
import threading, queue, sys, time, atexit, math
from typing import List, Tuple

import numpy as np
import pinocchio as pin

from robot_arm_ik import G1_29_ArmIK
from robot_arm    import G1_29_ArmController

# ───────────────────────────────── helpers ──────────────────────────
def _stdin_listener(q: queue.Queue[str]) -> None:
    for line in sys.stdin:
        q.put(line.strip().lower())
        if line.strip().lower() in {"q", "quit", "exit"}:
            break

def _mat_to_rpy_deg(R: np.ndarray) -> Tuple[float, float, float]:
    """3×3 rotation → roll-pitch-yaw (deg, XYZ-fixed)."""
    r, p, y = pin.rpy.matrixToRpy(R)
    return math.degrees(r), math.degrees(p), math.degrees(y)

# ────────────────────────────────────────────────────────────────────
def main() -> None:
    ik   = G1_29_ArmIK(Unit_Test=True, Visualization=False)
    ctrl = G1_29_ArmController()

    # frame-id of the RealSense D435 (camera) in the reduced model
    CAM_ID = ik.reduced_robot.model.getFrameId("d435_link")

    ctrl.ramp_weight_up(step=0.02, dt=0.02)
    atexit.register(lambda: ctrl.ramp_weight_down(step=0.01, dt=0.02))

    cmd_q: queue.Queue[str] = queue.Queue()
    threading.Thread(target=_stdin_listener, args=(cmd_q,), daemon=True).start()

    pose_log: List[Tuple[np.ndarray, np.ndarray]] = []

    hz, dt = 50, 1/50
    print("Zero-torque running –  s ↵ = save,  q ↵ = quit\n")

    try:
        while True:
            # 1 – echo current q back ⇒ τ≈0
            q_now = ctrl.get_current_dual_arm_q()
            ctrl.ctrl_dual_arm(q_now, np.zeros_like(q_now))

            # 2 – forward kinematics (world frame)
            TL = ik.get_end_effector_pose("left",  q_now)
            TR = ik.get_end_effector_pose("right", q_now)

            # camera transform in world
            data = pin.Data(ik.reduced_robot.model)
            pin.forwardKinematics(ik.reduced_robot.model, data, q_now)
            pin.updateFramePlacements(ik.reduced_robot.model, data)
            T_cam = data.oMf[CAM_ID].homogeneous
            T_cam_inv = np.linalg.inv(T_cam)

            # wrists in camera frame
            TL_c = T_cam_inv @ TL
            TR_c = T_cam_inv @ TR

            # split into xyz & rpy
            l_xyz, r_xyz = TL[:3, 3], TR[:3, 3]
            l_rpy, r_rpy = _mat_to_rpy_deg(TL[:3,:3]), _mat_to_rpy_deg(TR[:3,:3])

            l_xyz_c, r_xyz_c = TL_c[:3, 3], TR_c[:3, 3]
            l_rpy_c, r_rpy_c = _mat_to_rpy_deg(TL_c[:3,:3]), _mat_to_rpy_deg(TR_c[:3,:3])

            # live console line
            print(
                f"\rW L {l_xyz[0]: .3f} {l_xyz[1]: .3f} {l_xyz[2]: .3f} "
                f"rpy {l_rpy[0]:6.1f} {l_rpy[1]:6.1f} {l_rpy[2]:6.1f}° | "
                f"R {r_xyz[0]: .3f} {r_xyz[1]: .3f} {r_xyz[2]: .3f} "
                f"rpy {r_rpy[0]:6.1f} {r_rpy[1]:6.1f} {r_rpy[2]:6.1f}° || "
                f"C L {l_xyz_c[0]: .3f} {l_xyz_c[1]: .3f} {l_xyz_c[2]: .3f} "
                f"rpy {l_rpy_c[0]:6.1f} {l_rpy_c[1]:6.1f} {l_rpy_c[2]:6.1f}° | "
                f"R {r_xyz_c[0]: .3f} {r_xyz_c[1]: .3f} {r_xyz_c[2]: .3f} "
                f"rpy {r_rpy_c[0]:6.1f} {r_rpy_c[1]:6.1f} {r_rpy_c[2]:6.1f}°",
                end="", flush=True)

            # 3 – keyboard
            while not cmd_q.empty():
                cmd = cmd_q.get_nowait()
                if cmd in {"s", "save"}:
                    pose_log.append((TL.copy(), TR.copy()))
                    print(f"\nSaved pose #{len(pose_log)}")
                elif cmd in {"q", "quit", "exit"}:
                    raise KeyboardInterrupt

            time.sleep(dt)

    except KeyboardInterrupt:
        pass

    finally:
        print("\nExiting – fading weight out …")
        ctrl.ramp_weight_down(step=0.01, dt=0.02)

        if pose_log:
            print("\nCaptured poses (world frame):")
            for i, (TL, TR) in enumerate(pose_log, 1):
                l_xyz, r_xyz = TL[:3, 3], TR[:3, 3]
                l_rpy = _mat_to_rpy_deg(TL[:3,:3])
                r_rpy = _mat_to_rpy_deg(TR[:3,:3])
                print(f"{i:02d}:  L [{l_xyz[0]:.5f} {l_xyz[1]:.5f} {l_xyz[2]:.5f}] "
                      f"rpy [{l_rpy[0]:.1f} {l_rpy[1]:.1f} {l_rpy[2]:.1f}]   |   "
                      f"R [{r_xyz[0]:.5f} {r_xyz[1]:.5f} {r_xyz[2]:.5f}] "
                      f"rpy [{r_rpy[0]:.1f} {r_rpy[1]:.1f} {r_rpy[2]:.1f}]")
        else:
            print("No poses were saved.")

# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
