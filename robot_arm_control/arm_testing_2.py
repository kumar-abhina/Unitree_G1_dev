#!/usr/bin/env python3
"""
play_saved_cartesian.py – replay a list of Cartesian wrist poses
(XYZ + RPY deg for left & right) on a Unitree G1-29.
"""

import time, math, atexit
from typing import List, Tuple

import numpy as np
import pinocchio as pin

from robot_arm_ik import G1_29_ArmIK
from robot_arm    import G1_29_ArmController


# ───────────────────────── helpers ────────────────────────────────
def rpy_deg_to_quat(r: float, p: float, y: float) -> pin.Quaternion:
    """XYZ-fixed roll-pitch-yaw in **deg** → Pinocchio quaternion."""
    r, p, y = map(math.radians, (r, p, y))
    cr, sr = math.cos(r/2), math.sin(r/2)
    cp, sp = math.cos(p/2), math.sin(p/2)
    cy, sy = math.cos(y/2), math.sin(y/2)
    return pin.Quaternion(cr*cp*cy + sr*sp*sy,
                          sr*cp*cy - cr*sp*sy,
                          cr*sp*cy + sr*cp*sy,
                          cr*cp*sy - sr*sp*cy)


Pose = Tuple[np.ndarray, np.ndarray,               # L_xyz, R_xyz
             Tuple[float,float,float],             # L_rpy_deg
             Tuple[float,float,float]]             # R_rpy_deg


def play_cartesian_pair(
        ctrl : G1_29_ArmController,
        ik   : G1_29_ArmIK,
        poses: List[Pose],
        *,
        segment_time: float = 1.2,
        hz: int = 180,
        max_dq_deg: float = 4.0) -> None:

    dt     = 1.0 / hz
    steps  = max(2, int(segment_time * hz))
    q_prev = ctrl.get_current_dual_arm_q()

    for i, (xyzL, xyzR, rpyL, rpyR) in enumerate(poses, 1):
        L_goal = pin.SE3(rpy_deg_to_quat(*rpyL), xyzL)
        R_goal = pin.SE3(rpy_deg_to_quat(*rpyR), xyzR)

        TL_now, TR_now = ik.get_end_effector_pose("left", q_prev), \
                         ik.get_end_effector_pose("right",q_prev)
        L_start = pin.SE3(TL_now[:3,:3], TL_now[:3,3])
        R_start = pin.SE3(TR_now[:3,:3], TR_now[:3,3])

        qL0, qR0 = pin.Quaternion(L_start.rotation), pin.Quaternion(R_start.rotation)
        qL1, qR1 = pin.Quaternion(L_goal.rotation),  pin.Quaternion(R_goal.rotation)

        for k in range(steps):
            s = 0.5*(1-math.cos(math.pi*k/(steps-1)))         # smooth 0→1
            L_mid = pin.SE3.Identity();  R_mid = pin.SE3.Identity()
            L_mid.translation = (1-s)*L_start.translation + s*L_goal.translation
            R_mid.translation = (1-s)*R_start.translation + s*R_goal.translation
            L_mid.rotation    = pin.Quaternion.slerp(qL0, s, qL1).toRotationMatrix()
            R_mid.rotation    = pin.Quaternion.slerp(qR0, s, qR1).toRotationMatrix()

            q_meas, dq_meas = ctrl.get_current_dual_arm_q(), ctrl.get_current_dual_arm_dq()
            q_cmd, tau_cmd  = ik.solve_ik(L_mid.homogeneous, R_mid.homogeneous,
                                          q_meas, dq_meas)

            # joint-delta safety clip
            d_lim = math.radians(max_dq_deg)
            delta = q_cmd - q_meas
            scale = np.max(np.abs(delta)) / d_lim
            if scale > 1.0:
                q_cmd = q_meas + delta / scale

            ctrl.ctrl_dual_arm(q_cmd, tau_cmd)
            time.sleep(dt)

        q_prev = q_cmd
        print(f"• pose {i}/{len(poses)} reached")


# ─────────────────────────────── saved data ───────────────────────
saved_xyz_rpy : List[Pose] = [
    (np.array([0.10027, 0.11678,-0.11575]),
     np.array([0.42865,-0.12327, 0.26368]),
     (-22.6, 70.8, 12.7),
     (  6.1,  5.7, -1.3)),

    (np.array([0.40942, 0.21374, 0.23983]),
     np.array([0.01933,-0.13567,-0.12780]),
     (-4.9,  0.9,  4.1),
     (-12.1,79.8,-43.1)),

    (np.array([0.05565, 0.14855,-0.12396]),
     np.array([0.02894,-0.55589, 0.27839]),
     (-7.3, 72.8, 24.0),
     (-76.6,15.6,-79.0)),

    (np.array([0.05549, 0.14942,-0.12398]),
     np.array([0.01371,-0.34456, 0.54339]),
     (-6.9, 72.8, 24.4),
     (-51.1,-79.4,-28.5)),

    (np.array([0.05546, 0.14940,-0.12398]),
     np.array([0.25175,-0.33548, 0.25022]),
     (-6.9, 72.8, 24.4),
     (-69.5,  7.8, -4.5)),

    (np.array([0.03213, 0.55653, 0.28059]),
     np.array([-0.01336,-0.13114,-0.12819]),
     (15.6, -5.8, 84.1),
     (-86.4, 80.0,-96.6)),

    (np.array([0.02641, 0.37722, 0.45536]),
     np.array([-0.01600,-0.13108,-0.12810]),
     ( 6.1,-77.2, 71.1),
     (-88.2, 79.9,-98.6)),

    (np.array([0.20748, 0.35163, 0.18886]),
     np.array([-0.01396,-0.13110,-0.12815]),
     (78.2,  4.5,  8.6),
     (-86.3, 80.0,-96.6))
]

# ───────────────────────── main demo ──────────────────────────────
if __name__ == "__main__":
    ik   = G1_29_ArmIK(Unit_Test=True, Visualization=True)
    ctrl = G1_29_ArmController()

    ctrl.ramp_weight_up()
    ctrl.arm_velocity_limit = 25.0
    ctrl.speed_gradual_max(t=2.0)

    play_cartesian_pair(ctrl, ik, saved_xyz_rpy,
                        segment_time=1, hz=120)

    print("Trajectory complete")
    atexit.register(lambda: ctrl.ramp_weight_down(step=0.005, dt=0.02))
