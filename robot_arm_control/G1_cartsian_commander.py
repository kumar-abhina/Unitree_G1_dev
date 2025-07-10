#!/usr/bin/env python3
"""
g1_cartesian_interface.py – Smooth Cartesian control for Unitree G1-29 arms
"""
import math, time, atexit
from typing import Tuple, List

import numpy as np
import pinocchio as pin

from robot_arm_ik import G1_29_ArmIK
from robot_arm import G1_29_ArmController


# ─────────────────────────── helpers ───────────────────────────────
def rpy_deg_to_quat(r_d: float, p_d: float, y_d: float) -> pin.Quaternion:
    r, p, y = map(math.radians, (r_d, p_d, y_d))
    cr, sr = math.cos(r/2), math.sin(r/2)
    cp, sp = math.cos(p/2), math.sin(p/2)
    cy, sy = math.cos(y/2), math.sin(y/2)
    return pin.Quaternion(
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    )


# ─────────────────── Cartesian-space commander ─────────────────────
class CartesianArmInterface:
    def __init__(
        self,
        ik:   G1_29_ArmIK         | None = None,
        ctrl: G1_29_ArmController | None = None,
        default_rpy_deg: Tuple[float, float, float] = (0, 0, 0),
    ):
        self.ik   = ik   or G1_29_ArmIK(Unit_Test=True, Visualization=True)
        self.ctrl = ctrl or G1_29_ArmController()
        self.default_quat = rpy_deg_to_quat(*default_rpy_deg)

        # align initial q_target with measured pose
        q0 = self.ctrl.get_current_dual_arm_q()
        self.ctrl.ctrl_dual_arm(q0, np.zeros_like(q0))

        # fade weight in / out
        self.ctrl.ramp_weight_up(step=0.02, dt=0.02)
        atexit.register(lambda: self.ctrl.ramp_weight_down(step=0.005, dt=0.02))

    # ───────────────────── internal IK + safety clip ───────────────
    def _ik_and_send(self, L_goal: pin.SE3, R_goal: pin.SE3,
                     max_dq_deg: float = 3.0):
        q_prev = self.ctrl.get_current_dual_arm_q()
        dq_prev = self.ctrl.get_current_dual_arm_dq()
        q_cmd, tau_cmd = self.ik.solve_ik(
            L_goal.homogeneous, R_goal.homogeneous, q_prev, dq_prev
        )

        # joint-delta clip
        max_dq = math.radians(max_dq_deg)
        delta  = q_cmd - q_prev
        scale  = np.max(np.abs(delta)) / max_dq
        if scale > 1.0:
            q_cmd = q_prev + delta / scale

        self.ctrl.ctrl_dual_arm(q_cmd, tau_cmd)

    # ───────────────────── public smooth mover ─────────────────────
    def go_to_pose(self,
                   x: float, y: float, z: float,
                   roll: float | None = None,
                   pitch: float | None = None,
                   yaw: float | None = None,
                   *,
                   max_cart_step: float = 0.007,
                   hz: int = 100):
        quat = (self.default_quat if roll is None
                else rpy_deg_to_quat(roll, pitch or 0, yaw or 0))

        L_goal = pin.SE3(quat, np.array([x,  y, z]))
        R_goal = pin.SE3(quat, np.array([x, -y, z]))

        TL, TR = self.current_ee_pose()
        L_curr = pin.SE3(TL[:3,:3], TL[:3,3])
        R_curr = pin.SE3(TR[:3,:3], TR[:3,3])

        dist = np.linalg.norm(L_goal.translation - L_curr.translation)
        N    = max(2, int(math.ceil(dist / max_cart_step)))
        dt   = 1.0 / hz

        qL0, qR0 = pin.Quaternion(L_curr.rotation), pin.Quaternion(R_curr.rotation)
        qL1, qR1 = pin.Quaternion(L_goal.rotation), pin.Quaternion(R_goal.rotation)

        for i in range(N):
            s = 0.5 * (1 - math.cos(math.pi * i / (N-1)))    # 0→1 smooth
            # print(s)
            L = pin.SE3.Identity();  R = pin.SE3.Identity()
            L.translation = (1-s)*L_curr.translation + s*L_goal.translation
            R.translation = (1-s)*R_curr.translation + s*R_goal.translation
            L.rotation = pin.Quaternion.slerp(qL0, s, qL1).toRotationMatrix()
            R.rotation = pin.Quaternion.slerp(qR0, s, qR1).toRotationMatrix()

            self._ik_and_send(L, R)
            time.sleep(dt)

    # ───────────────────────────────────────────────────────────── send joint angles
    def send_joint_angles(
        self,
        left_q:  list | tuple | np.ndarray,
        right_q: list | tuple | np.ndarray,
        left_tau:  list | tuple | np.ndarray | None = None,
        right_tau: list | tuple | np.ndarray | None = None,
    ) -> None:
        """
        Push **raw joint targets** to both arms.

        Parameters
        ----------
        left_q , right_q   : 7-element angle lists (rad)
        left_tau, right_tau (optional) : 7-element feed-forward torque
                                         lists.  Omit / None → zeros.
        """
        # --- validate ---------------------------------------------------
        for tag, v in (("left_q", left_q), ("right_q", right_q)):
            if len(v) != 7:
                raise ValueError(f"{tag} must have 7 elements")

        if left_tau  is None: left_tau  = np.zeros(7)
        if right_tau is None: right_tau = np.zeros(7)
        if len(left_tau) != 7 or len(right_tau) != 7:
            raise ValueError("tau vectors must be length-7")

        # --- concatenate and send --------------------------------------
        q   = np.hstack([left_q,  right_q ]).astype(float)
        tau = np.hstack([left_tau, right_tau]).astype(float)

        self.ctrl.ctrl_dual_arm(q, tau)


        # ───────────────────────────────────────────────────────────────
    #  Joint-space trajectory  (multiple poses)
    # ───────────────────────────────────────────────────────────────
    def play_joint_trajectory(
        self,
        poses: List[Tuple[  # each pose = (left_q , right_q)
            List[float] | np.ndarray,
            List[float] | np.ndarray
        ]],
        *,
        segment_time: float = 1.0,      # seconds per pose-to-pose segment
        hz: int = 150,                  # packet rate
        max_dq_deg: float = 3.0         # clip per packet (°)
    ) -> None:
        """
        Stream a list of joint-angle poses smoothly.

        Parameters
        ----------
        poses         : list of (left_q, right_q)  – each 7-element
        segment_time  : time allocated for each *between-pose* segment
        hz            : packets per second sent to controller
        max_dq_deg    : per-packet joint-delta safety clip
        """
        if not poses:
            return

        dt   = 1.0 / hz
        steps = max(2, int(segment_time * hz))

        # make sure all vectors are np.float64
        poses_f = [
            (np.asarray(L, dtype=float), np.asarray(R, dtype=float))
            for (L, R) in poses
        ]

        # start from the *current* measured pose (avoids a jerk)
        qL_prev, qR_prev = np.split(self.ctrl.get_current_dual_arm_q(), 2)

        for qL_next, qR_next in poses_f:

            # cosine-blend between q_prev → q_next
            for i in range(steps):
                s = 0.5 * (1 - math.cos(math.pi * i / (steps - 1)))  # 0→1
                qL = (1 - s) * qL_prev + s * qL_next
                qR = (1 - s) * qR_prev + s * qR_next

                # send with existing safety clip
                self.send_joint_angles(qL, qR)
                time.sleep(dt)

            qL_prev, qR_prev = qL_next, qR_next

    # ────────────────────────────────────────────────────────────────
    #  Cartesian move of ONE arm  (left or right)
    # ────────────────────────────────────────────────────────────────
    def go_to_pose_single(
        self,
        hand: str,                      # "left"  or  "right"
        x: float, y: float, z: float,
        roll: float | None = None,      #  RPY in DEGREES (optional)
        pitch: float | None = None,
        yaw: float | None = None,
        *,
        max_cart_step: float = 0.005,   # same parameters as dual-arm version
        hz: int = 120,
    ) -> None:
        """
        Move *one* wrist in a straight Cartesian line while
        holding the other arm frozen at its current pose.

        The “frozen” arm’s Cartesian pose is sampled the moment
        you call the function and kept constant.
        """
        other = "right" if hand.lower() == "left" else "left"
        quat  = (self.default_quat if roll is None
                 else rpy_deg_to_quat(roll, pitch or 0, yaw or 0))

        # ----- build start / goal SE3 for the *moving* wrist ----------
        goal = pin.SE3(quat, np.array([+x, y, z]) if hand == "left"
                                             else np.array([+x, -y, z]))

        # current Cartesian poses of **both** wrists
        TL_cur, TR_cur = self.current_ee_pose()
        start = pin.SE3(TL_cur[:3,:3], TL_cur[:3,3]) if hand == "left" \
                else pin.SE3(TR_cur[:3,:3], TR_cur[:3,3])
        frozen = TR_cur if hand == "left" else TL_cur   # 4×4 np array

        # ---- adaptive step count -------------------------------------
        dist = np.linalg.norm(goal.translation - start.translation)
        N    = max(2, int(math.ceil(dist / max_cart_step)))
        dt   = 1.0 / hz

        q0  = pin.Quaternion(start.rotation)
        q1  = pin.Quaternion(goal.rotation)

        for i in range(N):
            s = 0.5 * (1 - math.cos(math.pi * i / (N-1)))   # smooth 0→1
            mid = pin.SE3.Identity()
            mid.translation = (1-s)*start.translation + s*goal.translation
            mid.rotation    = pin.Quaternion.slerp(q0, s, q1).toRotationMatrix()

            # ----- build SE3 pair in L,R order for IK -----------------
            if hand == "left":
                L_target = mid
                R_target = pin.SE3(frozen[:3,:3], frozen[:3,3])
            else:
                L_target = pin.SE3(frozen[:3,:3], frozen[:3,3])
                R_target = mid

            # solve IK for **both** arms (other one stays where it is)
            q_meas, dq_meas = self.ctrl.get_current_dual_arm_q(), self.ctrl.get_current_dual_arm_dq()
            q_cmd, tau_cmd  = self.ik.solve_ik(
                                  L_target.homogeneous,
                                  R_target.homogeneous,
                                  q_meas, dq_meas)
            self.ctrl.ctrl_dual_arm(q_cmd, tau_cmd)
            time.sleep(dt)
    
    # ────────────────────────────────────────────────────────────────
    #  Move *relative* to the current wrist frame
    # ────────────────────────────────────────────────────────────────
        # ────────────────────────────────────────────────────────────────
    #  Move the chosen wrist by a LOCAL offset (expressed in wrist frame)
    # ────────────────────────────────────────────────────────────────
    def nudge_wrist(
        self,
        hand: str,                        # "left" | "right"
        dx: float = 0, dy: float = 0, dz: float = 0,           # metres
        droll: float = 0, dpitch: float = 0, dyaw: float = 0,  # DEG
        *,
        max_cart_step: float = 0.005,
        hz: int = 120,
    ) -> None:
        """
        Incrementally move the wrist by (dx,dy,dz, dRPY) **given in the
        wrist’s own coordinate frame** – i.e. “forward” is +X of the current
        tool frame, “up” is its +Z, etc.

        Offsets are blended into a short straight-line segment using the
        existing `go_to_pose_single()` helper, so the opposite arm stays
        frozen automatically.
        """
        # 1) current Cartesian pose of both wrists (4×4 numpy)
        T_L, T_R = self.current_ee_pose()
        T_now_np = T_L if hand.lower() == "left" else T_R
        T_other  = T_R if hand.lower() == "left" else T_L

        # 2) build incremental transform in *local* frame
        dR  = rpy_deg_to_quat(droll, dpitch, dyaw).toRotationMatrix()
        dT  = pin.SE3(dR, np.array([dx, dy, dz]))

        # 3) goal pose in world frame  (T_goal = T_now · dT)
        T_now  = pin.SE3(T_now_np[:3, :3], T_now_np[:3, 3])
        T_goal = T_now * dT

        # 4) extract translation & RPY (deg) for convenience
        x_w, y_w, z_w = T_goal.translation
        r_d, p_d, y_d = matrix_to_rpy(T_goal.homogeneous)

        # 5) call the existing *single-arm* move; adjust Y
        if hand.lower() == "right":
            # go_to_pose_single inverts the Y argument for the right arm,
            # so we pass −y_w to end up at +y_w in world coordinates.
            y_arg = -y_w
        else:
            y_arg = y_w

        self.go_to_pose_single(
            hand   = hand.lower(),
            x      =  float(x_w),
            y      =  float(y_arg),
            z      =  float(z_w),
            roll   =  float(r_d),
            pitch  =  float(p_d),
            yaw    =  float(y_d),
            max_cart_step = max_cart_step,
            hz            = hz,
        )


    # ───────────────────── utilities ───────────────────────────────
    def current_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        q = self.ctrl.get_current_dual_arm_q()
        TL = self.ik.get_end_effector_pose(which="left",  q=q)
        TR = self.ik.get_end_effector_pose(which="right", q=q)
        return TL, TR
    
    def wrists_in_camera(self,
                         cam_frame: str = "d435_link"
                        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        TL_cam, TR_cam : (4×4 numpy)  
            Homogeneous transforms of *left* and *right* wrist
            expressed in the camera coordinate frame.

        Parameters
        ----------
        cam_frame : str
            The name of the camera frame in your URDF (default "camera_link").
        """
        # 1) read current joint angles and keep the arms passive
        q_now = self.ctrl.get_current_dual_arm_q()
        self.ctrl.ctrl_dual_arm(q_now, np.zeros_like(q_now))

        # 2) FK of wrists in world
        TL_w = self.ik.get_end_effector_pose("left",  q_now)
        TR_w = self.ik.get_end_effector_pose("right", q_now)

        # 3) FK of the *camera* itself in world
        model  = self.ik.reduced_robot.model
        data   = pin.Data(model)
        pin.forwardKinematics(model, data, q_now)
        pin.updateFramePlacements(model, data)

        try:
            cam_id = model.getFrameId(cam_frame)
        except KeyError as e:
            raise ValueError(f"Frame “{cam_frame}” not found in model") from e

        T_cam_w = data.oMf[cam_id].homogeneous
        T_cam_N = T_cam_w          # world←camera
        T_w_cam = np.linalg.inv(T_cam_w)                # camera←world

        # 4) transform wrists from world → camera
        TL_cam = T_w_cam @ TL_w
        TR_cam = T_w_cam @ TR_w
        return TL_cam, TR_cam, T_cam_N


def matrix_to_rpy(H: np.ndarray) -> tuple:
    """
    Convert a 4×4 homogeneous transformation matrix or 3×3 rotation matrix
    into roll, pitch, and yaw angles (radians) following the XYZ-fixed convention.

    Parameters
    ----------
    H : np.ndarray
        A 3×3 rotation matrix or a 4×4 homogeneous transform matrix.

    Returns
    -------
    (roll, pitch, yaw) : tuple of floats
        The rotation angles in radians.
    """
    # Determine if H is 4×4 or 3×3, extract rotation part accordingly
    if H.shape == (4, 4):
        R = H[:3, :3]
    elif H.shape == (3, 3):
        R = H
    else:
        raise ValueError("Input must be a 3×3 or 4×4 matrix.")

    # Compute sy = sqrt(R[2,1]² + R[2,2]²)
    sy = np.sqrt(R[2,1]**2 + R[2,2]**2)

    # Roll  = atan2(R[2,1], R[2,2])
    roll  = np.arctan2(R[2,1], R[2,2])
    # Pitch = atan2(-R[2,0], sy)
    pitch = np.arctan2(-R[2,0], sy)
    # Yaw   = atan2(R[1,0], R[0,0])
    yaw   = np.arctan2(R[1,0], R[0,0])
    roll_d = np.degrees(roll)
    pitch_d = np.degrees(pitch)
    yaw_d = np.degrees(yaw)
    # Print the angles in degrees
    return  roll_d, pitch_d, yaw_d



# ─────────────────────────── demo main ─────────────────────────────






def demo_main():
    """
    Run a simple demo of the CartesianArmInterface.
    """
    arm_ik   = G1_29_ArmIK(Unit_Test=True, Visualization=True)
    arm_ctrl = G1_29_ArmController()
    arm_ctrl.ramp_weight_up(step=0.02, dt=0.02)

    cmd  = CartesianArmInterface(arm_ik, arm_ctrl)

    # Move only the RIGHT hand 10 cm forward
    cmd.go_to_pose_single(
        hand = "left",
        x = 0.1, y = 0.20, z = 0.40,
        max_cart_step = 0.004, hz = 100
    )
    input("Press Enter to continue...")

    cmd.go_to_pose_single(
        hand = "right",
        x = 0.063, y = 0.482, z = 0.110,
        max_cart_step = 0.004, hz = 100
    )
    input("Press Enter to continue...")
    cmd.go_to_pose_single(
        hand = "right",
        x = 0.330, y = 0.187, z = 0.227,
        max_cart_step = 0.004, hz = 100
    )
    input("Press Enter to continue...")
    atexit.register(lambda: arm_ctrl.ramp_weight_down(step=0.005, dt=0.02))


if __name__ == "__main__":
    demo_main()
    # Uncomment the line below to run the demo
    # demo_main()

