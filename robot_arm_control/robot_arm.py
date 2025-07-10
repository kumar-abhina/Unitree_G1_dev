import numpy as np
import threading
import time
from enum import IntEnum

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize # dds
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import ( LowCmd_  as hg_LowCmd, LowState_ as hg_LowState) # idl for g1, h1_2
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
from unitree_sdk2py.idl.default             import unitree_hg_msg_dds__HandCmd_

from typing import Optional

from unitree_sdk2py.utils.crc import CRC
from robot_arm_ik import G1_29_ArmIK
import pinocchio as pin 

kTopicLowCommand = "rt/arm_sdk"
kTopicLowState = "rt/lowstate"
G1_29_Num_Motors = 35
# G1_23_Num_Motors = 35


class MotorState:
    def __init__(self):
        self.q = None
        self.dq = None

class G1_29_LowState:
    def __init__(self):
        self.motor_state = [MotorState() for _ in range(G1_29_Num_Motors)]

class DataBuffer:
    def __init__(self):
        self.data = None
        self.lock = threading.Lock()

    def GetData(self):
        with self.lock:
            return self.data

    def SetData(self, data):
        with self.lock:
            self.data = data

class G1_29_ArmController:
    def __init__(self):
        print("Initialize G1_29_ArmController...")
        self.q_target = np.zeros(14)
        self.tauff_target = np.zeros(14)

        self.kp_high = 300.0
        self.kd_high = 3.0
        self.kp_low = 80.0
        self.kd_low = 3.0
        self.kp_wrist = 40.0
        self.kd_wrist = 1.5

        self.all_motor_q = None
        self.arm_velocity_limit = 20.0
        self.control_dt = 1.0 / 250.0
        self.weight = 0.0
        self._speed_gradual_max = False
        self._gradual_start_time = None
        self._gradual_time = None

        # initialize lowcmd publisher and lowstate subscriber
        ChannelFactoryInitialize(0)
        self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()

        # initialize subscribe thread
        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        while not self.lowstate_buffer.GetData():
            time.sleep(0.01)
            print("[G1_29_ArmController] Waiting to subscribe dds...")

        # initialize hg's lowcmd msg
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()

        self.all_motor_q = self.get_current_motor_q()
        print(f"Current all body motor state q:\n{self.all_motor_q} \n")
        print(f"Current two arms motor state q:\n{self.get_current_dual_arm_q()}\n")
        print("Lock all joints except two arms...\n")

        arm_indices = set(member.value for member in G1_29_JointArmIndex)
        for id in G1_29_JointIndex:
            self.msg.motor_cmd[id].mode = 1
            if id.value in arm_indices:
                if self._Is_wrist_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_wrist
                    self.msg.motor_cmd[id].kd = self.kd_wrist
                else:
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
            else:
                if self._Is_weak_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
                else:
                    self.msg.motor_cmd[id].kp = self.kp_high
                    self.msg.motor_cmd[id].kd = self.kd_high
            self.msg.motor_cmd[id].q  = self.all_motor_q[id]
        print("Lock OK!\n")

        # initialize publish thread
        self.publish_thread = threading.Thread(target=self._ctrl_motor_state)
        self.ctrl_lock = threading.Lock()
        self.publish_thread.daemon = True
        self.publish_thread.start()

        print("Initialize G1_29_ArmController OK!\n")

    def _subscribe_motor_state(self):
        while True:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                lowstate = G1_29_LowState()
                for id in range(G1_29_Num_Motors):
                    lowstate.motor_state[id].q  = msg.motor_state[id].q
                    lowstate.motor_state[id].dq = msg.motor_state[id].dq
                self.lowstate_buffer.SetData(lowstate)
            time.sleep(0.002)

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_dual_arm_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        cliped_arm_q_target = current_q + delta / max(motion_scale, 1.0)
        return cliped_arm_q_target

    def _ctrl_motor_state(self):
        while True:
            start_time = time.time()

            with self.ctrl_lock:
                arm_q_target     = self.q_target
                arm_tauff_target = self.tauff_target

            cliped_arm_q_target = self.clip_arm_q_target(arm_q_target, velocity_limit = self.arm_velocity_limit)

            for idx, id in enumerate(G1_29_JointArmIndex):
                self.msg.motor_cmd[id].q = cliped_arm_q_target[idx]
                self.msg.motor_cmd[id].dq = 0
                self.msg.motor_cmd[id].tau = arm_tauff_target[idx] 

            self.msg.motor_cmd[G1_29_JointIndex.kNotUsedJoint0].q = self.weight
            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)
            

            if self._speed_gradual_max is True:
                t_elapsed = start_time - self._gradual_start_time
                self.arm_velocity_limit = 20.0 + (10.0 * min(1.0, t_elapsed / 5.0))

            current_time = time.time()
            all_t_elapsed = current_time - start_time
            sleep_time = max(0, (self.control_dt - all_t_elapsed))
            time.sleep(sleep_time)
            # print(f"arm_velocity_limit:{self.arm_velocity_limit}")
            # print(f"sleep_time:{sleep_time}")

    def ctrl_dual_arm(self, q_target, tauff_target):
        '''Set control target values q & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.tauff_target = tauff_target

    def get_mode_machine(self):
        '''Return current dds mode machine.'''
        return self.lowstate_subscriber.Read().mode_machine
    
    def get_current_motor_q(self):
        '''Return current state q of all body motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_29_JointIndex])
    
    def get_current_dual_arm_q(self):
        '''Return current state q of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_29_JointArmIndex])
    
    def get_current_dual_arm_dq(self):
        '''Return current state dq of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].dq for id in G1_29_JointArmIndex])
    
    def ctrl_dual_arm_go_home(self):
        '''Move both the left and right arms of the robot to their home position by setting the target joint angles (q) and torques (tau) to zero.'''
        print("[G1_29_ArmController] ctrl_dual_arm_go_home start...")
        with self.ctrl_lock:
            self.q_target = np.zeros(14)
            # self.tauff_target = np.zeros(14)
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero", can be adjusted based on your motor's precision requirements
        while True:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q) < tolerance):
                print("[G1_29_ArmController] both arms have reached the home position.")
                break
            time.sleep(0.05)

    def speed_gradual_max(self, t = 5.0):
        '''Parameter t is the total time required for arms velocity to gradually increase to its maximum value, in seconds. The default is 5.0.'''
        self._gradual_start_time = time.time()
        self._gradual_time = t
        self._speed_gradual_max = True

    def speed_instant_max(self):
        '''set arms velocity to the maximum value immediately, instead of gradually increasing.'''
        self.arm_velocity_limit = 30.0

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            G1_29_JointIndex.kLeftAnklePitch.value,
            G1_29_JointIndex.kRightAnklePitch.value,
            # Left arm
            G1_29_JointIndex.kLeftShoulderPitch.value,
            G1_29_JointIndex.kLeftShoulderRoll.value,
            G1_29_JointIndex.kLeftShoulderYaw.value,
            G1_29_JointIndex.kLeftElbow.value,
            # Right arm
            G1_29_JointIndex.kRightShoulderPitch.value,
            G1_29_JointIndex.kRightShoulderRoll.value,
            G1_29_JointIndex.kRightShoulderYaw.value,
            G1_29_JointIndex.kRightElbow.value,
        ]
        return motor_index.value in weak_motors
    
    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            G1_29_JointIndex.kLeftWristRoll.value,
            G1_29_JointIndex.kLeftWristPitch.value,
            G1_29_JointIndex.kLeftWristyaw.value,
            G1_29_JointIndex.kRightWristRoll.value,
            G1_29_JointIndex.kRightWristPitch.value,
            G1_29_JointIndex.kRightWristYaw.value,
        ]
        return motor_index.value in wrist_motors
    
    def ramp_weight_up(self, step=0.05, dt=0.02):
        while self.weight < 1.0:
            self.weight = min(1.0, self.weight + step)
            time.sleep(dt)

    def ramp_weight_down(self, step=0.05, dt=0.02):
        while self.weight > 0.0:
            self.weight = max(0.0, self.weight - step)
            time.sleep(dt)

    # ───────────────────────────────────────────────────────────
    #  Control ONE arm (left or right) – keeps the other frozen
    # ───────────────────────────────────────────────────────────
    def ctrl_single_arm(self,
                        hand: str,
                        q_single: np.ndarray,
                        tau_single: np.ndarray = None):
        """
        Parameters
        ----------
        hand       : 'left' or 'right'
        q_single   : 7-element ndarray of desired joint angles
        tau_single : optional 7-element feed-forward torque
                     (None → zeros)
        """
        if q_single.shape != (7,):
            raise ValueError("q_single must be length-7 ndarray")

        if tau_single is None:
            tau_single = np.zeros(7, dtype=float)
        elif tau_single.shape != (7,):
            raise ValueError("tau_single must be length-7 ndarray")

        # 1) current state (so we leave the other arm untouched)
        full_q   = self.get_current_dual_arm_q().copy()   # shape (14,)
        full_tau = np.zeros_like(full_q)

        if hand.lower() == "left":
            full_q[0:7]  = q_single
            full_tau[0:7] = tau_single
        elif hand.lower() == "right":
            full_q[7:14] = q_single
            full_tau[7:14] = tau_single
        else:
            raise ValueError("hand must be 'left' or 'right'")

        # 2) send through the existing dual-arm routine
        with self.ctrl_lock:
            self.q_target     = full_q
            self.tauff_target = full_tau



class G1_29_JointArmIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28

class G1_29_JointIndex(IntEnum):
    # Left leg
    kLeftHipPitch = 0
    kLeftHipRoll = 1
    kLeftHipYaw = 2
    kLeftKnee = 3
    kLeftAnklePitch = 4
    kLeftAnkleRoll = 5

    # Right leg
    kRightHipPitch = 6
    kRightHipRoll = 7
    kRightHipYaw = 8
    kRightKnee = 9
    kRightAnklePitch = 10
    kRightAnkleRoll = 11

    kWaistYaw = 12
    kWaistRoll = 13
    kWaistPitch = 14

    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28
    
    # not used
    kNotUsedJoint0 = 29
    kNotUsedJoint1 = 30
    kNotUsedJoint2 = 31
    kNotUsedJoint3 = 32
    kNotUsedJoint4 = 33
    kNotUsedJoint5 = 34


# ────────────────────────────────────────────────────────────────────
# finger enumeration
# ────────────────────────────────────────────────────────────────────
class Finger(IntEnum):
    thumb_0  = 0
    thumb_1  = 1
    thumb_2  = 2
    middle_0 = 3
    middle_1 = 4
    index_0  = 5
    index_1  = 6

# extra closing range for index finger (tweak if necessary)
class Finger(IntEnum):
    thumb_0  = 0
    thumb_1  = 1
    thumb_2  = 2
    middle_0 = 3
    middle_1 = 4
    index_0  = 5
    index_1  = 6

INDEX_GAIN = 1.15          # extra range for the index finger

# ────────────────────────────────────────────────────────────────────
# Dex-3 gripper – identical logic, but now safe DDS initialisation
# ────────────────────────────────────────────────────────────────────
class Dex3Gripper:
    """Simple 3-state controller for BOTH Dex-3 hands."""
    RATE_HZ = 50
    DT      = 1.0 / RATE_HZ

    # canonical poses (rad)
    _OPEN_L  = np.array([ 0.023,  0.192,  0.028,  0.094, -0.047,  0.122, -0.047])
    _OPEN_R  = np.array([ 0.063,  0.044, -0.010, -0.091,  0.038, -0.086,  0.042])
    _GRIP_L  = np.array([-0.461,  0.383,  0.908,  0.024, -0.693, -0.721, -1.341])
    _GRIP_R  = np.array([-0.516, -0.357, -0.822,  1.524,  1.787,  0.873,  1.149])
    _CLOSE_L = np.array([ 0.037,  0.897,  1.599, -1.502, -1.833, -1.545, -1.794])
    _CLOSE_R = np.array([ 0.004, -0.934, -1.309,  1.068,  1.786,  1.528,  1.768])

    # ----------------------------------------------------------------
    def __init__(self, *, nic: str | None = None, domain: int = 0) -> None:
        """
        nic   – NIC name for DDS (only needed on the *first* gripper in a
                process; afterwards you can omit it).
        """
        # publishers & subscribers
        self._pub = {
            "left":  ChannelPublisher("rt/dex3/left/cmd",  HandCmd_),
            "right": ChannelPublisher("rt/dex3/right/cmd", HandCmd_)
        }
        self._sub = {
            "left":  ChannelSubscriber("rt/dex3/left/state",  HandState_),
            "right": ChannelSubscriber("rt/dex3/right/state", HandState_)
        }
        for side in ("left", "right"):
            self._pub[side].Init()
            self._sub[side].Init()

        # reusable command messages
        self._cmd = {}
        for side in ("left", "right"):
            msg = unitree_hg_msg_dds__HandCmd_()
            for idx in Finger:
                mc      = msg.motor_cmd[idx]
                mc.mode = 0x01    # RIS position
                mc.kp   = 1.5
                mc.kd   = 0.2
                mc.tau  = 0.0
            self._cmd[side] = msg

    # ------------- internal helpers ---------------------------------
    def _current_q(self, hand: str):
        st = self._sub[hand].Read()
        if not st:
            return None
        return np.array([st.motor_state[i].q for i in Finger])

    def _publish(self, hand: str, q: np.ndarray):
        msg = self._cmd[hand]
        for i, val in enumerate(q):
            msg.motor_cmd[i].q = float(val)
        self._pub[hand].Write(msg)

    def _linear_move(self, hand: str, target: np.ndarray, duration: float):
        start = self._current_q(hand)
        if start is None:
            self._publish(hand, target)
            time.sleep(duration)
            return

        steps = max(1, int(duration * self.RATE_HZ))
        for k in range(1, steps + 1):
            alpha = k / steps
            self._publish(hand, start + alpha * (target - start))
            time.sleep(self.DT)

    # ------------- public API ---------------------------------------
    def open_hand(self, hand: str, duration: float = 2.0):
        self._linear_move(hand, self._OPEN_L if hand == "left" else self._OPEN_R,
                          duration)

    def grip_hand(self, hand: str, duration: float = 2.0):
        tgt = (self._GRIP_L.copy() if hand == "left" else self._GRIP_R.copy())
        tgt[[Finger.index_0, Finger.index_1]] *= INDEX_GAIN
        self._linear_move(hand, tgt, duration)

    def close_hand(self, hand: str, duration: float = 2.0):
        tgt = (self._CLOSE_L.copy() if hand == "left" else self._CLOSE_R.copy())
        tgt[[Finger.index_0, Finger.index_1]] *= INDEX_GAIN
        self._linear_move(hand, tgt, duration)

    def get_state(self, hand: str):
        return self._current_q(hand)

    # ------------- zero-torque helpers ------------------------------
    def release_hand(self, hand: str):
        msg = self._cmd[hand]
        for idx in Finger:
            mc      = msg.motor_cmd[idx]
            mc.mode = 0
            mc.kp = mc.kd = mc.tau = 0.0
        self._pub[hand].Write(msg)

    def release_all(self, repeats: int = 10):
        for hand in ("left", "right"):
            msg = self._cmd[hand]
            for idx in Finger:
                mc      = msg.motor_cmd[idx]
                mc.mode = 0
                mc.kp = mc.kd = mc.tau = 0.0
            for _ in range(repeats):
                self._pub[hand].Write(msg)
                time.sleep(self.DT)

if __name__ == "__main__":
    # ── 1. Initialize the robot arm controller ───────────────────
    arm_ik = G1_29_ArmIK(Unit_Test=True, Visualization=True)
    arm    = G1_29_ArmController()            # weight logic already inside

    # ── 3. Fade weight in so user commands take over ────────────────
    arm.ramp_weight_up(step=0.05, dt=0.02)

    # ── 4.original trajectory loop ───────────────────────────
    L_tf_target = pin.SE3(pin.Quaternion(1,0,0,0), np.array([0.25,  0.25, 0.10]))
    R_tf_target = pin.SE3(pin.Quaternion(1,0,0,0), np.array([0.25, -0.25, 0.10]))
    rotation_speed = 0.01
    step = 0

    try:
        while True:
            if step <= 120:
                angle = rotation_speed * step
                L_quat = pin.Quaternion(np.cos(angle/2), 0, np.sin(angle/2), 0)  # y-axis
                R_quat = pin.Quaternion(np.cos(angle/2), 0, 0, np.sin(angle/2))  # z-axis
                L_tf_target.translation += np.array([0.001,  0.001, 0.001])
                R_tf_target.translation += np.array([0.001, -0.001, 0.001])
            else:
                angle = rotation_speed * (240 - step)
                L_quat = pin.Quaternion(np.cos(angle/2), 0, np.sin(angle/2), 0)
                R_quat = pin.Quaternion(np.cos(angle/2), 0, 0, np.sin(angle/2))
                L_tf_target.translation -= np.array([0.001,  0.001, 0.001])
                R_tf_target.translation -= np.array([0.001, -0.001, 0.001])

            L_tf_target.rotation = L_quat.toRotationMatrix()
            R_tf_target.rotation = R_quat.toRotationMatrix()

            q0, dq0 = arm.get_current_dual_arm_q(), arm.get_current_dual_arm_dq()
            sol_q, sol_tau = arm_ik.solve_ik(L_tf_target.homogeneous,
                                            R_tf_target.homogeneous,
                                            q0, dq0)

            arm.ctrl_dual_arm(sol_q, sol_tau)

            step = (step + 1) % 241
            time.sleep(0.01)        # 100 Hz

    except KeyboardInterrupt:
        print("\nTele-op interrupted by user.")

    finally:
        # ── 5. Fade weight out so built-in motion resumes ──────────
        arm.ramp_weight_down(step=0.005, dt=0.02)
        print("Weight back to 0 – control returned to robot’s default motion.")
