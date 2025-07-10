#!/usr/bin/env python3
"""
dex3_gripper.py – Unitree Dex-3 hand helper (NO DDS initialisation)

This version assumes ChannelFactoryInitialise(...) has **already** been
called in the current process.  It only sets up publishers / subscribers
and provides:

    • open_hand()
    • grip_hand()
    • close_hand()
    • release_all()

Author : kumar.abhina@northeastern.edu
"""
from __future__ import annotations
import time
from enum import IntEnum
from typing import Dict

import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
from unitree_sdk2py.idl.default             import unitree_hg_msg_dds__HandCmd_

# ─────────────────────────── finger mapping ────────────────────────
class Finger(IntEnum):
    thumb_0  = 0
    thumb_1  = 1
    thumb_2  = 2
    middle_0 = 3
    middle_1 = 4
    index_0  = 5
    index_1  = 6

INDEX_GAIN = 1.15          # 15 % extra range for index finger

# ─────────────────────────── gripper class ─────────────────────────
class Dex3Gripper:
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
    def __init__(self) -> None:
        """Assumes DDS ChannelFactory is already initialised."""
        self._pub: Dict[str, ChannelPublisher] = {
            "left":  ChannelPublisher("rt/dex3/left/cmd",  HandCmd_),
            "right": ChannelPublisher("rt/dex3/right/cmd", HandCmd_)
        }
        self._sub: Dict[str, ChannelSubscriber] = {
            "left":  ChannelSubscriber("rt/dex3/left/state",  HandState_),
            "right": ChannelSubscriber("rt/dex3/right/state", HandState_)
        }
        for side in ("left", "right"):
            self._pub[side].Init()
            self._sub[side].Init()

        # reusable command messages
        self._cmd: Dict[str, HandCmd_] = {}
        for side in ("left", "right"):
            m = unitree_hg_msg_dds__HandCmd_()
            for idx in Finger:
                mc      = m.motor_cmd[idx]
                mc.mode = 0x01         # RIS position
                mc.kp   = 1.5
                mc.kd   = 0.2
                mc.tau  = 0.0
            self._cmd[side] = m

    # ------------- helpers -----------------------------------------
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
            a = k / steps
            self._publish(hand, start + a * (target - start))
            time.sleep(self.DT)

    # ------------- public API --------------------------------------
    def open_hand(self, hand: str, duration: float = 2.0):
        self._linear_move(hand, self._OPEN_L if hand == "left" else self._OPEN_R, duration)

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

    # ------------- zero-torque helpers -----------------------------
    def release_hand(self, hand: str):
        msg = self._cmd[hand]
        for idx in Finger:
            m = msg.motor_cmd[idx]
            m.mode = 0
            m.kp = m.kd = m.tau = 0.0
        self._pub[hand].Write(msg)

    def release_all(self, repeats: int = 10):
        for hand in ("left", "right"):
            msg = self._cmd[hand]
            for idx in Finger:
                m = msg.motor_cmd[idx]
                m.mode = 0
                m.kp = m.kd = m.tau = 0.0
            for _ in range(repeats):
                self._pub[hand].Write(msg)
                time.sleep(self.DT)

# ───────────────────────── demo (requires DDS ready) ───────────────
if __name__ == "__main__":
    grip = Dex3Gripper()     # DDS *must* be initialised already!
    print("Opening both hands …")
    grip.open_hand("left");  grip.open_hand("right")
    time.sleep(1)
    grip.close_hand("left"); grip.close_hand("right")
    grip.release_all()
