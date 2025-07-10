"""
demo_g1_dex3_hand.py
====================

Run this on the control PC that has:
  • unitree_sdk2py  (LOCO, hand, and gripper DDS bindings)
  • your Dex3_1_Controller / Gripper_Controller classes on PYTHONPATH
  • a live XR glove / hand-tracking source feeding `left_hand_array`
    and `right_hand_array` (same format you used in the sample app)

What the script does
--------------------
1. Create and init the high-level LOCO client.
2. Stand the G1 up (fsm_id = 200).
3. Launch the Dex3-1 controller in a background *process*.
4. Mirror XR finger poses onto the physical hand at ~100 Hz.
5. Optionally: send very slow forward velocity so the G1 walks
   while you test the hand. Press <Enter> to stop and sit.

Control keys
------------
Just run the script; it waits for you to press 's' to start
streaming XR data and <Enter> to stop.

Author: Abhinav Kumar — April 2025
"""

import time
from multiprocessing import Array, Lock

# ────────────────────────────────────────────────────────────
# Unitree locomotion client (G1 base / arm pose, etc.)
# ────────────────────────────────────────────────────────────
from loco_client import LocoClient        # ← your previous wrapper

# ────────────────────────────────────────────────────────────
# Dex3-1 hand controller (the class you pasted above)
# ────────────────────────────────────────────────────────────
from dex3_controller import Dex3_1_Controller   # adjust path

# ────────────────────────────────────────────────────────────
# 1 – Create LOCO client and bring the robot to a safe stand
# ────────────────────────────────────────────────────────────
print("[LOCO] Connecting …")
loco = LocoClient()
loco.Init()                 # registers all APIs

print("[LOCO] Standing up …")
loco.Start()                # FSM 200 → balanced stand
time.sleep(2.5)             # wait for the motion to finish

# ────────────────────────────────────────────────────────────
# 2 – Prepare shared memory for XR skeleton data
#     Each hand: 25 points × 3 coords = 75 doubles
# ────────────────────────────────────────────────────────────
left_hand_array  = Array('d', 75, lock=True)   # will be filled by XR thread
right_hand_array = Array('d', 75, lock=True)

# Optional debug: fill with zeros so controller waits until data arrives
for i in range(75):
    left_hand_array[i] = 0.0
    right_hand_array[i] = 0.0

# Shared outputs (state + action) if you want live feedback/plots
dual_hand_lock   = Lock()
dual_state_array  = Array('d', 14, lock=False)
dual_action_array = Array('d', 14, lock=False)

# ────────────────────────────────────────────────────────────
# 3 – Start the Dex3-1 process
# ────────────────────────────────────────────────────────────
hand_ctrl = Dex3_1_Controller(
    left_hand_array,
    right_hand_array,
    dual_hand_data_lock = dual_hand_lock,
    dual_hand_state_array = dual_state_array,
    dual_hand_action_array = dual_action_array,
    fps = 100.0,          # control loop frequency
    Unit_Test = False     # ← set True if you’re offline / in sim
)

print("[Dex3-1] Controller running.")

# ────────────────────────────────────────────────────────────
# 4 – Kick off *your* XR capture thread so arrays get updated
#     Below is a stub; replace with your own OpenXR / Leap etc.
# ────────────────────────────────────────────────────────────
def stub_update_xr():
    """
    Dummy loop that wiggles three fingertips in a circle
    so you can test without a glove.  Replace with your own
    real-sensor callback that writes 25×3 floats per hand.
    """
    import math, threading
    def _worker():
        t0 = time.time()
        while True:
            t = time.time() - t0
            # Simple circular motion for thumb/index/middle tips
            for idx, radius in zip([4, 9, 14], [0.04, 0.05, 0.06]):
                angle = 2*math.pi*t*0.3 + idx      # different phase
                x, y, z = radius*math.cos(angle), radius*math.sin(angle), 0.10
                base = idx*3
                left_hand_array[base:base+3]  = [x,  y,  z]
                right_hand_array[base:base+3] = [x, -y,  z]  # mirror
            time.sleep(0.01)   # 100 Hz
    threading.Thread(target=_worker, daemon=True).start()

print("[XR] Waiting for 's' to start streaming hand data …")
if input("Type 's' + Enter → ").strip().lower() == 's':
    stub_update_xr()          # comment out if you’re using real XR

    # ────────────────────────────────────────────────────────
    # Optional: make the robot walk forward VERY slowly
    # ────────────────────────────────────────────────────────
    loco.Move(vx = 0.05, vy = 0.0, vyaw = 0.0, continous_move=True)
    print("[LOCO] Slow forward walk engaged.  Press <Enter> to stop.")

    try:
        input()               # block until user hits Enter
    finally:
        print("[LOCO] Stopping base …")
        loco.StopMove()
        time.sleep(0.5)
        print("[LOCO] Sitting …")
        loco.Sit()
        time.sleep(2.0)

print("Demo finished.  You can Ctrl-C to quit.")
