#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G1-29 demo:
  • live colour stream via ZeroMQ  → shared-memory numpy buffer
  • AprilTag pose estimation (pupil_apriltags)
  • Cartesian wrist control that hovers 5 cm above the first tag
  • deterministic clean-up: no leaked shared memory, no DDS weight left set
"""

# ───────── standard lib ────────────────────────────────────────────
import signal, sys, time, threading, math
from contextlib import contextmanager
from multiprocessing import shared_memory, resource_tracker
from pathlib import Path

# ───────── third-party ─────────────────────────────────────────────
import numpy as np
import cv2, zmq, pupil_apriltags as apriltag
import pinocchio as pin                                  # robot maths

# ───────── teleop / Unitree stack ─────────────────────────────────
from image_client import ImageClient                      # provided by you
from G1_cartsian_commander import CartesianArmInterface
from robot_arm_ik        import G1_29_ArmIK
from robot_arm           import G1_29_ArmController

# ───────────────────────── parameters ─────────────────────────────
CAM_RES   = (480, 640, 3)              # H, W, C
TAG_SIZE  = 0.048                      # metres (edge length)
K_MATRIX  = np.array([[604.12,   0, 327.56],
                      [  0, 604.39, 244.44],
                      [  0,   0,   1     ]], dtype=np.float32)
DIST_COEF = np.zeros(5, dtype=np.float32)

Z_HOVER   = +0.05                      # 5 cm above tag

# network
SERVER_IP = "192.168.123.164"
ZMQ_PORT  = 5555

# ─────────────────────── utilities ────────────────────────────────
@contextmanager
def shared_numpy(shape, dtype=np.uint8):
    """Context-manager that yields (ndarray, shm) and guarantees unlink."""
    shm = shared_memory.SharedMemory(create=True,
                                     size=int(np.prod(shape))*np.dtype(dtype).itemsize,
                                     name=None)           # random name
    try:
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        yield arr, shm
    finally:
        # resource-tracker bookkeeping
        resource_tracker.unregister(shm.name, "shared_memory")
        shm.close()
        shm.unlink()

# ─────────────────────── AprilTag helper ──────────────────────────
class AprilTagTracker:
    def __init__(self, K, dist, size_m, family="tag36h11"):
        self.K     = K
        self.dist  = dist
        self.size  = size_m
        self.det   = apriltag.Detector(families=family)

        half = size_m / 2.0
        self.obj_pts = np.array(                       # (4,3)
            [[-half, +half, 0],
             [+half, +half, 0],
             [+half, -half, 0],
             [-half, -half, 0]], dtype=np.float32)

    # -----------------------------------------------------------------
    def detect(self, bgr):
        """Return list of {'id', 'T_cam', 'rpy_deg'} dicts."""
        gray  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dets  = self.det.detect(gray, estimate_tag_pose=False)
        out   = []
        for d in dets:
            img_pts = np.asarray(d.corners, dtype=np.float32)
            ok, rvec, tvec = cv2.solvePnP(self.obj_pts, img_pts,
                                          self.K, self.dist,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue

            R, _ = cv2.Rodrigues(rvec)
            T    = np.eye(4, dtype=np.float32)
            T[:3, :3] = R
            T[:3,  3] = tvec.flatten()

            # rpy for printing
            sy   = math.hypot(R[0,0], R[1,0])
            if sy > 1e-6:
                roll  = math.atan2( R[2,1], R[2,2])
                pitch = math.atan2(-R[2,0], sy)
                yaw   = math.atan2( R[1,0], R[0,0])
            else:
                roll  = math.atan2(-R[1,2], R[1,1])
                pitch = math.atan2(-R[2,0],  sy)
                yaw   = 0.0
            out.append(dict(
                id        = d.tag_id,
                T_cam     = T,                          # 4×4 cam→tag
                rpy_deg   = tuple(map(math.degrees, (roll,pitch,yaw)))
            ))
        return out

# ─────────────────── robust ImageClient subclass ──────────────────
class LockedImageClient(ImageClient):
    """Adds a lock and a *thread-safe* getter around the shared buffer."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._buf_lock = threading.Lock()

    def _write_frame(self, img):
        """Called from receive thread **after** jpeg decode."""
        with self._buf_lock:
            np.copyto(self.tv_img_array, img)

    # monkey-patch the parent-class receive loop
    def receive_process(self):
        ctx, sock = zmq.Context(), None
        try:
            sock = ctx.socket(zmq.SUB)
            sock.connect(f"tcp://{self._server_address}:{self._port}")
            sock.setsockopt_string(zmq.SUBSCRIBE, "")
            while self.running:
                jpg  = sock.recv()
                img  = cv2.imdecode(np.frombuffer(jpg, np.uint8),
                                    cv2.IMREAD_COLOR)
                if img is None:
                    continue
                self._write_frame(img)

                if self._image_show:
                    cv2.imshow("stream", img)
                    if cv2.waitKey(1) == 27:          # ESC
                        self.running = False
        finally:
            if sock is not None:
                sock.close()
            ctx.term()

    # safe grab
    def grab(self):
        with self._buf_lock:
            return self.tv_img_array.copy()

# ──────────────────── clean-up handler ────────────────────────────
def fatal(sig, _frm):
    print("\n[MAIN] Caught signal", sig, "– exiting safely …")
    sys.exit(1)      # triggers atexit handlers

for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGSEGV):
    signal.signal(_s, fatal)

# ────────────────────────── main()  ───────────────────────────────
def main():
    print("[MAIN] boot …")

    with shared_numpy(CAM_RES) as (shm_arr, shm):
        print("[MAIN] shm name:", shm.name)

        # start image thread
        cli  = LockedImageClient(tv_img_shape=CAM_RES,
                                 tv_img_shm_name=shm.name,
                                 server_address=SERVER_IP,
                                 port=ZMQ_PORT,
                                 image_show=False)
        t_rx = threading.Thread(target=cli.receive_process, daemon=True)
        t_rx.start()

        # robot
        ik   = G1_29_ArmIK(Unit_Test=True, Visualization=False)
        ctrl = G1_29_ArmController()
        ctrl.ramp_weight_up(step=0.02, dt=0.02)
        cmd = CartesianArmInterface(ik, ctrl)

        # tracker
        tracker = AprilTagTracker(K_MATRIX, DIST_COEF, TAG_SIZE)

        print("[MAIN] entering loop – Ctrl-C to quit")
        try:
            while True:
                frame = cli.grab()
                if frame.sum() == 0:          # not initialised yet
                    time.sleep(0.01)
                    continue

                dets  = tracker.detect(frame)
                if not dets:
                    print("no tag")
                    time.sleep(0.05)
                    continue

                tag0  = dets[0]
                print("tag", tag0["id"], "rpy", tag0["rpy_deg"])

                # cam→tag (4×4)
                T_tag_c = tag0["T_cam"]
                # fresh FK to get world→cam
                q = ctrl.get_current_dual_arm_q()
                data = pin.Data(ik.reduced_robot.model)
                pin.forwardKinematics(ik.reduced_robot.model, data, q)
                pin.updateFramePlacements(ik.reduced_robot.model, data)
                FID  = ik.reduced_robot.model.getFrameId("d435_link")
                T_c_w = data.oMf[FID].homogeneous
                T_tag_w = T_c_w @ T_tag_c

                T_goal_w        = T_tag_w.copy()
                T_goal_w[2,3]  += Z_HOVER                       # +Z hover
                xyz             = T_goal_w[:3,3]
                yaw_deg         = math.degrees(
                                    math.atan2(T_goal_w[1,0], T_goal_w[0,0]))

                cmd.go_to_pose_single(
                    hand="left",
                    x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]),
                    roll=0., pitch=0., yaw=yaw_deg,
                    max_cart_step=0.005, hz=120)

        finally:
            # graceful shutdown
            print("[MAIN] stopping …")
            cli.stop(); t_rx.join()
            ctrl.ramp_weight_down(step=0.01, dt=0.02)
            cv2.destroyAllWindows()

# ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
