# atag_pose_service.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
April-Tag pose provider
───────────────────────
Example
-------
from atag_pose_service import AprilTagPoseService, K_604, NO_DIST

svc = AprilTagPoseService(host="192.168.123.164",
                          cam_shape=(480,640,3),
                          K=K_604, dist=NO_DIST,
                          tag_size=0.048)

try:
    while True:
        pose = svc.get_pose(tag_id=None, timeout=0.5)
        print("pose:", pose)     # None → no tag, or the dict below
finally:
    svc.close()                  # ALWAYS call close() once!
"""

# ───────── imports ────────────────────────────────────────────────
import time, math, threading, atexit
from multiprocessing import shared_memory, resource_tracker
import numpy as np, cv2, zmq, pupil_apriltags as apriltag

# ------------ reference intrinsics you can reuse ------------------
K_604   = np.array([[604.12,   0, 327.56],
                    [  0, 604.39, 244.44],
                    [  0,   0,   1     ]], dtype=np.float32)
NO_DIST = np.zeros(5, dtype=np.float32)

# ───────── internal helpers ───────────────────────────────────────
def _make_shm(shape, dtype=np.uint8):
    """Allocate anonymous shared-memory numpy array."""
    shm  = shared_memory.SharedMemory(create=True,
                                      size=int(np.prod(shape))*np.dtype(dtype).itemsize)
    arr  = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return arr, shm           # caller is responsible for close + unlink

class _ThreadSafeBuffer:
    """Wrap a numpy array with a lock for safe writers/readers."""
    def __init__(self, arr):
        self._arr  = arr
        self._lock = threading.Lock()

    def copy_in(self, img):
        with self._lock:
            np.copyto(self._arr, img)

    def copy_out(self):
        with self._lock:
            return self._arr.copy()

# ───────── Image receiver (ZeroMQ → shared buffer) ────────────────
class _RxThread(threading.Thread):
    def __init__(self, host, port, buf, show=False):
        super().__init__(daemon=True)
        self.host, self.port, self.buf = host, port, buf
        self.show    = show
        self.running = True

    def run(self):
        ctx  = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.connect(f"tcp://{self.host}:{self.port}")
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        try:
            while self.running:
                jpg = sock.recv()
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8),
                                   cv2.IMREAD_COLOR)
                if img is None:       # corrupted frame
                    continue
                self.buf.copy_in(img)
                if self.show:
                    cv2.imshow("stream", img)
                    if cv2.waitKey(1) == 27:
                        self.running = False
        finally:
            sock.close();  ctx.term()

# ───────── April-Tag detector utility ─────────────────────────────
class _TagDetector:
    def __init__(self, K, dist, size_m, family="tag36h11"):
        self.K, self.dist, self.size = K, dist, size_m
        self.det   = apriltag.Detector(families=family)
        a = size_m/2
        self.obj   = np.float32([[-a, a,0],[a,a,0],[a,-a,0],[-a,-a,0]])

    def detect_one(self, bgr, want_id=None):
        """Return first tag (or wanted id) → dict{id,T_cam,rpy_deg} | None."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        for d in self.det.detect(gray, estimate_tag_pose=False):
            if want_id is not None and d.tag_id != want_id:
                continue
            ok, rvec, tvec = cv2.solvePnP(self.obj, np.float32(d.corners),
                                          self.K, self.dist,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            R,_ = cv2.Rodrigues(rvec)
            T   = np.eye(4, dtype=np.float32)
            T[:3,:3], T[:3,3] = R, tvec.flatten()
            # roll-pitch-yaw (deg) just in case
            sy  = math.hypot(R[0,0], R[1,0])
            if sy>1e-6:
                roll  = math.atan2( R[2,1], R[2,2])
                pitch = math.atan2(-R[2,0], sy)
                yaw   = math.atan2( R[1,0], R[0,0])
            else:
                roll  = math.atan2(-R[1,2], R[1,1])
                pitch = math.atan2(-R[2,0], sy);  yaw = 0.
            return dict(id=d.tag_id,
                        T_cam=T,
                        rpy_deg=tuple(map(math.degrees,(roll,pitch,yaw))))
        return None

# ───────── PUBLIC CLASS ───────────────────────────────────────────
class ImageReceiver:
    """
    Create once, then call `get_pose()` repeatedly from *any* other script.

    close() **must** be called exactly once when finished (or use `with`).
    """
    def __init__(self, host:str, cam_shape:tuple,
                 K:np.ndarray, dist:np.ndarray,
                 tag_size:float, port:int=5555, show_stream=False):
        self._arr, self._shm   = _make_shm(cam_shape)
        self._buf              = _ThreadSafeBuffer(self._arr)
        self._rx               = _RxThread(host, port, self._buf, show_stream)
        self._det              = _TagDetector(K, dist, tag_size)
        self.K = K
        self.dist = dist
        self._rx.start()
        self._closed = False   # for idempotent close()

        # ensure clean-up even on sys.exit / Ctrl-C
        atexit.register(self.close)

    # -----------------------------------------------------------------
    def get_apriltag_pose(self, tag_id:int|None=None, timeout:float=0.5):
        """
        Try once per call; waits ≤ timeout seconds.
        Returns dict{id,T_cam,rpy_deg}  or  None.
        """
        t0 = time.time()
        while time.time() - t0 < timeout:
            frame = self._buf.copy_out()
            if frame.sum() == 0:         # still empty
                time.sleep(0.01)
                continue
            pose = self._det.detect_one(frame, want_id=tag_id)
            if pose:
                return pose
        return None
    
        # ──────────────────────────────────────────────────────────────────
    # Convenience: block ≤ timeout s until a 4×4 ArUco (DICT_4X4_50)
    # appears in the shared-memory frame buffer, then return its pose.
    # ──────────────────────────────────────────────────────────────────
    def get_aruco_pose(self,
                       marker_id: int | None = None,
                       marker_length_m: float = 0.02,
                       timeout: float = 0.5):
        """
        Parameters
        ----------
        marker_id        : int | None
            • int  → wait specifically for that ID  
            • None → return the *first* marker seen
        marker_length_m  : float
            Physical side-length of the marker (metres) – needed by
            cv2.aruco.estimatePoseSingleMarkers().
        timeout          : float
            Maximum time to wait (seconds).

        Returns
        -------
        dict | None
            { "id", "T_cam", "rpy_deg" }   where
                • T_cam  : 4×4 pose w.r.t. camera frame
                • rpy_deg: (roll,pitch,yaw) degrees
            or *None* if no marker arrived before the timeout.
        """
        half = marker_length_m / 2.0
        aruco_dict  = cv2.aruco.getPredefinedDictionary(
                          cv2.aruco.DICT_4X4_50)
        parameters  = cv2.aruco.DetectorParameters()
        detector    = cv2.aruco.ArucoDetector(aruco_dict, parameters)

        # 3D corner coords in marker frame (TL, TR, BR, BL)
        obj_pts = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0],
        ], dtype=np.float32)

        K, D = self.K, self.dist
        if K is None or D is None:
            raise ValueError("Camera intrinsics not set")

        start = time.time()
        while time.time() - start < timeout:
            frame = self._buf.copy_out()
            if frame is None or frame.sum() == 0:
                time.sleep(0.01)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is None:
                continue

            # choose the first acceptable marker
            for i, mid in enumerate(ids.flatten()):
                img_pts = corners[i].reshape(-1,2).astype(np.float32)
                
                if marker_id is not None and mid != marker_id:
                    continue

                ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, distCoeffs=D)
                if not ok:
                    continue

                # compute centre of marker
                # compute centre of marker
                origin_img, _ = cv2.projectPoints(
                    np.zeros((1,3), dtype=np.float32),
                    rvec, tvec, K, distCoeffs=D
                )
                origin_img = origin_img[0, 0]
                # compute 4×4 pose in camera frame
                # (rotation matrix + translation vector)    
                R, _ = cv2.Rodrigues(rvec)
                T    = np.eye(4, dtype=np.float32)
                T[:3,:3], T[:3,3] = R, tvec.flatten()

                # roll-pitch-yaw (XYZ-fixed) in degrees
                sy = math.hypot(R[0, 0], R[1, 0])
                if sy > 1e-6:
                    roll  = math.atan2(R[2, 1], R[2, 2])
                    pitch = math.atan2(-R[2, 0], sy)
                    yaw   = math.atan2(R[1, 0], R[0, 0])
                else:
                    roll  = math.atan2(-R[1, 2], R[1, 1])
                    pitch = math.atan2(-R[2, 0], sy)
                    yaw   = 0.0

                return {
                    "id":      int(mid),
                    "T_cam":   T,
                    "rpy_deg": tuple(map(math.degrees,
                                         (roll, pitch, yaw))),
                }
        # nothing seen before timeout
        return None

    
    # -----------------------------------------------------------------
    def get_latest_frame(self):
        """Return the latest frame as numpy array, or None if empty."""
        return self._buf.copy_out() if self._buf._arr.sum() > 0 else None

    # -----------------------------------------------------------------
    def close(self):
        """Stop threads + release shared memory (idempotent)."""
        if self._closed:
            return
        self._closed = True
        # stop Rx thread
        self._rx.running = False
        self._rx.join()

        # cleanup SHM
        self._shm.close()
        self._shm.unlink()
        resource_tracker.unregister(self._shm.name, "shared_memory")

    # -----------------------------------------------------------------
    # context-manager sugar
    def __enter__(self):  return self
    def __exit__(self, exc_type, exc, tb):
        self.close()

# ───────── demo when run directly ─────────────────────────────────


# svc = ImageReceiver(host="192.168.123.164",
#                           cam_shape=(480,640,3),
#                           K=K_604, dist=NO_DIST,
#                           tag_size=0.15)

# try:
#     # call as often as you like:
#     while True:
#         frame = svc.get_latest_frame()
#         if frame is not None:
#             cv2.imshow("Latest Frame", frame)
#             if cv2.waitKey(1) == 27:
#                 print("ESC pressed – exiting …")
#                 break
#         pose = svc.get_aruco_pose(marker_id=2,
#                                   marker_length_m=0.02,
#                                   timeout=1.0)
#         if pose:
#             ##print id and pose 
#             print(f"Marker ID: {pose['id']}, Pose: {pose['T_cam']}, RPY: {pose['rpy_deg']}")
#         else:
#             print("Marker not visible right now.")
   
#         time.sleep(0.01)
# finally:
#     svc.close()          # always clean up!