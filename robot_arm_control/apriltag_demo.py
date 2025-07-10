from G1_cartsian_commander import CartesianArmInterface
import time
from Dex3_controller import Dex3Gripper
import numpy as np
import pinocchio as pin
from multiprocessing import shared_memory, resource_tracker
from imgReciever import ImageReceiver
from robot_arm_ik import G1_29_ArmIK
from robot_arm import G1_29_ArmController

# ------------ reference intrinsics you can reuse ------------------
K_604   = np.array([[604.12,   0, 327.56],
                    [  0, 604.39, 244.44],
                    [  0,   0,   1     ]], dtype=np.float32)
NO_DIST = np.zeros(5, dtype=np.float32)
# -------------------------------------------------------------------


# ────────────── robot + gripper set-up ─────────────────────────────
arm_ik = G1_29_ArmIK(Unit_Test=True, Visualization=False)
arm_ctrl = G1_29_ArmController()

robot = CartesianArmInterface(ik=arm_ik, ctrl=arm_ctrl)
gripper = Dex3Gripper()

robot.ctrl.ramp_weight_up()
robot.ctrl.arm_velocity_limit = 20.0
robot.ctrl.speed_gradual_max(t=2.0)
time.sleep(4.0)
gripper.open_hand("left")

# ────────────── image receiver set-up ─────────────────────────────
svc = ImageReceiver(host="192.168.123.164",
                          cam_shape=(480,640,3),
                          K=K_604, dist=NO_DIST,
                          tag_size=0.20)


def main():

    print("starting the robot control demo")    
    TL_cam, TR_cam = robot.wrists_in_camera()
    print("Left wrist in camera frame:", TL_cam)
    print("Right wrist in camera frame:", TR_cam)

    ## get auroco pose
    pose = svc.get_aruco_pose(marker_id=2,
                              marker_length_m=0.02,
                              timeout=1.0)
    if pose:
        print(f"Marker ID: {pose['id']}, Pose: {pose['T_cam']}, RPY: {pose['rpy_deg']}")
    else:
        print("Marker not visible right now.")
    # ────────────── move the robot to the tag position ─────────────
    if pose:
        T_cam = pose["T_cam"]
        rpy_deg = pose["rpy_deg"]
        xyz = T_cam[:3, 3] + np.array([0, 0, 0.05])  # hover 5 cm above tag
        robot.go_to_pose_single(
            xyz=xyz, rpy_deg=rpy_deg, wrist="left", segment_time=1.0,
            max_dq_deg=4.0, hz=180)
    else:
        print("No pose available, cannot move robot.")

    


def main_2():
    print("starting the robot control demo")
    TL_cam, TR_cam = robot.wrists_in_camera()
    print("Left wrist in camera frame:", TL_cam)
    print("Right wrist in camera frame:", TR_cam)




if __name__ == "__main__":
    try:
        while True:
            print("starting the robot control demo")    
            TL_cam, TR_cam, T_cam_w = robot.wrists_in_camera()
            print("Left wrist in camera frame:", TL_cam)
            print("Right wrist in camera frame:", TR_cam)
            print("              ")
            print("              ")

            ## get auroco pose
            pose = svc.get_aruco_pose(marker_id=2,
                                    marker_length_m=0.02,
                                    timeout=1.0)
            if pose:
                print(f"Marker ID: {pose['id']}, Pose: {pose['T_cam']}, RPY: {pose['rpy_deg']}")
            else:
                print("Marker not visible right now.")
            # ────────────── move the robot to the tag position ─────────────
            if pose:
                T_cam = pose["T_cam"]
                rpy_deg = pose["rpy_deg"]
                xyz = T_cam[:3, 3] + np.array([0, 0, 0.05])  # hover 5 cm above tag

            
                # robot.go_to_pose_single(
                #     xyz=xyz, rpy_deg=rpy_deg, wrist="left", segment_time=1.0,
                #     max_dq_deg=4.0, hz=180)
            else:
                print("No pose available, cannot move robot.")

            time.sleep(0.1)
    finally:
        svc.close()          # always clean up!

