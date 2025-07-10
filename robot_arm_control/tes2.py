from G1_cartsian_commander import CartesianArmInterface
import time, atexit
from Dex3_controller import Dex3Gripper

def main_1():
    cmd  = CartesianArmInterface()

    cmd.ctrl.ramp_weight_up()
    cmd.ctrl.arm_velocity_limit = 20.0
    cmd.ctrl.speed_gradual_max(t=2.0)

    time.sleep(4.0)
    print("does it work?")

    grip = Dex3Gripper()
    # Move only the RIGHT hand 10 cm forward

    print("Moving right hand to x=0.35, y=0.20, z=0.18")
    print("the roll is 0, pitch is 0, yaw is 90")
    print("pitch is 45")
    input("Press Enter to continue...")
    cmd.go_to_pose_single(
        hand = "right",
        x = 0.35, y = 0.20, z = 0.18, 
        roll= 0, pitch = 0, yaw = 0
    )
    

    input("Press Enter to continue...")
    cmd.go_to_pose_single(
        hand = "right",
        x = 0.35, y = 0.20, z = 0.18, 
        roll= 90, pitch = 0, yaw = 0
    )
  


    ##########################################
    input("Press Enter to continue...")
    # Now move the LEFT hand to the same position
    print("Moving left hand to x=0.35, y=0.20, z=0.18")
    print("the roll is 0, pitch is 0, yaw is 90")
    cmd.go_to_pose_single(
        hand = "left",
        x = 0.35, y = 0.20, z = 0.18,
        roll= 0, pitch = 0, yaw = 90
    )


    T_L, T_R = cmd.current_ee_pose()
    print("Left  xyz:", T_L[:3,3])
    # Now lift the LEFT hand straight up

    input("Press Enter to continue...")
    print("Moving left hand up to x=0.25, y=0.20, z=0.18")
    print("the roll is 0, pitch is 0, yaw is 90")
    cmd.go_to_pose_single(
        hand = "left",
        x = 0.25, y = 0.20, z = 0.18,
        # x = 0.35, y = 0.20, z = 0.18,
        roll = 0, pitch = 0, yaw = 90,
    )

    T_L, T_R = cmd.current_ee_pose()
    # print(T_L.type(), T_R.shape)
    print("Left  xyz:", T_L[:3,3], "\nRight xyz:", T_R[:3,3])
    input("Press Enter to continue...")


    time.sleep(2.0)
    # Now move both hands to the same position
    cmd.go_to_pose(
        x = 0.30, y = 0.25, z = 0.35,
        roll = 0, pitch = 0, yaw = 90,
        max_cart_step = 0.005, hz = 150
    )
    T_L, T_R = cmd.current_ee_pose()
    print("Left  xyz:", T_L[:3,3], "\nRight xyz:", T_R[:3,3])

    time.sleep(1.0)
    # Now move both hands to the same position
    cmd.go_to_pose(
        x = 0.30, y = 0.25, z = 0.35,
        roll = 0, pitch = 0, yaw = 90,
        max_cart_step = 0.005, hz = 150
    )

def demo_2():
    cmd  = CartesianArmInterface()

    cmd.ctrl.ramp_weight_up()
    cmd.ctrl.arm_velocity_limit = 20.0
    cmd.ctrl.speed_gradual_max(t=2.0)

    time.sleep(4.0)
    print("does it work?")

    grip = Dex3Gripper()
    # Move only the RIGHT hand 10 cm forward

    print("Moving right hand to x=0.35, y=0.20, z=0.18")
    print("the roll is 0, pitch is 0, yaw is 90")
    input("Press Enter to continue...")
    cmd.go_to_pose_single(
        hand = "right",
        x = 0.35, y = 0.20, z = 0.18, 
        roll= 0, pitch = 0, yaw = 90
    )
def demo_3():
    cmd_arm  = CartesianArmInterface()

    cmd_arm.ctrl.ramp_weight_up()
    cmd_arm.ctrl.arm_velocity_limit = 20.0
    cmd_arm.ctrl.speed_gradual_max(t=2.0)

    time.sleep(4.0)
    print("does it work?")

    grip = Dex3Gripper()
    # Move only the RIGHT hand 10 cm forward

    print("Moving right hand to x=0.35, y=0.20, z=0.18")
    print("the roll is 0, pitch is 0, yaw is 90")

    input("Press Enter to continue...  P1")
    cmd_arm.go_to_pose_single(
        hand = "right",
        x = 0.22348, y = 0.45899, z = 0.23543, 
        roll= 9.5, pitch = -13.6, yaw = -60.8,
        max_cart_step= 0.005, hz = 100
    )
    grip.open_hand("right", duration=1.0)
    
    
    input("Press Enter to continue...P2")
    cmd_arm.go_to_pose_single(
        hand = "right",
        x = 0.37769, y = 0.18653, z = 0.23096, 
        roll= 6.6, pitch = -9.3, yaw = -2.1,
        max_cart_step= 0.005, hz = 100
    )
    time.sleep(1.0)
    grip.close_hand("right", duration=1.0)


    input("Press Enter to continue...P3")
    cmd_arm.go_to_pose_single(
        hand = "right",
        x = 0.29775, y = 0.23643, z = 0.38464, 
        roll= 15.3, pitch = -58.6, yaw = -24.8,
        max_cart_step= 0.005, hz = 100
    )
    
    
    
    input("Press Enter to continue...P4")
    cmd_arm.go_to_pose_single(
        hand = "right",
        x = 0.13886, y = 0.40971, z = 0.27646, 
        roll= 28.8, pitch = -40.8, yaw = -84.4,
        max_cart_step= 0.005, hz = 100
    )

    grip.open_hand("right", duration=1.0)

    
    atexit.register(lambda: cmd_arm.ctrl.ramp_weight_down(step=0.005, dt=0.02))
    time.sleep(1.0)
if __name__ == "__main__":
    # main_1()
    demo_3()
    print("Done with Cartesian Arm Interface demo.")
    