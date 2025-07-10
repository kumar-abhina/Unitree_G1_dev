#!/usr/bin/env python3
"""
g1_motion_controller.py

Provides a simple class with methods hig level methods to unitree_g1 robot.
This class wraps the LocoClient to provide high-level motion control methods
such as move_forward, move_backward, rotate_clockwise, and rotate_counterclockwise.

Author - kumar.abhina@northeastern.edu
"""
import time
import numpy as np
import sys
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
import math

class G1Controller:
    """
    Wraps LocoClient to expose intuitive move_* and rotate_* methods.
    """

    def __init__(self):
        self.loco = LocoClient()
        self.audio = AudioClient()
        self.loco.SetTimeout(10.0)
        self.audio.SetTimeout(10.0)     
        self.audio.Init()
        self.loco.Init()

    def _move(self, vx: float, vy: float, distance: float, speed: float):
        duration = distance / speed
        self.loco.SetVelocity(vx, vy, 0.0, duration)
        time.sleep(duration + 0.1)
        self.stop()

    def move_forward(self, distance: float = 1.0, speed: float = 1.0):
        print(f"[MOVE] Forward {distance}m with speed {speed}m/s")
        self._move(vx= speed, vy= 0.0, distance=distance, speed=speed)

    def move_backward(self, distance: float = 1.0, speed: float = 1.0):
        print(f"[MOVE] Backward {distance}m with speed {speed}m/s")
        self._move(vx=-speed, vy= 0.0, distance=distance, speed=speed)

    def move_left(self, distance: float = 1.0, speed: float = 1.0):
        print(f"[MOVE] Left {distance}m with speed {speed}m/s")
        self._move(vx= 0.0, vy= speed, distance=distance, speed=speed)

    def move_right(self, distance: float = 1.0, speed: float = 1.0):
        print(f"[MOVE] Right {distance}m with speed {speed}m/s")
        self._move(vx= 0.0, vy=-speed, distance=distance, speed=speed)

    def _rotate(self, degrees: float, speed_deg: float, clockwise: bool):
        """
        Internal helper: rotate the robot by `degrees` at `speed_deg` deg/s.
        If clockwise=True, omega is negative; else positive.
        """
        # compute duration (s) = degrees / (degrees per second)
        duration = abs(degrees) / abs(speed_deg)
        # convert speed to radians/sec
        omega = math.radians(speed_deg)
        if clockwise:
            omega = -omega
            print(f"[ROTATE] CW {degrees}° with speed {speed_deg}°/s")
        else:
            print(f"[ROTATE] CCW {degrees}° with speed {speed_deg}°/s")
        # send yaw-only velocity
        self.loco.SetVelocity(0.0, 0.0, omega, duration)
        time.sleep(duration + 0.1)
        self.stop()

    def rotate_clockwise(self, degrees: float, speed_deg: float = 30.0):
        """Rotate robot clockwise by `degrees` at `speed_deg`°/s."""
        self._rotate(degrees, speed_deg, clockwise=True)

    def rotate_counterclockwise(self, degrees: float, speed_deg: float = 30.0):
        """Rotate robot counterclockwise by `degrees` at `speed_deg`°/s."""
        self._rotate(degrees, speed_deg, clockwise=False)

    def stop(self):
        """Immediately stop all motion."""
        print("[STOP] Stopping motion")
        self.loco.StopMove()
        time.sleep(0.1)

    def stand_up(self):
        """Bring robot to balanced standing pose."""
        print("[LOCO] Standing up…")
        self.loco.Start()
        time.sleep(2.5)

    def sit_down(self):
        """Command robot to sit."""
        print("[LOCO] Sitting down…")
        self.loco.Sit()
        time.sleep(1.5)

    def simple_wave(self,turn_flag: bool = False):
        """
        Perform a simple wave or Turn and wave.
        """
        print("starting the waving motion")
        self.loco.WaveHand(turn_flag=False)
        time.sleep(4)

    def set_velocity(self, vx: float, vy: float, omega: float):
        """
        Set the robot's velocity.
        
        Args:
            vx: Linear velocity in x direction (m/s)
            vy: Linear velocity in y direction (m/s)
            omega: Angular velocity (rad/s)
        """
        self.loco.SetVelocity(vx, vy, omega)
        time.sleep(0.1)

    def walk_in_circle_and_wave(self, linear_speed=0.4, angular_speed_deg=45, duration=10, wave_hand=True):
        """
        Make G1 walk in a circle while waving one hand.
        
        Args:
            G1_Robot: Instance of G1MotionController
            linear_speed: Forward walking speed (m/s)
            angular_speed_deg: Rotational speed (degrees/s) to curve into a circle
            duration: How long to walk (seconds)
            wave_hand: Wther to wave or not
        """
        print(f"[ACTION] Walking in a circle: vx={linear_speed} m/s, omega={angular_speed_deg} deg/s, duration={duration}s")
        
        # Calculate angular velocity in radians per second
        omega = np.deg2rad(angular_speed_deg)

        # Start walking with linear and angular velocity
        G1_Robot.loco.SetVelocity(vx=linear_speed, vy=0.0, omega=omega, duration=duration)
        time.sleep(duration)  # Wait for the walking to finish

        # Simultaneously wave during the walking
        self.simple_wave(turn_flag=True)
        time.sleep(0.5)  # Wait for the walking to finish

        # After walking + waving, stop
        G1_Robot.stop()
        print("[ACTION] Circle walking + waving complete ✅")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python3 {sys.argv[0]} networkInterface")
        sys.exit(-1)

    print("WARNING: Please ensure there are no obstacles around the robot while running this example.")
    input("Press Enter to continue...")
    G1_Robot = G1Controller()
    # G1_Robot.stand_up()
    # G1_Robot.rotate_counterclockwise(90, speed_deg=30)  # turn left 90° at 45°/s
    # G1_Robot.rotate_clockwise(90, speed_deg=30)        # turn right 180° at 60°/s
    # G1_Robot.sit_down()

    G1_Robot.move_forward(1.0, speed=0.5)
    G1_Robot.walk_in_circle_and_wave(
        linear_speed=0.4,
        angular_speed_deg=20,
        duration=10,
        wave_hand=True
    )
    # G1_Robot.sit_down()  # move forward 1m at 0.5m/s
    # time.sleep(2)  # Pause
    # G1_Robot.stand_up()  # stand up
    # G1_Robot.move_forward(2.    0, speed=0.5)  # move forward 1m at 0.5m/s
    # G1_Robot.move_backward(2.0, speed=0.5)  # move backward 1m at 0.5m/s
    # G1_Robot.move_left(1.0, speed=0.20)  # move left 1m at 0.5m/s
    # G1_Robot.move_right(1.0, speed=0.20)  # move right 1m at 0.5m/s
    # G1_Robot.stop()  # stop all motion