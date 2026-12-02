"""Read-only RBT350 Dynamixel feedback check.

Run from the project root with:
    python -m extra_credit.check_dynamixel_feedback

This script sends no position, torque, or speed commands.
"""
import time
import numpy as np
from reacher.dynamixel_interface import Reacher

SAMPLES = 30
INTERVAL_SECONDS = 0.2
MAX_SUDDEN_CHANGE_DEG = 10.0
CONSERVATIVE_ABS_LIMIT_DEG = 145.0


def main():
    robot = Reacher()
    samples = []
    faults = []
    try:
        print("READ ONLY: hold the leg stationary; no motor commands will be issued.")
        for i in range(SAMPLES):
            angles = np.rad2deg(np.asarray(robot.get_joint_positions(), dtype=float))
            if angles.shape != (3,) or not np.all(np.isfinite(angles)):
                faults.append(f"Sample {i}: invalid angles {angles}")
                print(f"{i:02d}: INVALID {angles}", flush=True)
            else:
                print(f"{i:02d}: hip={angles[0]:8.2f}°, shoulder={angles[1]:8.2f}°, elbow={angles[2]:8.2f}°", flush=True)
                if np.any(np.abs(angles) > CONSERVATIVE_ABS_LIMIT_DEG):
                    faults.append(f"Sample {i}: reported angle outside ±{CONSERVATIVE_ABS_LIMIT_DEG}°")
                if samples and np.max(np.abs(angles - samples[-1])) > MAX_SUDDEN_CHANGE_DEG:
                    faults.append(f"Sample {i}: sudden angle jump > {MAX_SUDDEN_CHANGE_DEG}°")
            samples.append(angles.copy())
            time.sleep(INTERVAL_SECONDS)
    finally:
        robot.dxl_io.close()
    print("\nSUMMARY")
    if faults:
        for fault in faults:
            print("WARNING:", fault)
        print("Unexpected feedback detected. Do not enable physical movement.")
    else:
        arr = np.asarray(samples)
        print("Median angles (degrees):", np.round(np.median(arr, axis=0), 2))
        print("Reading range (degrees):", np.round(np.ptp(arr, axis=0), 2))
        print("No sudden jumps detected. This does NOT prove the motors can move safely.")


if __name__ == "__main__":
    main()
