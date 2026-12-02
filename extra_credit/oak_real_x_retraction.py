"""Guarded physical RBT350 X-axis retraction using the original HO3 FK and IK.

Run from the root of RBT350-Fall25-H03:
  python -m extra_credit.oak_real_x_retraction --retraction-m 0.01
  python -m extra_credit.oak_real_x_retraction --retraction-m 0.01 --execute

Default is READ-ONLY: it reads the motor state and computes the path, but
never moves a motor. --execute requires a second, typed confirmation.

This is a one-cycle motion test, not the camera-controlled demo. Check all
mechanical clearances and keep a powered emergency stop accessible.
"""
import argparse
import time

import numpy as np

from reacher.dynamixel_interface import Reacher
from reacher import forward_kinematics as fk
from reacher import inverse_kinematics as ik

IDS = [1, 2, 3]
N_CARTESIAN_WAYPOINTS = 81
IK_ERROR_LIMIT_M = 0.002
MAX_IK_JUMP_RAD = 0.12
MAX_MOTOR_STEP_RAD = np.deg2rad(0.7)
MAX_TRACKING_ERROR_RAD = np.deg2rad(3.0)
MAX_SETTLE_SECONDS = 2.0
MOTOR_SPEED_DEG_PER_SEC = 8.0
ANGLE_MARGIN_DEG = 5.0


def to_sim(q_real):
    q = np.asarray(q_real, dtype=float).copy()
    q[1] *= -1
    return q


def to_real(q_sim):
    return to_sim(q_sim)   # Same sign change reverses the conversion.


def xyz(q_sim):
    return np.asarray(fk.fk_foot(q_sim)[:3, 3], dtype=float)


def read_angles(robot):
    q = np.asarray(robot.get_joint_positions(), dtype=float)
    if q.shape != (3,) or not np.all(np.isfinite(q)):
        raise RuntimeError(f"Invalid motor feedback: {q}")
    return q


def read_stationary_pose(robot):
    readings = []
    for _ in range(5):
        readings.append(read_angles(robot))
        time.sleep(0.1)
    readings = np.array(readings)
    if np.any(np.ptp(readings, axis=0) > 0.05):
        raise RuntimeError("Robot is moving. Hold the extended pose still and restart.")
    return np.median(readings, axis=0)


def read_limits(robot):
    io = robot.dxl_io
    if list(robot.motor_IDs) != IDS:
        raise RuntimeError(f"Motor IDs must be {IDS}; found {robot.motor_IDs}")
    models = tuple(io.get_model(IDS))
    modes = tuple(io.get_control_mode(IDS))
    if models != ("XL-320",) * 3:
        raise RuntimeError(f"Expected three XL-320 motors, got {models}")
    if any(mode != "joint" for mode in modes):
        raise RuntimeError(f"All motors must be in joint mode; got {modes}")

    # The motor's actual configured limits, in pypot's centered degrees.
    raw_limits = np.asarray(io.get_angle_limit(IDS), dtype=float)
    if raw_limits.shape != (3, 2) or not np.all(np.isfinite(raw_limits)):
        raise RuntimeError(f"Could not read valid hardware angle limits: {raw_limits}")

    # XL-320 is nominally +/-150 deg; add margin for mechanical clearance.
    low_deg = np.maximum(raw_limits[:, 0], -150.0) + ANGLE_MARGIN_DEG
    high_deg = np.minimum(raw_limits[:, 1], 150.0) - ANGLE_MARGIN_DEG
    if np.any(low_deg >= high_deg):
        raise RuntimeError(f"Invalid or too-narrow joint limits: {raw_limits}")
    print("Motor hardware limits (deg):", np.round(raw_limits, 1))
    print("Conservative allowed limits (deg):", np.round(np.c_[low_deg, high_deg], 1))
    return np.deg2rad(low_deg), np.deg2rad(high_deg)


def check_all_limits(q_real_points, low, high):
    qs = np.asarray(q_real_points)
    if qs.ndim != 2 or qs.shape[1] != 3 or not np.all(np.isfinite(qs)):
        raise RuntimeError("Invalid joint trajectory")
    if np.any(qs < low) or np.any(qs > high):
        bad = np.argwhere((qs < low) | (qs > high))[0]
        index, joint = int(bad[0]), int(bad[1])
        raise RuntimeError(
            f"Waypoint {index} motor {joint+1} would be "
            f"{np.rad2deg(qs[index, joint]):.1f} deg, outside allowed "
            f"[{np.rad2deg(low[joint]):.1f}, {np.rad2deg(high[joint]):.1f}] deg. "
            "Do not move. Change the starting pose or distance."
        )


def build_trajectory(start_real, distance):
    q0_sim = to_sim(start_real)
    p0 = xyz(q0_sim)
    if not np.all(np.isfinite(p0)):
        raise RuntimeError("Forward kinematics failed")
    if abs(p0[0]) <= distance + 0.005:
        raise RuntimeError("Not enough X distance to retract toward X=0")
    p1 = p0 + np.array([-np.sign(p0[0]) * distance, 0.0, 0.0])

    # Reuse the student's existing HO3 solver; request tighter convergence.
    saved_tol, saved_iters = ik.TOLERANCE, ik.MAX_ITERATIONS
    ik.TOLERANCE, ik.MAX_ITERATIONS = 1e-5, 40
    try:
        coarse = [q0_sim.copy()]
        previous = q0_sim.copy()
        for i, t in enumerate(np.linspace(0, 1, N_CARTESIAN_WAYPOINTS)[1:], 1):
            target = p0 + t * (p1 - p0)
            candidate = np.asarray(
                ik.calculate_inverse_kinematics(target, previous.copy()), dtype=float
            )
            if candidate.shape != (3,) or not np.all(np.isfinite(candidate)):
                raise RuntimeError(f"Invalid IK result at waypoint {i}")
            err = np.linalg.norm(xyz(candidate) - target)
            if err > IK_ERROR_LIMIT_M:
                raise RuntimeError(f"Waypoint {i}: IK error {err*1000:.1f} mm")
            jump = np.max(np.abs(candidate - previous))
            if jump > MAX_IK_JUMP_RAD:
                raise RuntimeError(f"Waypoint {i}: IK angle jump {jump:.3f} rad")
            coarse.append(candidate)
            previous = candidate
    finally:
        ik.TOLERANCE, ik.MAX_ITERATIONS = saved_tol, saved_iters

    # Break down each IK segment so no motor receives a large single command.
    fine = [coarse[0]]
    for qa, qb in zip(coarse[:-1], coarse[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / MAX_MOTOR_STEP_RAD)))
        for j in range(1, count + 1):
            q = qa + (qb - qa) * (j / count)
            fine.append(q)

    # Check the interpolated joint-space points still follow the intended XYZ path.
    for i, q in enumerate(fine):
        position = xyz(q)
        if np.linalg.norm((position - p0)[1:]) > IK_ERROR_LIMIT_M:
            raise RuntimeError(f"Interpolated point {i} deviates from constant Y/Z")
        if not (min(p0[0], p1[0]) - 0.002 <= position[0] <= max(p0[0], p1[0]) + 0.002):
            raise RuntimeError(f"Interpolated point {i} leaves X path")

    real_path = np.array([to_real(q) for q in fine])
    print("Extended XYZ (m):", np.round(p0, 5))
    print("Retracted XYZ (m):", np.round(p1, 5))
    print(f"Planned X retraction: {distance*100:.1f} cm; Y/Z targets unchanged")
    print("Predicted final physical joint angles (deg):", np.round(np.rad2deg(real_path[-1]), 1))
    print("Maximum joint movement (deg):", np.round(np.rad2deg(np.max(np.abs(real_path - real_path[0]), axis=0)), 1))
    print(f"Validated {len(real_path)} small motor steps using HO3 FK and IK")
    return real_path


def wait_until_reached(robot, target, low, high):
    start = time.monotonic()
    while time.monotonic() - start < MAX_SETTLE_SECONDS:
        actual = read_angles(robot)
        check_all_limits(actual[None, :], low, high)
        if np.max(np.abs(actual - target)) <= MAX_MOTOR_STEP_RAD * 1.5:
            return
        if np.max(np.abs(actual - target)) > MAX_TRACKING_ERROR_RAD:
            raise RuntimeError("Motor tracking error exceeded 3 degrees; stopping")
        time.sleep(0.04)
    raise RuntimeError("Motor did not reach a small commanded step; stopping")


def hold_position(robot):
    """Attempt to prevent further movement by holding the last measured pose."""
    try:
        actual = read_angles(robot)
        robot.set_joint_positions(actual)
        print("HOLD: last measured physical joint positions commanded.", flush=True)
    except Exception as err:
        print(f"Unable to issue hold command ({err}). Use hardware power switch if unsafe.", flush=True)


def execute_motion(robot, path, low, high):
    # Verify current pose again: it must still match the measured start pose.
    latest = read_angles(robot)
    if np.max(np.abs(latest - path[0])) > np.deg2rad(2):
        raise RuntimeError("Robot pose changed after planning. Restart to re-calibrate.")

    # Set a low hardware speed and the CURRENT goal before enabling torque.
    robot.dxl_io.set_moving_speed({i: MOTOR_SPEED_DEG_PER_SEC for i in IDS})
    robot.set_joint_positions(latest.copy())
    robot.dxl_io.enable_torque(IDS)
    print("Motor torque enabled; beginning slow retraction.", flush=True)
    try:
        for phase, positions in (("RETRACT", path[1:]), ("EXTEND", path[-2::-1])):
            print(phase, flush=True)
            for index, q in enumerate(positions, 1):
                check_all_limits(q[None, :], low, high)
                robot.set_joint_positions(q)
                wait_until_reached(robot, q, low, high)
            print(phase, "complete. Actual angles (deg):",
                  np.round(np.rad2deg(read_angles(robot)), 1), flush=True)
        print("One retract/extend cycle completed.")
    except BaseException:
        hold_position(robot)
        raise
    # Leave torque enabled to HOLD the position. Disconnecting does not
    # necessarily release torque; do not let the robot fall unexpectedly.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retraction-m", type=float, default=0.01)
    parser.add_argument("--execute", action="store_true",
                        help="Enable real motor movement after typed confirmation")
    args = parser.parse_args()
    if not np.isfinite(args.retraction_m) or not 0 < args.retraction_m <= 0.10:
        parser.error("--retraction-m must be > 0 and <= 0.10 m")
    print("Connecting to robot; no commands until --execute confirmation.")
    robot = Reacher()
    try:
        low, high = read_limits(robot)
        start = read_stationary_pose(robot)
        print("Starting physical joint angles (deg):", np.round(np.rad2deg(start), 1))
        path = build_trajectory(start, args.retraction_m)
        check_all_limits(path, low, high)
        print("PASS: mathematical FK/IK and hardware-angle checks.")
        print("NOT CHECKED: link collisions, wiring clearance, or bracket interference.")
        if not args.execute:
            print("DRY RUN ONLY — no motor goals written. Re-run with --execute to move.")
            return
        print("CHECK: base secured; links and cables clear; someone can cut motor power.")
        answer = input("Type MOVE to retract and then extend the REAL ROBOT once: ").strip()
        if answer != "MOVE":
            print("Cancelled; no motor goals sent.")
            return
        execute_motion(robot, path, low, high)
    except KeyboardInterrupt:
        print("Interrupted. If movement occurred, motor torque may remain on.")
    finally:
        robot.dxl_io.close()


if __name__ == "__main__":
    main()
