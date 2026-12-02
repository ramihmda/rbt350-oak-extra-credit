"""RBT350 extra credit: live robot pose + configurable Cartesian motion.

READ-ONLY connection to the physical Dynamixel motors. A new pose is sampled
on EVERY startup. The robot moves in PyBullet only; physical motor goals are
NEVER written by this script. Keep your working camera files unchanged.

Run from the project root:
    python -m extra_credit.oak_live_axis_preview
    python -m extra_credit.oak_live_axis_preview --no-camera

Edit MOVE_AXIS / MOVE_SIGN / MOVE_DISTANCE_M below for the desired movement.
All positions are in the HO3 ROBOT BASE frame (not the camera frame).
"""

import math
import time

import numpy as np
import pybullet as p

from reacher.dynamixel_interface import Reacher
from reacher import forward_kinematics as fk
from reacher import inverse_kinematics as ik
from reacher import reacher_sim_utils as sim_utils

# ===================== CHANGE THESE SETTINGS ============================
MOVE_AXIS = "y"           # "x", "y", or "z" (robot base frame)
MOVE_SIGN = +1             # +1 = positive axis, -1 = negative axis
MOVE_DISTANCE_M = 0.05    # 0.10 m = 10 cm. Reduce if path fails validation.

N_WAYPOINTS = 81           # Intermediate Cartesian targets
IK_ERROR_LIMIT_M = 0.002 # Maximum error at each target: 2 mm
MAX_JOINT_JUMP_RAD = 0.12 # Reject IK discontinuities between waypoints
ANGLE_MARGIN_DEG = 5.0   # Use reported motor limits minus 5 deg
FRAMES_PER_WAYPOINT = 1   # Higher = slower on-screen movement
TOLERANCE_M = 0.15        # Existing hand-to-robot depth tolerance: 15 cm
# ========================================================================

MOTOR_IDS = [1, 2, 3]


def to_sim(q_real):
    """Physical-to-HO3 convention: shoulder direction is reversed."""
    q = np.asarray(q_real, dtype=float).copy()
    q[1] *= -1.0
    return q


def to_real(q_sim):
    """Inverse of to_sim (same shoulder sign reversal)."""
    return to_sim(q_sim)


def foot_xyz(q_sim):
    return np.asarray(fk.fk_foot(q_sim)[:3, 3], dtype=float)


def read_start_pose():
    """Read a stable physical pose and configured servo limits; send NO commands."""
    print("Reading current physical robot pose (read-only)...", flush=True)
    robot = Reacher()
    try:
        if list(robot.motor_IDs) != MOTOR_IDS:
            raise RuntimeError(f"Expected Dynamixel IDs {MOTOR_IDS}; found {robot.motor_IDs}")
        samples = []
        for _ in range(8):
            values = np.asarray(robot.get_joint_positions(), dtype=float)
            if values.shape != (3,) or not np.all(np.isfinite(values)):
                raise RuntimeError(f"Invalid motor feedback: {values}")
            samples.append(values)
            time.sleep(0.1)
        samples = np.array(samples)
        if np.any(np.ptp(samples, axis=0) > np.deg2rad(3.0)):
            raise RuntimeError("Motor position changed by over 3 degrees while sampling. "
                               "Hold robot still, verify feedback, and restart.")
        q_real = np.median(samples, axis=0)

        # Read the actual motor controller's configured joint-mode limits.
        io = robot.dxl_io
        modes = list(io.get_control_mode(MOTOR_IDS))
        if any(mode != "joint" for mode in modes):
            raise RuntimeError(f"Motors must be in joint mode; got {modes}")
        limits_deg = np.asarray(io.get_angle_limit(MOTOR_IDS), dtype=float)
        if limits_deg.shape != (3, 2) or not np.all(np.isfinite(limits_deg)):
            raise RuntimeError(f"Invalid motor angle limits: {limits_deg}")
        low = np.deg2rad(np.maximum(limits_deg[:, 0], -150.0) + ANGLE_MARGIN_DEG)
        high = np.deg2rad(np.minimum(limits_deg[:, 1], 150.0) - ANGLE_MARGIN_DEG)
        if np.any(low >= high):
            raise RuntimeError(f"Invalid motor limits after safety margin: {limits_deg}")
        if np.any(q_real < low) or np.any(q_real > high):
            raise RuntimeError("Starting pose is outside configured conservative servo limits. "
                               "Choose a different physical starting pose.")
    finally:
        robot.dxl_io.close()

    q_sim = to_sim(q_real)
    print("Current PHYSICAL angles (deg):", np.round(np.rad2deg(q_real), 2))
    print("Current HO3 / PyBullet angles (deg):", np.round(np.rad2deg(q_sim), 2))
    print("Conservative servo limits (deg):\n",
          np.round(np.column_stack((np.rad2deg(low), np.rad2deg(high))), 1))
    return q_sim, low, high


def plan_path(q_start, low_real, high_real):
    """Use existing HO3 FK and IK to solve a straight axis-aligned trajectory."""
    axis = MOVE_AXIS.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("MOVE_AXIS must be x, y, or z")
    if MOVE_SIGN not in (-1, 1):
        raise ValueError("MOVE_SIGN must be +1 or -1")
    if not math.isfinite(MOVE_DISTANCE_M) or not (0.0 < MOVE_DISTANCE_M <= 0.15):
        raise ValueError("MOVE_DISTANCE_M must be > 0 and <= 0.15 m")
    if N_WAYPOINTS < 2:
        raise ValueError("N_WAYPOINTS must be at least 2")

    start_xyz = foot_xyz(q_start)
    if not np.all(np.isfinite(start_xyz)):
        raise RuntimeError("Forward kinematics returned invalid starting XYZ")
    axis_index = {"x": 0, "y": 1, "z": 2}[axis]
    change = np.zeros(3)
    change[axis_index] = MOVE_SIGN * MOVE_DISTANCE_M
    target_xyz = start_xyz + change

    print("Extended end-effector XYZ (m):", np.round(start_xyz, 5))
    print("Retracted target XYZ (m):", np.round(target_xyz, 5))
    print(f"Commanded displacement: {MOVE_SIGN * MOVE_DISTANCE_M:+.3f} m along {axis.upper()}")
    print("Extended distance from base (m):", round(np.linalg.norm(start_xyz), 4))
    print("Target distance from base (m):", round(np.linalg.norm(target_xyz), 4))
    if np.linalg.norm(target_xyz) > np.linalg.norm(start_xyz):
        print("NOTE: This axis/sign MOVES THE FOOT FARTHER FROM BASE, not closer.")

    old_tol, old_iter = ik.TOLERANCE, ik.MAX_ITERATIONS
    ik.TOLERANCE, ik.MAX_ITERATIONS = 1e-5, 50
    try:
        path = [np.asarray(q_start, dtype=float).copy()]
        previous_q = path[0]
        worst_error = 0.0
        for i, t in enumerate(np.linspace(0, 1, N_WAYPOINTS)[1:], 1):
            waypoint_xyz = start_xyz + t * change
            q = np.asarray(ik.calculate_inverse_kinematics(waypoint_xyz, previous_q.copy()),
                           dtype=float)
            if q.shape != (3,) or not np.all(np.isfinite(q)):
                raise RuntimeError(f"Waypoint {i}: nonfinite or invalid IK result")
            error = float(np.linalg.norm(foot_xyz(q) - waypoint_xyz))
            if error > IK_ERROR_LIMIT_M:
                raise RuntimeError(f"Waypoint {i}: IK error {error * 1000:.2f} mm "
                                   "(target may be unreachable)")
            jump = float(np.max(np.abs(q - previous_q)))
            if jump > MAX_JOINT_JUMP_RAD:
                raise RuntimeError(f"Waypoint {i}: IK jump {np.rad2deg(jump):.1f} degrees")
            physical = to_real(q)
            if np.any(physical < low_real) or np.any(physical > high_real):
                raise RuntimeError(f"Waypoint {i}: calculated angles exceed motor limits: "
                                   f"{np.round(np.rad2deg(physical), 1)} degrees")
            path.append(q)
            previous_q = q
            worst_error = max(worst_error, error)
    finally:
        ik.TOLERANCE, ik.MAX_ITERATIONS = old_tol, old_iter

    print(f"PASS: {len(path)} IK waypoints verified, worst XYZ error "
          f"{worst_error * 1000:.2f} mm")
    print("Final physical target angles (deg):",
          np.round(np.rad2deg(to_real(path[-1])), 2))
    print("This check does NOT verify self-collision, wiring, or torque behavior.")
    return np.asarray(path), start_xyz, target_xyz


def create_preview(path, start_xyz, target_xyz):
    robot_id = sim_utils.load_reacher()
    joint_ids = sim_utils.get_joint_ids(robot_id)
    if len(joint_ids) != 3:
        raise RuntimeError(f"Expected three PyBullet joints, found {joint_ids}")
    p.setGravity(0, 0, 0)
    p.setRealTimeSimulation(0)
    try:
        p.resetDebugVisualizerCamera(
            cameraDistance=0.46, cameraYaw=45, cameraPitch=-28,
            cameraTargetPosition=((start_xyz + target_xyz) / 2).tolist(),
        )
    except Exception:
        pass
    extended_marker = sim_utils.create_debug_sphere([0, 1, 0, 1], radius=0.008)
    retracted_marker = sim_utils.create_debug_sphere([1, 0, 0, 1], radius=0.008)
    p.resetBasePositionAndOrientation(extended_marker, start_xyz.tolist(), [0, 0, 0, 1])
    p.resetBasePositionAndOrientation(retracted_marker, target_xyz.tolist(), [0, 0, 0, 1])

    def display(q):
        for jid, angle in zip(joint_ids, q):
            p.resetJointState(robot_id, jid, float(angle))
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL,
                                    targetPosition=float(angle), force=2.0)
        p.stepSimulation()

    display(path[0])
    print("PyBullet launched at CURRENT physical robot orientation (HO3 model).")
    return display


def run_camera_preview(path, display):
    """Existing two-zone camera detector drives only the simulation path."""
    import cv2
    from extra_credit.oak_depth_test import (RelativeObstacleState,
                                             closest_valid_depth,
                                             make_depth_pipeline)
    from extra_credit.oak_zones import (HAND_BOX, ROBOT_BOX, oriented_depth,
                                        crop_box, draw_boxes)
    from extra_credit.depth_smoothing import TemporalDepthSmoother

    detector = RelativeObstacleState(tolerance_m=TOLERANCE_M, confirm_frames=5)
    hand_filter, robot_filter = TemporalDepthSmoother(), TemporalDepthSmoother()
    pipeline, queue = make_depth_pipeline()
    current_index = 0
    requested_index = 0
    frame_number = 0
    last_state = None
    print("Camera active. HAND and ROBOT regions unchanged; 'q' quits.")
    print("SIMULATION ONLY: camera will NOT command the physical leg.")
    try:
        with pipeline:
            pipeline.start()
            while pipeline.isRunning() and p.isConnected():
                msg = queue.get()
                raw_mm = msg.getFrame()
                if raw_mm is None or raw_mm.ndim != 2:
                    continue
                depth_m = oriented_depth(raw_mm)
                raw_hand = closest_valid_depth(crop_box(depth_m, HAND_BOX))
                raw_robot = closest_valid_depth(crop_box(depth_m, ROBOT_BOX))
                hand = hand_filter.update(raw_hand)
                robot = robot_filter.update(raw_robot)
                state = detector.update(hand, robot)

                if state == "RETRACTED":
                    requested_index = len(path) - 1
                elif state == "EXTENDED":
                    requested_index = 0
                # If missing depth: freeze at current location; no new motion.
                else:
                    requested_index = current_index

                frame_number += 1
                if frame_number % FRAMES_PER_WAYPOINT == 0:
                    if current_index < requested_index:
                        current_index += 1
                    elif current_index > requested_index:
                        current_index -= 1
                display(path[current_index])

                if state != last_state:
                    print(f"Sensor={state} hand={hand:.3f}m robot={robot:.3f}m "
                          f"sim-waypoint={current_index}/{len(path)-1}", flush=True)
                    last_state = state

                valid = np.isfinite(depth_m) & (depth_m >= 0.35) & (depth_m <= 3.0)
                gray = np.zeros_like(depth_m, dtype=np.uint8)
                gray[valid] = (255.0 * (1.0 - np.clip((depth_m[valid] - 0.35)
                                                      / (3.0 - 0.35), 0, 1))).astype(np.uint8)
                disp = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
                disp[~valid] = (0, 0, 0)
                draw_boxes(disp)
                cv2.putText(disp, f"HAND {hand:.2f}m  ROBOT {robot:.2f}m",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2)
                cv2.putText(disp, f"Sensor: {state}  Sim: {current_index}/{len(path)-1}",
                            (12, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2)
                cv2.putText(disp, "PREVIEW ONLY - NO PHYSICAL MOVEMENT",
                            (12, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                            (255, 255, 255), 2)
                cv2.imshow("RBT350 OAK-D W live-axis preview", disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cv2.destroyAllWindows()


def run_without_camera(path, display):
    print("Running two simulation cycles without camera. Ctrl+C stops.")
    for cycle in range(2):
        for label, order in (("RETRACT", range(len(path))),
                             ("EXTEND", range(len(path)-1, -1, -1))):
            print(f"Cycle {cycle + 1}: {label}")
            for i in order:
                if not p.isConnected():
                    return
                display(path[i])
                time.sleep(0.06)
            time.sleep(0.5)
    print("Preview complete. Ctrl+C to exit.")
    while p.isConnected():
        time.sleep(0.15)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-camera", action="store_true",
                        help="preview retract/extend motion without starting OAK-D W")
    args = parser.parse_args()

    q_start, low, high = read_start_pose()
    path, start_xyz, target_xyz = plan_path(q_start, low, high)
    display = create_preview(path, start_xyz, target_xyz)
    try:
        if args.no_camera:
            run_without_camera(path, display)
        else:
            run_camera_preview(path, display)
    except KeyboardInterrupt:
        print("Preview stopped.")
    finally:
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
