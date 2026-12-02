"""OAK-D W obstacle avoidance demo in PyBullet only.

Run from the RBT350 repository root:
    python -m extra_credit.oak_sim_demo

This script never imports the Dynamixel interface or commands physical motors.
"""

import argparse
import math
import time
from datetime import datetime

import cv2
import numpy as np
import pybullet as p

from extra_credit.oak_depth_test import (
    RelativeObstacleState,
    make_depth_pipeline,
    closest_valid_depth,
)
from extra_credit.x_axis_poses import build_x_trajectory
from extra_credit.oak_zones import HAND_BOX, ROBOT_BOX, oriented_depth, crop_box, draw_boxes
from extra_credit.depth_smoothing import TemporalDepthSmoother
from reacher import forward_kinematics as fk
from reacher import inverse_kinematics as ik
from reacher import reacher_sim_utils as sim_utils


# Every waypoint fixes Y and Z; only X changes. The original HO3 IK solves
# the joints at each waypoint. Real motor limits are NOT verified here.


def set_sim_joints(robot_id, joint_ids, angles):
    for joint_id, angle in zip(joint_ids, angles):
        p.setJointMotorControl2(
            robot_id, joint_id, p.POSITION_CONTROL,
            targetPosition=float(angle), force=2.0,
        )


def main():
    parser = argparse.ArgumentParser(description="OAK-D W obstacle avoidance -> PyBullet simulation")
    parser.add_argument("--tolerance", type=float, default=0.15)
    args = parser.parse_args()

    # Precompute and verify the entire X-only path with the original HO3 IK.
    path = build_x_trajectory()  # ordered RETRACTED -> EXTENDED
    print(f"X-axis path: RETRACTED {path[0][0]} -> EXTENDED {path[-1][0]}")
    print(f"{len(path)} IK waypoints, max position error "
          f"{max(item[2] for item in path) * 1000:.2f} mm")

    robot_id = sim_utils.load_reacher()  # GUI-only simulation
    joint_ids = sim_utils.get_joint_ids(robot_id)
    if len(joint_ids) != 3:
        raise RuntimeError(f"Expected 3 movable robot joints, found {len(joint_ids)}")
    sim_utils.zero_damping(robot_id)
    p.setGravity(0, 0, 0)
    # The depth camera blocks while waiting for frames. Manually step the
    # simulation instead of relying on real-time simulation to advance.
    p.setRealTimeSimulation(0)
    p.setTimeStep(1.0 / 240.0)

    target_sphere = sim_utils.create_debug_sphere([1, 1, 1, 1], radius=0.009)
    foot_sphere = sim_utils.create_debug_sphere([0, 0, 1, 1], radius=0.009)

    # Put the simulated leg in its extended pose at launch.
    selected = "EXTENDED"
    path_index = len(path) - 1
    desired_xyz, angles, _ = path[path_index]
    for joint_id, angle in zip(joint_ids, angles):
        p.resetJointState(robot_id, joint_id, float(angle))
    set_sim_joints(robot_id, joint_ids, angles)
    p.resetBasePositionAndOrientation(target_sphere, desired_xyz, [0, 0, 0, 1])

    detector = RelativeObstacleState(
        tolerance_m=args.tolerance,
        confirm_frames=5,
    )
    hand_filter = TemporalDepthSmoother()
    robot_filter = TemporalDepthSmoother()
    pipeline, queue = make_depth_pipeline()
    print("Camera controls PyBullet only. NO REAL ROBOT COMMANDS.", flush=True)
    print(f"Retract when abs(hand_min - robot_min) <= {args.tolerance:.2f} m.", flush=True)
    print("Move an obstacle into and out of the green HAND rectangle. 's' saves image; 'q' quits.", flush=True)

    try:
        with pipeline:
            pipeline.start()
            last_printed = None
            last_sim_report = 0.0
            while pipeline.isRunning():
                msg = queue.get()
                depth_mm = msg.getFrame()
                if depth_mm is None or depth_mm.ndim != 2:
                    continue
                depth_m = oriented_depth(depth_mm)
                raw_hand_depth = closest_valid_depth(crop_box(depth_m, HAND_BOX))
                raw_robot_depth = closest_valid_depth(crop_box(depth_m, ROBOT_BOX))
                hand_depth = hand_filter.update(raw_hand_depth)
                robot_depth = robot_filter.update(raw_robot_depth)
                state = detector.update(hand_depth, robot_depth)

                if state in ("EXTENDED", "RETRACTED") and state != selected:
                    selected = state
                    print(f"SIM TARGET: {selected}", flush=True)
                # Move one prevalidated X-axis waypoint per camera frame.
                # No depth reading -> hold the last commanded target.
                if state != "NO_DEPTH":
                    desired_index = len(path) - 1 if selected == "EXTENDED" else 0
                    if path_index < desired_index:
                        path_index += 1
                    elif path_index > desired_index:
                        path_index -= 1

                current_xyz, current_angles, _ = path[path_index]
                set_sim_joints(robot_id, joint_ids, current_angles)
                p.resetBasePositionAndOrientation(target_sphere, current_xyz, [0, 0, 0, 1])

                # Advance the PyBullet motors while the camera is streaming.
                # At around 30 camera frames/s, eight 1/240-s steps per frame
                # give approximately real-time playback.
                for _ in range(8):
                    p.stepSimulation()

                sim_angles = np.array([p.getJointState(robot_id, j)[0] for j in joint_ids])
                sim_foot = fk.fk_foot(sim_angles)[:3, 3]
                p.resetBasePositionAndOrientation(foot_sphere, sim_foot, [0, 0, 0, 1])
                current_target = path[path_index][0]
                position_error = float(np.linalg.norm(current_target - sim_foot))
                now = time.monotonic()
                if now - last_sim_report >= 1.0:
                    print(
                        f"SIM STATUS: commanded={selected}, X target={current_target[0]:.4f} m, "
                        f"actual angles={np.round(sim_angles, 3)}, "
                        f"FK error={position_error * 1000:.1f} mm",
                        flush=True,
                    )
                    last_sim_report = now

                printed = (state, selected)
                if printed != last_printed:
                    hand_str = f"{hand_depth:.3f} m" if math.isfinite(hand_depth) else "NO_DEPTH"
                    robot_str = f"{robot_depth:.3f} m" if math.isfinite(robot_depth) else "NO_DEPTH"
                    print(f"Hand={hand_str}  Robot={robot_str}  sensor={state}  commanded={selected}", flush=True)
                    last_printed = printed

                scaled = np.clip((depth_m - 0.35) / (3.0 - 0.35), 0, 1)
                gray = (255.0 * (1.0 - scaled)).astype(np.uint8)
                display = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
                invalid = (~np.isfinite(depth_m)) | (depth_m < 0.35) | (depth_m > 3.0)
                display[invalid] = (0, 0, 0)
                draw_boxes(display)
                hand_str = f"{hand_depth:.3f} m" if math.isfinite(hand_depth) else "NO_DEPTH"
                robot_str = f"{robot_depth:.3f} m" if math.isfinite(robot_depth) else "NO_DEPTH"
                lines = [
                    f"Hand nearest: {hand_str}",
                    f"Robot nearest: {robot_str}",
                    f"Sensor: {state}",
                    f"Simulated leg: {selected}",
                    f"FK distance to target: {position_error * 1000:.1f} mm",
                    f"Desired X: {current_xyz[0]:.3f} m, Y={current_xyz[1]:.3f}, Z={current_xyz[2]:.3f}",
                    "SIMULATION ONLY - NO MOTOR COMMANDS",
                ]
                for idx, line in enumerate(lines):
                    cv2.putText(display, line, (12, 30 + 30 * idx),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2)
                cv2.imshow("RBT350 OAK-D W -> PyBullet", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    name = f"oak_sim_{datetime.now():%Y%m%d_%H%M%S}.png"
                    cv2.imwrite(name, display)
                    print(f"Saved {name}", flush=True)
                if key in (ord('q'), 27):
                    break
    finally:
        cv2.destroyAllWindows()
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
