"""RBT350: OAK-D W hand detection + HO3 IK endpoint servo control.

Run from project root, with the working extra-credit environment active:
    python -m extra_credit.oak_camera_robot

There are no interactive confirmation prompts and no separate hold test. Running
this command explicitly enables PHYSICAL motor actuation after startup checks.
The motor's CURRENT pose is the extended pose on every launch.
All 81 HO3 IK waypoints are CHECKED, but physical motor goals are sent ONLY
for the extended and retracted endpoints (not one step per waypoint).

Edit MOVE_AXIS, MOVE_SIGN, MOVE_DISTANCE_M in oak_live_axis_preview.py.
Edit HAND_BOX/ROBOT_BOX and orientation in oak_zones.py.

The blue robot ROI is a depth reference, not object recognition or a calibrated
3D robot-to-camera transformation. The camera should be rigidly mounted and the
robot reference ROI should contain a stationary part of the robot/base.

Safety: secure/support the leg and keep the motor-power disconnect accessible.
Only use a reachable, collision-free configured axis path. The software cannot
sense collisions or prevent pinching. Do not launch before verifying the path.
"""

import math
import time
from datetime import datetime

import cv2
import numpy as np
import pybullet as p

from reacher.dynamixel_interface import Reacher
from extra_credit import oak_live_axis_preview as preview
from extra_credit import oak_real_axis_move as motor
from extra_credit.oak_depth_test import (
    RelativeObstacleState, closest_valid_depth, make_depth_pipeline,
)
from extra_credit.oak_zones import (
    HAND_BOX, ROBOT_BOX, oriented_depth, crop_box, draw_boxes,
)
from extra_credit.depth_smoothing import TemporalDepthSmoother

# ====================== CONFIGURATION ================================
# Axis and distance are configured in oak_live_axis_preview.py:
# MOVE_AXIS = 'x', 'y', or 'z'
# MOVE_SIGN = +1 or -1
# MOVE_DISTANCE_M = 0.01 ... 0.10

MOTOR_SPEED_DEG_S = 12.0       # Physical XL-320 moving-speed setting
CONTROL_HZ = 15.0              # Sensor/feedback monitoring, NOT waypoint rate
MAX_PHYSICAL_TRAVEL_M = 0.10
JOINT_CLEARANCE_DEG = 3.0
FEEDBACK_JUMP_DEG = 5.0
STARTUP_HOLD_S = 1.0
STARTUP_HOLD_DRIFT_DEG = 2.5
CAMERA_STALE_S = 0.8
DEPTH_TOLERANCE_M = 0.15
CONFIRM_FRAMES = 5

# Avoid reversing the robot because the depth result briefly flickers.
RETRACT_STABLE_S = 0.30        # Retract promptly when hand stays near
EXTEND_STABLE_S = 0.90         # Wait longer before moving back toward hand
NO_DEPTH_HOLD_S = 0.30        # Stop at current measured pose if camera loses tracking

# A single endpoint goal may legitimately be tens of degrees from actual pose.
# Never treat that NORMAL distance as a tracking error. Check for actual
# progress, limits, bad feedback, and excessive movement duration instead.
SETTLED_DEG = 2.0
STALL_PROGRESS_DEG = 0.35
STALL_TIMEOUT_S = 3.0
MOTION_TIMEOUT_MULTIPLIER = 2.5
MOTION_TIMEOUT_EXTRA_S = 3.0
# =====================================================================


def fmt_depth(v):
    return f"{v:.3f} m" if math.isfinite(v) else "NO_DEPTH"


def valid_feedback(robot, previous, low, high):
    """Read real angles, rejecting invalid, out-of-limit, or discontinuous data."""
    q = motor.angles(robot)
    motor.check(q, low, high, 'physical feedback')
    if previous is not None:
        jump = np.max(np.abs(np.rad2deg(q - previous)))
        if jump > FEEDBACK_JUMP_DEG:
            raise RuntimeError(f'Unexpected encoder jump {jump:.1f} deg; stopping')
    return q


def enable_at_measured_pose(robot, planned_start, low, high, display):
    """Set goal to current angle BEFORE enabling torque, then verify stable readback."""
    now_pose = valid_feedback(robot, planned_start, low, high)
    if np.max(np.abs(np.rad2deg(now_pose - planned_start))) > motor.STARTUP_STABILITY_DEG:
        raise RuntimeError('Robot moved after initial path planning; restart')

    # Pypot Dxl320IO moving-speed setpoint uses degrees/second.
    robot.dxl_io.set_moving_speed({mid: MOTOR_SPEED_DEG_S for mid in motor.IDS})
    motor.send_goal(robot, now_pose, low, high)
    robot.dxl_io.enable_torque(motor.IDS)
    print('Torque enabled at current position; verifying stable startup...', flush=True)

    last = now_pose
    until = time.monotonic() + STARTUP_HOLD_S
    while time.monotonic() < until:
        actual = valid_feedback(robot, last, low, high)
        if np.max(np.abs(np.rad2deg(actual - now_pose))) > STARTUP_HOLD_DRIFT_DEG:
            raise RuntimeError('Unexpected movement after enabling torque')
        display(preview.to_sim(actual))
        last = actual
        time.sleep(0.07)
    print('Startup position stable. Autonomous camera control active.', flush=True)
    return last


def draw_depth(depth_m, hand_depth, robot_depth, state, index, total, motor_angle):
    """Show correctly oriented depth with the unchanged active/reference ROIs."""
    valid = np.isfinite(depth_m) & (depth_m >= 0.35) & (depth_m <= 3.0)
    gray = np.zeros(depth_m.shape, dtype=np.uint8)
    normalized = np.clip((depth_m[valid] - 0.35) / (3.0 - 0.35), 0, 1)
    gray[valid] = (255 * (1 - normalized)).astype(np.uint8)
    disp = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    disp[~valid] = 0
    draw_boxes(disp)
    rows = [
        f'HAND {fmt_depth(hand_depth)}  ROBOT {fmt_depth(robot_depth)}',
        f'Sensor {state}  waypoint {index}/{total}',
        f'Physical motors: {np.round(np.rad2deg(motor_angle), 1)} deg',
        'LIVE REAL ROBOT - q or Esc to stop',
    ]
    for i, text in enumerate(rows):
        cv2.putText(disp, text, (10, 23 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
    return disp


def main():
    if not 0 < preview.MOVE_DISTANCE_M <= MAX_PHYSICAL_TRAVEL_M:
        raise RuntimeError(
            f'Autonomous physical distance must be >0 and <= {MAX_PHYSICAL_TRAVEL_M} m. '
            'Change MOVE_DISTANCE_M in oak_live_axis_preview.py.'
        )
    print(f'LIVE PHYSICAL ROBOT. Axis={preview.MOVE_AXIS.upper()} '
          f'sign={preview.MOVE_SIGN:+d} distance={preview.MOVE_DISTANCE_M:.3f} m; '
          f'motor speed={MOTOR_SPEED_DEG_S:.1f} deg/s', flush=True)
    print('No prompts. Starting this command enables torque after validation.', flush=True)
    print('Secure the robot and keep a hardware power cutoff accessible.', flush=True)

    robot = Reacher()
    torque_enabled = False
    normal_exit = False
    try:
        low, high = motor.bounds(robot)
        initial_real = motor.read_stable(robot, low, high)
        initial_sim = preview.to_sim(initial_real)
        print('Live physical starting pose (deg):',
              np.round(np.rad2deg(initial_real), 2), flush=True)
        path_sim, extended_xyz, retracted_xyz = preview.plan_path(initial_sim, low, high)
        path_real = np.asarray([preview.to_real(q) for q in path_sim])
        # The endpoint must not just graze a motor's configured angle limit.
        # This is a clearance check in motor-angle space, not collision detection.
        inner_low = low + np.deg2rad(JOINT_CLEARANCE_DEG)
        inner_high = high - np.deg2rad(JOINT_CLEARANCE_DEG)
        if np.any(path_real < inner_low) or np.any(path_real > inner_high):
            worst_low = np.rad2deg(np.min(path_real, axis=0))
            worst_high = np.rad2deg(np.max(path_real, axis=0))
            raise RuntimeError(
                f'Planned physical path is too close to a joint limit. '
                f'Path min={np.round(worst_low,1)} deg, '
                f'path max={np.round(worst_high,1)} deg; '
                f'require >= {JOINT_CLEARANCE_DEG:.1f} deg extra clearance '
                f'inside {np.round(np.rad2deg(low),1)}..'
                f'{np.round(np.rad2deg(high),1)} deg. '
                'Choose a smaller MOVE_DISTANCE_M or reposition the starting pose.'
            )
        display = preview.create_preview(path_sim, extended_xyz, retracted_xyz)
        display(initial_sim)

        # Start the actual camera BEFORE ever energizing or commanding the motors.
        detector = RelativeObstacleState(tolerance_m=DEPTH_TOLERANCE_M,
                                         confirm_frames=CONFIRM_FRAMES)
        hand_filter = TemporalDepthSmoother()
        robot_filter = TemporalDepthSmoother()
        pipeline, queue = make_depth_pipeline()
        with pipeline:
            pipeline.start()
            if not pipeline.isRunning():
                raise RuntimeError('OAK-D W camera did not start')
            print('Camera running. Robot ROI must show a fixed part of the base.', flush=True)

            # Fresh reading after camera initialization. Prevents commanding an old pose.
            current = valid_feedback(robot, initial_real, low, high)
            if np.max(np.abs(np.rad2deg(current - initial_real))) > motor.STARTUP_STABILITY_DEG:
                raise RuntimeError('Robot moved while camera started; restart')
            # Flag enabled before entering the enabling sequence, so an exception
            # mid-sequence always attempts to turn torque off on failure.
            torque_enabled = True
            current = enable_at_measured_pose(robot, initial_real, low, high, display)
            commanded = current.copy()

            # The 81 waypoint path was validated above. No step-by-step
            # servo execution: camera states choose only the two endpoints.
            index = 0
            state = 'NO_DEPTH'
            hand = robot_depth = float('nan')
            recent_frame = time.monotonic()
            last_status = recent_frame
            next_control = recent_frame
            last_state = state
            state_since = recent_frame
            accepted_state = 'NO_DEPTH'
            goal = current.copy()
            last_command_time = recent_frame
            last_motion_started = recent_frame
            last_motion_timeout = 0.0
            progress_pose = current.copy()
            progress_time = np.full(3, recent_frame, dtype=float)

            while pipeline.isRunning() and p.isConnected():
                now = time.monotonic()
                msg = queue.tryGet()
                if msg is not None:
                    for _ in range(4):
                        newer = queue.tryGet()
                        if newer is None:
                            break
                        msg = newer
                    raw = msg.getFrame()
                    if raw is not None and raw.ndim == 2:
                        depth_m = oriented_depth(raw)
                        hand_raw = closest_valid_depth(crop_box(depth_m, HAND_BOX))
                        robot_raw = closest_valid_depth(crop_box(depth_m, ROBOT_BOX))
                        hand = hand_filter.update(hand_raw)
                        robot_depth = robot_filter.update(robot_raw)
                        state = detector.update(hand, robot_depth)
                        recent_frame = time.monotonic()
                        if state != last_state:
                            state_since = recent_frame
                            print(f'Depth: hand={fmt_depth(hand)} robot={fmt_depth(robot_depth)} '
                                  f'-> {state}', flush=True)
                            last_state = state
                        disp = draw_depth(depth_m, hand, robot_depth, state,
                                          index, len(path_real) - 1, current)
                        cv2.imshow('RBT350 OAK-D W + physical leg', disp)

                if now - recent_frame > CAMERA_STALE_S:
                    if state != 'NO_DEPTH':
                        print('Camera stale: stopping physical movement.', flush=True)
                        state = 'NO_DEPTH'
                        state_since = now
                        last_state = state

                if now >= next_control:
                    next_control = now + 1.0 / CONTROL_HZ
                    current = valid_feedback(robot, current, low, high)
                    display(preview.to_sim(current))

                    # Find the nearest PREVALIDATED waypoint for a display-only
                    # progress indicator; not for commanding servo positions.
                    errors_by_waypoint = np.max(np.abs(path_real - current), axis=1)
                    index = int(np.argmin(errors_by_waypoint))

                    # Stabilize observed depth state before changing motor goal.
                    stable_s = now - state_since
                    proposed = None
                    if state == 'RETRACTED' and stable_s >= RETRACT_STABLE_S:
                        proposed = 'RETRACTED'
                    elif state == 'EXTENDED' and stable_s >= EXTEND_STABLE_S:
                        proposed = 'EXTENDED'
                    elif state == 'NO_DEPTH' and stable_s >= NO_DEPTH_HOLD_S:
                        proposed = 'NO_DEPTH'

                    if proposed is not None and proposed != accepted_state:
                        if proposed == 'RETRACTED':
                            new_goal = path_real[-1].copy()
                        elif proposed == 'EXTENDED':
                            new_goal = path_real[0].copy()
                        else:
                            # Freeze the motor at valid MEASURED position on loss
                            # of depth; never use an untrusted encoder reading.
                            new_goal = current.copy()

                        # This sends ONE goal directly to each Dynamixel motor.
                        # Their configured speed limits the physical motion.
                        motor.send_goal(robot, new_goal, low, high)
                        goal = new_goal
                        accepted_state = proposed
                        last_command_time = now
                        last_motion_started = now
                        movement_deg = np.max(np.abs(np.rad2deg(goal - current)))
                        last_motion_timeout = (MOTION_TIMEOUT_EXTRA_S +
                            MOTION_TIMEOUT_MULTIPLIER * movement_deg / MOTOR_SPEED_DEG_S)
                        progress_pose = current.copy()
                        progress_time[:] = now
                        print(f'GOAL {proposed}: target_deg='
                              f'{np.round(np.rad2deg(goal), 1)} '
                              f'(one endpoint motor command, speed '
                              f'{MOTOR_SPEED_DEG_S:.1f} deg/s)', flush=True)

                    error_deg = np.abs(np.rad2deg(goal - current))
                    moving = accepted_state in ('RETRACTED', 'EXTENDED') and \
                             np.any(error_deg > SETTLED_DEG)
                    if moving:
                        # Monitor each joint that still needs to move, not only
                        # the joint with the largest remaining goal error.
                        for j in range(3):
                            if error_deg[j] <= SETTLED_DEG:
                                progress_time[j] = now
                                progress_pose[j] = current[j]
                            elif abs(np.rad2deg(current[j] - progress_pose[j])) >= STALL_PROGRESS_DEG:
                                progress_time[j] = now
                                progress_pose[j] = current[j]
                            elif now - progress_time[j] > STALL_TIMEOUT_S:
                                raise RuntimeError(
                                    f'Motor {motor.IDS[j]} appears stalled; '
                                    f'error={error_deg[j]:.1f} deg for '
                                    f'{STALL_TIMEOUT_S:.1f} s')
                        if now - last_motion_started > last_motion_timeout:
                            raise RuntimeError(
                                f'Endpoint motion timed out, remaining motor errors '
                                f'{np.round(error_deg,1)} deg')

                    if now - last_status > 2.0:
                        print(f'[{state}] commanded={accepted_state} '
                              f'waypoint~{index}/{len(path_real)-1} '
                              f'actual_deg={np.round(np.rad2deg(current),1)} '
                              f'goal_error_deg={np.round(error_deg,1)}', flush=True)
                        last_status = now

                key = cv2.waitKey(1) & 0xFF
                if key == ord('s') and 'disp' in locals():
                    name = f'oak_robot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
                    cv2.imwrite(name, disp)
                    print('Saved', name, flush=True)
                if key in (ord('q'), 27):
                    print('Operator requested stop.', flush=True)
                    normal_exit = True
                    break
                time.sleep(0.008)

            if not pipeline.isRunning():
                raise RuntimeError('OAK-D W pipeline unexpectedly stopped')
            if not p.isConnected() and not normal_exit:
                raise RuntimeError('PyBullet display closed unexpectedly')

    except KeyboardInterrupt:
        print('Stopped via Ctrl+C.', flush=True)
        normal_exit = True
    except Exception as exc:
        print(f'STOP - {exc}', flush=True)
        # Never issue a last-position hold from an INVALID encoder reading.
        if torque_enabled:
            try:
                robot.dxl_io.disable_torque(motor.IDS)
                print('Torque disabled due to fault. SUPPORT THE LEG.', flush=True)
            except Exception as stop_exc:
                print(f'Torque disable failed ({stop_exc}); disconnect motor power.',
                      flush=True)
        raise
    finally:
        cv2.destroyAllWindows()
        if p.isConnected():
            p.disconnect()
        if normal_exit and torque_enabled:
            # To stop on operator exit, disable torque. This is not a mechanical
            # brake; externally support the leg, as with fault shutdown.
            try:
                robot.dxl_io.disable_torque(motor.IDS)
                print('Exit: motor torque disabled. SUPPORT THE LEG.', flush=True)
            except Exception as stop_exc:
                print(f'Could not disable torque: {stop_exc}. '
                      'Disconnect motor power if necessary.', flush=True)
        robot.dxl_io.close()


if __name__ == '__main__':
    main()
