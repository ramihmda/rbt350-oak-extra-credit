"""Commission a small physical RBT350 Cartesian movement using the existing HO3 IK.

This deliberately does NOT enable camera-triggered physical motion. The camera
files stay unchanged. The motor's current pose is re-read on EVERY invocation.

Usage from project root (with .venv-extra activated):
    python -m extra_credit.oak_real_axis_move                 # read-only preview
    python -m extra_credit.oak_real_axis_move --hold-test     # torque-on stationary test
    python -m extra_credit.oak_real_axis_move --distance-m 0.005 --execute

MOVE_AXIS and MOVE_SIGN come from extra_credit/oak_live_axis_preview.py.
"""

import argparse
import time
import numpy as np
import pybullet as p

from reacher.dynamixel_interface import Reacher
from extra_credit import oak_live_axis_preview as preview

IDS = [1, 2, 3]
STARTUP_SAMPLES = 8
STARTUP_STABILITY_DEG = 2.0
STARTUP_HOLD_ERROR_DEG = 2.5
FEEDBACK_JUMP_DEG = 5.0
MAX_TRACKING_LAG_DEG = 4.0
FINAL_POSITION_TOL_DEG = 1.5
MAX_STARTUP_WAIT_S = 1.5
MAX_FINAL_WAIT_S = 3.5
MOTOR_SPEED_DEG_PER_S = 8.0
TRAJECTORY_POINTS = 21
WAYPOINT_INTERVAL_S = 0.20
# Deliberately small until previous -150-degree fault and tracking timeout are resolved.
MAX_PHYSICAL_TEST_DISTANCE_M = 0.01


def degrees(q):
    return np.rad2deg(np.asarray(q, dtype=float))


def angles(robot):
    q = np.asarray(robot.get_joint_positions(), dtype=float)
    if q.shape != (3,) or not np.all(np.isfinite(q)):
        raise RuntimeError(f"Nonfinite or malformed motor feedback: {q}")
    return q


def bounds(robot):
    io = robot.dxl_io
    if list(robot.motor_IDs) != IDS:
        raise RuntimeError(f"Expected motor IDs {IDS}; got {robot.motor_IDs}")
    if tuple(io.get_model(IDS)) != ("XL-320",) * 3:
        raise RuntimeError("Expected exactly three XL-320 motors")
    modes = tuple(io.get_control_mode(IDS))
    if any(m != 'joint' for m in modes):
        raise RuntimeError(f"Motor not in joint mode: {modes}")
    lim = np.asarray(io.get_angle_limit(IDS), dtype=float)
    if lim.shape != (3,2) or not np.all(np.isfinite(lim)):
        raise RuntimeError(f"Invalid motor configured limits: {lim}")
    lo = np.deg2rad(np.maximum(lim[:,0], -150.0) + 5.0)
    hi = np.deg2rad(np.minimum(lim[:,1], 150.0) - 5.0)
    if np.any(lo >= hi):
        raise RuntimeError('Invalid joint limits after margin')
    return lo, hi


def check(q, lo, hi, context='feedback'):
    q = np.asarray(q, dtype=float)
    if q.shape != (3,) or not np.all(np.isfinite(q)):
        raise RuntimeError(f'{context}: invalid angle vector {q}')
    if np.any(q < lo) or np.any(q > hi):
        raise RuntimeError(
            f'{context}: motor angles {np.round(degrees(q),2)} deg outside '
            f'{np.round(degrees(lo),1)} to {np.round(degrees(hi),1)} deg')


def read_stable(robot, lo, hi):
    records=[]
    for _ in range(STARTUP_SAMPLES):
        q=angles(robot)
        check(q,lo,hi,'startup')
        records.append(q)
        time.sleep(0.10)
    rec=np.asarray(records)
    if np.max(np.ptp(degrees(rec),axis=0)) > STARTUP_STABILITY_DEG:
        raise RuntimeError('Motor pose changed during startup; secure robot and retry')
    return np.median(rec,axis=0)


def send_goal(robot, q, lo, hi):
    check(q, lo, hi, 'requested motor goal')
    robot.dxl_io.set_goal_position({i: float(v) for i,v in zip(IDS,degrees(q))})


def sample_checked(robot, last, lo, hi):
    q=angles(robot)
    check(q,lo,hi,'motor feedback')
    if last is not None and np.max(np.abs(degrees(q-last))) > FEEDBACK_JUMP_DEG:
        raise RuntimeError(f'Feedback jumped > {FEEDBACK_JUMP_DEG} deg: '
                           f'{np.round(degrees(last),1)} -> {np.round(degrees(q),1)}')
    return q


def wait_for_pose(robot, goal, prev, lo, hi, tolerance_deg, timeout_s, display):
    deadline=time.monotonic()+timeout_s
    latest=prev
    while time.monotonic()<deadline:
        latest=sample_checked(robot,latest,lo,hi)
        display(preview.to_sim(latest))
        if np.max(np.abs(degrees(latest-goal))) <= tolerance_deg:
            return latest
        time.sleep(0.06)
    raise RuntimeError(f'Motor did not settle. Actual={np.round(degrees(latest),1)} deg, '
                       f'goal={np.round(degrees(goal),1)} deg')


def enable_stable_hold(robot, start, lo, hi, display):
    """Do not move to a new target: synchronize goal to PRESENT position first."""
    before=sample_checked(robot, start,lo,hi)
    if np.max(np.abs(degrees(before-start)))>STARTUP_STABILITY_DEG:
        raise RuntimeError('Robot moved since path planning; re-run')
    # Goal is current measured pose, not the IK trajectory or previous saved goal.
    robot.dxl_io.set_moving_speed({i: MOTOR_SPEED_DEG_PER_S for i in IDS})
    send_goal(robot,before,lo,hi)
    robot.dxl_io.enable_torque(IDS)
    latest=before
    began=time.monotonic()
    while time.monotonic()-began < MAX_STARTUP_WAIT_S:
        latest=sample_checked(robot,latest,lo,hi)
        display(preview.to_sim(latest))
        if np.max(np.abs(degrees(latest-before)))>STARTUP_HOLD_ERROR_DEG:
            raise RuntimeError('Joint moved unexpectedly when torque enabled')
        time.sleep(0.07)
    print('PASS: torque enabled, startup hold stable. Actual physical angles (deg):',
          np.round(degrees(latest),2),flush=True)
    return latest


def run_path(robot,path_sim,lo,hi,actual,display):
    """Stream a short, low-speed path without blocking on each sub-degree step."""
    indexes=np.unique(np.rint(np.linspace(0,len(path_sim)-1,TRAJECTORY_POINTS)).astype(int))
    forward=[preview.to_real(path_sim[i]) for i in indexes]
    reverse=forward[-2::-1]
    for label,section in [('RETRACT',forward[1:]),('EXTEND',reverse)]:
        print(label,flush=True)
        phase_start=actual.copy()
        for n,goal in enumerate(section,1):
            check(goal,lo,hi,'waypoint')
            # Never issue a new waypoint if the previous one is lagging too far.
            if np.max(np.abs(degrees(actual-goal)))>MAX_TRACKING_LAG_DEG:
                raise RuntimeError('Motor lag exceeded limit before command')
            send_goal(robot,goal,lo,hi)
            time.sleep(WAYPOINT_INTERVAL_S)
            actual=sample_checked(robot,actual,lo,hi)
            display(preview.to_sim(actual))
            error=np.abs(degrees(actual-goal))
            if np.max(error)>MAX_TRACKING_LAG_DEG:
                raise RuntimeError(f'Motor lag {np.round(error,1)} deg exceeds '
                                   f'{MAX_TRACKING_LAG_DEG} deg')
            if n % 5 == 0 or n == len(section):
                print(f'  {n}/{len(section)} actual (deg) = '
                      f'{np.round(degrees(actual),1)}',flush=True)
        actual=wait_for_pose(robot,section[-1],actual,lo,hi,
                             FINAL_POSITION_TOL_DEG,MAX_FINAL_WAIT_S,display)
        print(label+' verified. Final measured angles:',np.round(degrees(actual),1),flush=True)
    return actual


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distance-m',type=float,default=0.005,
                        help='Physical test distance (default 0.005 m)')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--hold-test',action='store_true',help='Enable torque at current pose, no trajectory')
    group.add_argument('--execute',action='store_true',help='Move a small distance, then return')
    args=parser.parse_args()
    if not np.isfinite(args.distance_m) or not (0<args.distance_m<=MAX_PHYSICAL_TEST_DISTANCE_M):
        parser.error(f'For initial physical testing use distance <= {MAX_PHYSICAL_TEST_DISTANCE_M} m')
    # Copy settings from the already-working preview, override only the distance.
    preview.MOVE_DISTANCE_M = args.distance_m
    print(f'Axis={preview.MOVE_AXIS.upper()}, sign={preview.MOVE_SIGN:+d}, '
          f'physical test distance={args.distance_m*100:.2f} cm')
    print('Camera detection files remain unchanged and are not issuing motor commands.')
    robot=Reacher()
    output_started=False
    test_succeeded=False
    try:
        lo,hi=bounds(robot)
        physical_start=read_stable(robot,lo,hi)
        sim_start=preview.to_sim(physical_start)
        print('Starting real angles (deg):',np.round(degrees(physical_start),2))
        path,xyz0,xyz1=preview.plan_path(sim_start,lo,hi)
        display=preview.create_preview(path,xyz0,xyz1)
        display(sim_start)
        print('PyBullet preview reflects live measured startup pose.')
        if not args.hold_test and not args.execute:
            print('DRY RUN COMPLETE — NO REAL MOTOR COMMANDS. Use --hold-test next.')
            return
        print('WARNING: Motor torque may move the leg; support the mechanism, '
              'clear the workspace, and have a physical power cutoff available.')
        expected='HOLD' if args.hold_test else 'MOVE'
        answer=input(f'Type {expected} to enable motor torque: ').strip()
        if answer!=expected:
            print('Cancelled. No real motor goals sent.')
            return
        output_started=True
        actual=enable_stable_hold(robot,physical_start,lo,hi,display)
        if args.hold_test:
            print('HOLD TEST PASSED. No retract command was issued.')
            test_succeeded=True
            return
        actual=run_path(robot,path,lo,hi,actual,display)
        print('PASS: One short physical retract-and-extend cycle completed.')
        print('Measured foot XYZ (m):',np.round(preview.foot_xyz(preview.to_sim(actual)),5))
        test_succeeded=True
    except (Exception,KeyboardInterrupt) as exc:
        print('STOP: '+str(exc),flush=True)
        if output_started:
            # Never send a goal based on an abnormal (-150 deg) feedback sample.
            # Disable torque instead; arm MUST be physically supported.
            try:
                robot.dxl_io.disable_torque(IDS)
                print('Torque disabled after fault. Support leg; it may move freely.',flush=True)
            except Exception as e:
                print(f'Failed to disable torque ({e}); use hardware power cutoff.',flush=True)
        raise
    finally:
        if p.isConnected():
            p.disconnect()
        robot.dxl_io.close()
        if test_succeeded:
            print('NOTE: After a SUCCESSFUL test, torque may remain enabled to hold the pose. '
                  'Support the robot before powering down.',flush=True)


if __name__=='__main__':
    main()
