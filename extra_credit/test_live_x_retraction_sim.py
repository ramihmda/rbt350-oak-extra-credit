"""Read the current physical RBT350 pose and preview an X-only retraction.

Run from the repository root with the robot connected:
    python -m extra_credit.test_live_x_retraction_sim
    python -m extra_credit.test_live_x_retraction_sim --retraction-m 0.015

READ-ONLY physical connection: this never sends motor-position commands.
The physical pose is sampled once at startup. PyBullet then previews the
Cartesian path, solved using the original HO3 forward/inverse kinematics.
"""

import argparse
import time

import numpy as np
import pybullet as p

from reacher.dynamixel_interface import Reacher
from reacher import forward_kinematics as fk
from reacher import inverse_kinematics as ik
from reacher import reacher_sim_utils as sim_utils

WAYPOINTS = 41
MAX_FK_ERROR_M = 0.002  # 2 mm Cartesian accuracy required for this preview
MAX_WAYPOINT_JOINT_CHANGE_RAD = 0.15


def read_current_pose():
    """Read motor angles, then convert physical shoulder sign to HO3 convention."""
    real_robot = Reacher()  # Connects to U2D2 and scans IDs 1, 2, 3.
    try:
        if list(real_robot.motor_IDs) != [1, 2, 3]:
            raise RuntimeError(f"Expected motor IDs [1,2,3]; got {real_robot.motor_IDs}")
        samples = []
        for _ in range(5):
            angles = np.asarray(real_robot.get_joint_positions(), dtype=float)
            if angles.shape != (3,) or not np.all(np.isfinite(angles)):
                raise RuntimeError(f"Invalid physical joint angles: {angles}")
            samples.append(angles)
            time.sleep(0.12)
        samples = np.asarray(samples)
        variation = np.ptp(samples, axis=0)
        if np.any(variation > 0.07):
            raise RuntimeError(
                f"Robot moved while reading initial pose (range {variation.round(3)} rad). "
                "Keep the leg stationary and restart."
            )
        q_real = np.median(samples, axis=0)
    finally:
        real_robot.dxl_io.close()

    q_sim = q_real.copy()
    q_sim[1] *= -1  # Matches reacher_manual_control.py --real_to_sim.
    print("Measured physical angles (rad):", np.round(q_real, 5))
    print("HO3 simulation angles (rad):", np.round(q_sim, 5))
    return q_sim


def foot_xyz(q):
    return np.asarray(fk.fk_foot(q)[:3, 3], dtype=float)


def build_path(q_start, retraction_m):
    start_xyz = foot_xyz(q_start)
    if not np.all(np.isfinite(start_xyz)):
        raise RuntimeError("FK returned invalid starting XYZ")
    if abs(start_xyz[0]) < retraction_m + 0.005:
        raise RuntimeError(
            f"Current foot X={start_xyz[0]:.4f} m is too close to x=0 for a "
            f"{retraction_m * 100:.1f} cm X retraction. Choose another extended pose "
            "or lower --retraction-m."
        )

    # Move X toward x=0. This is NOT guaranteed to be the same as moving
    # radially toward the base, since Y and Z are held constant.
    delta_x = -np.sign(start_xyz[0]) * retraction_m
    end_xyz = start_xyz + np.array([delta_x, 0.0, 0.0])
    print("Extended foot XYZ (m):", np.round(start_xyz, 5))
    print("Retracted target XYZ (m):", np.round(end_xyz, 5))
    print(f"Delta XYZ (m): [{delta_x:+.4f}, 0.0000, 0.0000]")

    # Use the exact HO3 IK implementation with stricter preview convergence.
    ik.TOLERANCE = 1e-5
    ik.MAX_ITERATIONS = 30
    path = [(start_xyz.copy(), q_start.copy())]
    previous_q = q_start.copy()
    for index, fraction in enumerate(np.linspace(0, 1, WAYPOINTS)[1:], 1):
        target = start_xyz + fraction * (end_xyz - start_xyz)
        q = np.asarray(
            ik.calculate_inverse_kinematics(target, previous_q.copy()), dtype=float
        )
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"Waypoint {index}: invalid IK angles {q}")
        error = float(np.linalg.norm(foot_xyz(q) - target))
        jump = float(np.max(np.abs(q - previous_q)))
        if error > MAX_FK_ERROR_M:
            raise RuntimeError(f"Waypoint {index}: FK/IK error {error*1000:.2f} mm")
        if jump > MAX_WAYPOINT_JOINT_CHANGE_RAD:
            raise RuntimeError(f"Waypoint {index}: joint jump {jump:.3f} rad")
        path.append((target, q))
        previous_q = q

    print(f"Verified {len(path)} IK waypoints; Y/Z targets are constant.")
    print("Final HO3 angles (rad):", np.round(path[-1][1], 5))
    print("Final FK error (mm):",
          round(float(np.linalg.norm(foot_xyz(path[-1][1]) - end_xyz))*1000, 3))
    return path


def preview(path, cycles):
    robot_id = sim_utils.load_reacher()
    try:
        joint_ids = sim_utils.get_joint_ids(robot_id)
        if len(joint_ids) != 3:
            raise RuntimeError(f"Expected 3 simulator joints, got {joint_ids}")
        p.setRealTimeSimulation(0)
        p.setGravity(0, 0, 0)

        for i, jid in enumerate(joint_ids):
            info = p.getJointInfo(robot_id, jid)
            lower, upper = float(info[8]), float(info[9])
            if lower < upper:
                values = [q[i] for _, q in path]
                if min(values) < lower or max(values) > upper:
                    print(f"WARNING: simulator joint {i} path outside URDF limits: "
                          f"[{min(values):.3f}, {max(values):.3f}] vs "
                          f"[{lower:.3f}, {upper:.3f}]")

        mid = ((path[0][0] + path[-1][0]) / 2).tolist()
        p.resetDebugVisualizerCamera(cameraDistance=0.45, cameraYaw=50,
                                     cameraPitch=-20, cameraTargetPosition=mid)
        first_marker = sim_utils.create_debug_sphere([0, 1, 0, 1], radius=0.008)
        end_marker = sim_utils.create_debug_sphere([1, 0, 0, 1], radius=0.008)
        p.resetBasePositionAndOrientation(first_marker, path[0][0].tolist(), [0, 0, 0, 1])
        p.resetBasePositionAndOrientation(end_marker, path[-1][0].tolist(), [0, 0, 0, 1])

        def draw_pose(q):
            for jid, angle in zip(joint_ids, q):
                p.resetJointState(robot_id, jid, float(angle))
            p.stepSimulation()

        draw_pose(path[0][1])
        print("SIMULATION ONLY — physical motors will not be commanded.")
        for cycle in range(1, cycles + 1):
            for phase, sequence in (("RETRACT", path),
                                    ("EXTEND", list(reversed(path)))):
                print(f"Cycle {cycle}: {phase}", flush=True)
                for target, q in sequence:
                    draw_pose(q)
                    time.sleep(0.07)
                q_actual = np.array([p.getJointState(robot_id, jid)[0] for jid in joint_ids])
                xyz_actual = foot_xyz(q_actual)
                print("  End XYZ:", np.round(xyz_actual, 4),
                      "error (mm):", round(float(np.linalg.norm(xyz_actual - target))*1000, 2),
                      flush=True)
                time.sleep(0.7)
        print("Preview completed. Press Ctrl+C to close.")
        while p.isConnected():
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if p.isConnected():
            p.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retraction-m", type=float, default=0.02,
                        help="positive X-only retraction distance in meters (default: 0.02)")
    parser.add_argument("--cycles", type=int, default=3)
    args = parser.parse_args()
    if not 0.0 < args.retraction_m <= 0.2:
        parser.error("--retraction-m must be greater than 0 and at most 0.04 m")
    if not 1 <= args.cycles <= 20:
        parser.error("--cycles must be between 1 and 20")

    print("Reading current PHYSICAL pose once at startup (read-only)...")
    q_start = read_current_pose()
    path = build_path(q_start, args.retraction_m)
    preview(path, args.cycles)


if __name__ == "__main__":
    main()
