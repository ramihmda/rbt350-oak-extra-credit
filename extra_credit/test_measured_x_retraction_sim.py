"""Preview the measured HO3 robot pose and a 2-cm X-axis retraction.

Run from the RBT350 repo root:
    python -m extra_credit.test_measured_x_retraction_sim

Kinematic PyBullet preview only: no camera or Dynamixel motor access.
The HO3 IK and FK functions are used without editing their source files.
"""

import time
import numpy as np
import pybullet as p

from reacher import forward_kinematics as fk
from reacher import inverse_kinematics as ik
from reacher import reacher_sim_utils as sim_utils

# Recorded from the real_to_sim readback, in SIMULATION joint conventions.
EXTENDED_Q = np.array([1.574, -0.878, -1.108], dtype=float)
X_RETRACTION_M = 0.020
WAYPOINTS = 41
MAX_FK_ERROR_M = 0.001  # Tight preview test: 1 mm
MAX_JOINT_CHANGE_RAD = 0.15


def foot_xyz(q):
    return np.asarray(fk.fk_foot(q)[:3, 3], dtype=float)


def build_path():
    extended_xyz = foot_xyz(EXTENDED_Q)
    retracted_xyz = extended_xyz + np.array([-X_RETRACTION_M, 0.0, 0.0])

    # A negative X move is an X-axis move; it is not necessarily a 2-cm
    # reduction in radial distance from the robot base.
    print("Recorded extended joint angles (sim rad):", np.round(EXTENDED_Q, 6))
    print("Extended foot XYZ (m):", np.round(extended_xyz, 6))
    print("Retracted target XYZ (m):", np.round(retracted_xyz, 6))
    print("Distance from base before/after (m):",
          round(float(np.linalg.norm(extended_xyz)), 6),
          round(float(np.linalg.norm(retracted_xyz)), 6))

    # Tighten the preview's convergence settings *in this process only*.
    # This does not modify the student's original HO3 source files.
    ik.TOLERANCE = 1e-5
    ik.MAX_ITERATIONS = 30

    path = [(extended_xyz.copy(), EXTENDED_Q.copy())]
    previous = EXTENDED_Q.copy()
    for i, fraction in enumerate(np.linspace(0.0, 1.0, WAYPOINTS)[1:], start=1):
        target = extended_xyz + fraction * (retracted_xyz - extended_xyz)
        q = np.asarray(ik.calculate_inverse_kinematics(target, previous.copy()), dtype=float)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"Invalid IK joint angles at waypoint {i}: {q}")
        error = float(np.linalg.norm(foot_xyz(q) - target))
        if error > MAX_FK_ERROR_M:
            raise RuntimeError(f"IK failed at waypoint {i}: {error * 1000:.2f} mm FK error")
        change = float(np.max(np.abs(q - previous)))
        if change > MAX_JOINT_CHANGE_RAD:
            raise RuntimeError(f"Unexpected joint jump {change:.3f} rad at waypoint {i}")
        path.append((target, q))
        previous = q

    print(f"Verified {len(path)} Cartesian waypoints, with Y and Z fixed.")
    print("Retracted IK angles (sim rad):", np.round(path[-1][1], 6))
    print("Final FK error (mm):",
          round(float(np.linalg.norm(foot_xyz(path[-1][1]) - retracted_xyz)) * 1000, 4))
    return path


def main():
    path = build_path()  # Validate full path before opening PyBullet.
    robot = sim_utils.load_reacher()
    try:
        joint_ids = sim_utils.get_joint_ids(robot)
        if len(joint_ids) != 3:
            raise RuntimeError(f"Expected 3 actuated joints, found {len(joint_ids)}")
        p.setRealTimeSimulation(0)
        p.setGravity(0, 0, 0)

        # Report simulator URDF limits; do not mistake these for proven
        # physical Dynamixel motor limits.
        for i, joint_id in enumerate(joint_ids):
            info = p.getJointInfo(robot, joint_id)
            lo, hi = float(info[8]), float(info[9])
            if lo < hi:
                values = [float(q[i]) for _, q in path]
                if min(values) < lo or max(values) > hi:
                    print(f"WARNING: joint {i} path [{min(values):.4f}, {max(values):.4f}] "
                          f"is outside URDF bounds [{lo:.4f}, {hi:.4f}]. "
                          "Do NOT use as physical motor commands.")

        for xyz, q in path[:1]:
            for joint_id, angle in zip(joint_ids, q):
                p.resetJointState(robot, joint_id, float(angle))
        p.stepSimulation()

        try:
            mid = (path[0][0] + path[-1][0]) / 2
            p.resetDebugVisualizerCamera(cameraDistance=0.45, cameraYaw=50,
                                         cameraPitch=-20, cameraTargetPosition=mid.tolist())
        except Exception:
            pass

        start_marker = sim_utils.create_debug_sphere([0, 1, 0, 1], radius=0.008)
        end_marker = sim_utils.create_debug_sphere([1, 0, 0, 1], radius=0.008)
        p.resetBasePositionAndOrientation(start_marker, path[0][0].tolist(), [0, 0, 0, 1])
        p.resetBasePositionAndOrientation(end_marker, path[-1][0].tolist(), [0, 0, 0, 1])

        print("SIMULATION ONLY. Green = extended target, red = retracted target.")
        print("Playing three extend/retract cycles. Press Ctrl+C to stop.")
        for cycle in range(3):
            for direction, sequence in (("RETRACT", path), ("EXTEND", list(reversed(path)))):
                print(f"Cycle {cycle+1}: {direction}", flush=True)
                for target, q in sequence:
                    # Kinematic pose preview. This makes motion visible but
                    # does NOT simulate real motor torque or check collisions.
                    for joint_id, angle in zip(joint_ids, q):
                        p.resetJointState(robot, joint_id, float(angle))
                    p.stepSimulation()
                    time.sleep(0.07)
                actual_q = np.array([p.getJointState(robot, j)[0] for j in joint_ids])
                actual_xyz = foot_xyz(actual_q)
                print("  Final sim angles:", np.round(actual_q, 4),
                      "foot XYZ:", np.round(actual_xyz, 4),
                      "error (mm):", round(float(np.linalg.norm(actual_xyz - target)) * 1000, 3),
                      flush=True)
                time.sleep(0.8)
        print("Preview finished. Close the PyBullet window or press Ctrl+C.")
        while p.isConnected():
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopped simulation preview.")
    finally:
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
