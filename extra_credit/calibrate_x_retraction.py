"""RBT350: preview a retraction trajectory from a measured physical pose.

RUN FROM REPO ROOT:
    python -m extra_credit.calibrate_x_retraction

Read-only calculator: does not connect to or command the physical robot.
Enter the *Simulated robot joint positions* printed by HO3's --real_to_sim mode.
"""

import numpy as np

from reacher import forward_kinematics as fk
from reacher import inverse_kinematics as ik

RETRACT_DISTANCE_M = 0.02
WAYPOINT_COUNT = 11
MAX_POSITION_ERROR_M = 0.002


def main():
    raw = input("Enter SIMULATED robot angles [hip shoulder elbow] (rad): ")
    start_angles = np.fromstring(raw.replace("[", " ").replace("]", " ").replace(",", " "), sep=" ")
    if start_angles.shape != (3,) or not np.all(np.isfinite(start_angles)):
        raise ValueError("Please enter exactly 3 finite joint angles in radians")

    extended_xyz = fk.fk_foot(start_angles)[:3, 3]
    if not np.all(np.isfinite(extended_xyz)):
        raise ValueError("FK produced an invalid foot position")
    print("\nExtended angles (rad):", np.round(start_angles, 5))
    print("Extended foot XYZ (m):", np.round(extended_xyz, 5))

    # Move X toward the base-frame plane x=0. Which direction that is
    # depends on the sign of X in the manually selected extended pose.
    if abs(extended_xyz[0]) <= RETRACT_DISTANCE_M + 0.005:
        raise ValueError(
            f"Starting X={extended_xyz[0]:.4f} m is too close to zero for a "
            f"{RETRACT_DISTANCE_M:.3f} m X-only retraction. Choose another pose/distance."
        )
    direction = -np.sign(extended_xyz[0])
    retracted_xyz = extended_xyz.copy()
    retracted_xyz[0] += direction * RETRACT_DISTANCE_M
    print("Retracted foot XYZ (m):", np.round(retracted_xyz, 5))
    print(f"X displacement: {retracted_xyz[0] - extended_xyz[0]:+.4f} m")
    print("Y,Z displacement: 0 m (by design)")
    print("\nIK waypoint previews (NO MOTOR COMMANDS):")

    previous_angles = start_angles.copy()
    rows = []
    for i, t in enumerate(np.linspace(0.0, 1.0, WAYPOINT_COUNT)):
        xyz = extended_xyz.copy()
        xyz[0] += direction * RETRACT_DISTANCE_M * t
        guess = previous_angles.copy()
        for _ in range(4):
            angles = np.asarray(ik.calculate_inverse_kinematics(xyz, guess), dtype=float)
            if angles.shape != (3,) or not np.all(np.isfinite(angles)):
                raise ValueError(f"Invalid IK angles at waypoint {i}: {angles}")
            error = np.linalg.norm(fk.fk_foot(angles)[:3, 3] - xyz)
            if error < MAX_POSITION_ERROR_M:
                break
            guess = angles
        if error >= MAX_POSITION_ERROR_M:
            raise ValueError(f"Waypoint {i}: IK did not converge (error={error:.4f} m)")
        change = np.max(np.abs(angles - previous_angles))
        if change > 0.25:
            raise ValueError(f"Waypoint {i}: large angle change {change:.3f} rad; inspect pose")
        print(f"{i:2d} XYZ={np.round(xyz, 4)}  q={np.round(angles, 4)}  error={error*1000:.2f} mm")
        rows.append((xyz.copy(), angles.copy()))
        previous_angles = angles

    print("\nAll IK waypoints passed the *mathematical* checks.")
    print("Physical joint limits, signs, speed, clearance and feedback NOT verified.")
    print("DO NOT command motors using these angles without those checks.")


if __name__ == "__main__":
    main()
