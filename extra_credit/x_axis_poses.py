"""Cartesian X-axis targets for the RBT350 camera-controlled leg demo.

These are SIMULATION targets only. The physical robot's joint limits,
clearances, sign conventions, and safe speed must be verified separately.

The foot moves in the base coordinate frame while Y and Z remain fixed.
All waypoint joint angles come from the original HO3 IK function.
"""

import numpy as np

from reacher import forward_kinematics as fk
from reacher import inverse_kinematics as ik

# XYZ coordinates are in meters, expressed in the RBT350 base frame.
EXTENDED_X = 0.080
RETRACTED_X = 0.020
FIXED_Y = -0.0335
FIXED_Z = 0.180

# More waypoints make the intended Cartesian motion smoother.
WAYPOINT_COUNT = 25
SIM_ANGLE_LIMIT = np.pi / 2  # Preview check; NOT a real motor limit.
MAX_IK_ERROR_M = 0.002


def foot_target(x):
    """Return an XYZ foot target with only X changing."""
    return np.array([float(x), FIXED_Y, FIXED_Z], dtype=float)


def solve_ik_at_x(x, previous_guess=None):
    """Use the unmodified HO3 IK and verify its FK position error."""
    target = foot_target(x)

    if previous_guess is None:
        # Initial estimate on the elbow-negative branch of this planar leg.
        # These values are just IK guesses, not motor commands.
        fraction = np.clip((x - RETRACTED_X) / (EXTENDED_X - RETRACTED_X), 0, 1)
        shoulder_guess = 0.8848 + fraction * (1.0453 - 0.8848)
        elbow_guess = -1.3419 + fraction * (-1.0954 + 1.3419)
        guess = np.array([0.0, shoulder_guess + 0.015, elbow_guess + 0.015])
    else:
        guess = np.asarray(previous_guess, dtype=float).copy()

    # The original IK routine may stop at its own (relatively loose) tolerance.
    # Calling it again from the latest result allows tighter post-validation.
    for _ in range(3):
        angles = np.asarray(ik.calculate_inverse_kinematics(target, guess), dtype=float)
        if angles.shape != (3,) or not np.all(np.isfinite(angles)):
            raise ValueError(f"Invalid IK solution for X={x:.4f}: {angles}")
        reached_xyz = fk.fk_foot(angles)[:3, 3]
        error = float(np.linalg.norm(reached_xyz - target))
        if error <= MAX_IK_ERROR_M:
            break
        guess = angles

    if error > MAX_IK_ERROR_M:
        raise ValueError(f"IK error {error:.4f} m at X={x:.4f} exceeds 2 mm")
    if np.any(np.abs(angles) > SIM_ANGLE_LIMIT):
        raise ValueError(f"IK angles {angles} exceed the SIM preview angle check")
    return target, angles, error


def build_x_trajectory():
    """Precompute a safe-to-preview sequence from retracted to extended."""
    trajectory = []
    guess = None
    for x in np.linspace(RETRACTED_X, EXTENDED_X, WAYPOINT_COUNT):
        target, angles, error = solve_ik_at_x(x, guess)
        trajectory.append((target, angles, error))
        guess = angles
    return trajectory
