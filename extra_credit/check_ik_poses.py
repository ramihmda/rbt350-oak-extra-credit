"""Verify the Cartesian X-axis trajectory with HO3 FK/IK (no motors)."""

import numpy as np

from extra_credit.x_axis_poses import build_x_trajectory


def main():
    np.set_printoptions(precision=5, suppress=True)
    path = build_x_trajectory()
    for label, (target, angles, error) in (
        ('RETRACTED', path[0]),
        ('EXTENDED', path[-1]),
    ):
        print(f'{label}:')
        print(f'  Target XYZ (m):   {target}')
        print(f'  HO3 IK angles:    {angles}')
        print(f'  FK error (m):     {error:.6f}')
    x_values = np.array([point[0][0] for point in path])
    y_values = np.array([point[0][1] for point in path])
    z_values = np.array([point[0][2] for point in path])
    errors = np.array([point[2] for point in path])
    print(f'Waypoints:         {len(path)}')
    print(f'X travel:          {x_values[-1] - x_values[0]:.4f} m')
    print(f'Y target variation:{np.ptp(y_values):.6f} m')
    print(f'Z target variation:{np.ptp(z_values):.6f} m')
    print(f'Max FK error:       {max(errors):.6f} m')
    print('Simulation targets only. No motors commanded.')


if __name__ == '__main__':
    main()
