# RBT 350 Extra Credit — OAK-D W Obstacle Avoidance

**Team:** Rami Hamada, Ian Clark, Matthew Builes

## Goal

Use an OAK-D W stereo depth camera to make our three-joint robot leg respond to an approaching obstacle **without manually controlling the joints or end-effector**. The camera measures the distance to surfaces in a selected part of its view. When an obstacle comes close, the leg should retract; when the obstacle moves away, it should extend again.

We're keeping the first version simple: two predefined, reachable foot positions selected automatically from the depth measurements. The project builds on our forward kinematics (FK), inverse kinematics (IK), and Dynamixel interface from Hands-On 3.

## How it works

1. The OAK-D W supplies stereo depth frames (millimeters).
2. The program converts depth to meters and examines the central part of the image (35–65% of image width and 25–75% of height).
3. Invalid depths are filtered out. The distance estimate is the 10th percentile of valid values in that region, provided at least 20 pixels are valid.
4. A confirmed distance **below 0.80 m** selects `RETRACTED`; **above 1.00 m** selects `EXTENDED`. Between these thresholds, the previous state is kept. State changes require five consecutive qualifying frames.
5. The selected target foot XYZ position is passed to our HO3 IK solver to calculate the joint angles.
6. For now, those angles are sent **only to PyBullet**, not the physical robot.

**Important:** The current camera software detects a nearby *surface*, not a particular person, hand, or robot. Distances are measured **from the camera**, not directly from the robot's foot. For the physical demo, the camera needs a stable mount and a documented position/orientation relative to the robot so the sensing area and chosen thresholds correspond to the obstacle approach area.

## Project files

| File | Purpose |
| --- | --- |
| `extra_credit/oak_depth_test.py` | Runs the camera, displays a depth image, and reports `EXTENDED` / `RETRACTED` / `NO_DEPTH`. **No robot commands.** |
| `extra_credit/check_ik_poses.py` | Checks candidate foot targets with our FK and IK functions. **No robot commands.** |
| `extra_credit/oak_sim_demo.py` | Connects camera detection to **PyBullet only** and attempts to move the simulated leg. **No physical motor commands.** |
| `reacher/forward_kinematics.py` | HO3 forward kinematics. |
| `reacher/inverse_kinematics.py` | HO3 inverse kinematics. |
| `reacher/dynamixel_interface.py` | HO3 motor interface. **Not used by the extra-credit scripts yet.** |

## Setup (Ubuntu laptop)

Run these commands from the cloned repository's root directory:

```bash
python3 -m venv .venv-extra
source .venv-extra/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install 'depthai>=3,<4' 'opencv-python==4.10.0.84'
```

Check that the connected OAK-D W is visible:

```bash
lsusb | grep -Ei '03e7|luxonis|movidius'
python -c 'import depthai as dai; print(dai.__version__); print(dai.Device.getAllAvailableDevices())'
```

On the Ubuntu laptop used for initial testing, the camera was visible over USB but initially blocked by device permissions. If the device list is empty and DepthAI prints an **insufficient permissions / udev** warning, the following rule fixed it on that machine:

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Unplug and reconnect the camera, then check the device list again. This example rule grants broad local access to matching USB devices; use it only on a development machine where that is acceptable.

## Run the tests

Always activate the environment and run from the **repository root**:

```bash
source .venv-extra/bin/activate
```

**1. Camera-only test** (safe without the robot):

```bash
python -m extra_credit.oak_depth_test
```

Move a textured object toward and away from the center rectangle. Confirm that the printed state changes to `RETRACTED` when close and `EXTENDED` when far. Press `s` to save a depth screenshot or `q` to quit.

**2. FK/IK pose test** (safe without the robot):

```bash
python -m extra_credit.check_ik_poses
```

**3. Camera-controlled PyBullet demo** (simulation only):

```bash
python -m extra_credit.oak_sim_demo
```

This should open the depth view and the simulated robot. Move an object toward/away from the camera. Inspect both the printed `SIM COMMAND` messages and the simulated robot's **actual** movement. If the script prints commands but the leg doesn't move, that test **has not passed**. Use the revised version of `oak_sim_demo.py` that explicitly calls `p.stepSimulation()`, and verify that `SIM STATUS` reports changing joint angles.

## Results confirmed so far

- **OAK-D W access:** working on the initial Ubuntu laptop after fixing the USB permission rule.
- **Live depth + state switching:** working. Example observations included ~0.46 m (`RETRACTED`) and ~2.3 m (`EXTENDED`).
- **FK/IK calculations:** both candidate poses passed a numerical check with position errors around 0.01 mm.
- **Camera-to-PyBullet commands:** `SIM COMMAND` messages changed correctly as obstacles moved.
- **Visible PyBullet motion:** **not yet confirmed**. The first script printed commands but the robot did not visibly move. A revised script with explicit simulation steps is available; it still needs verification on the laptop.
- **Physical robot control:** **not implemented or tested** in the extra-credit scripts.

### Candidate simulation poses (not physical safety approvals)

| State | [hip, shoulder, elbow] radians | FK target XYZ (m) |
| --- | --- | --- |
| Extended | `[0.0, 0.3, -0.4]` | `[0.01657, -0.03350, 0.22488]` |
| Retracted | `[0.0, 0.9, -1.2]` | `[0.03992, -0.03350, 0.18635]` |

The end-effector targets are about **4.5 cm** apart. These joint configurations were validated mathematically, **not against the physical Dynamixel motors' limits or mechanical clearance**.

## Remaining work

1. Confirm the revised PyBullet demo **visibly moves** the leg and that measured simulator joint angles follow the requested state.
2. Decide the final stationary camera mount and document its position/orientation relative to the robot. Explain the monitored region and how the measured camera distance maps to the obstacle approach area.
3. Confirm the real robot's home pose, joint limits, shoulder sign convention, and clearances. Check both target poses in the simulator first.
4. Add a **separate, guarded motor-control integration** with bounded positions and motion speed, and safe behavior when depth is invalid or the camera disconnects. Never bypass the existing motion-safety checks.
5. Test the physical leg with obstacles at multiple distances; record the actual response and note any limitations.
6. Save screenshots and a video of the working setup. Write the report covering sensor integration, frames/transformations, FK/IK, method, results, and troubleshooting.

## Working together

- Work on separate Git branches and open pull requests for changes to `main`.
- Don't commit `.venv/`, `.venv-extra/`, `__pycache__/`, generated screenshots, or large capture files unless they are needed as final evidence.
- Keep the repository private and follow the course's collaboration and code-reuse rules.
- **Do not test real-motor commands** until the team has checked joint limits, motion direction, mechanical clearance, and emergency stop/disconnect behavior.

Suggested team split: one person validates the PyBullet motion; one handles the camera mounting/coordinate-frame measurements; one prepares the test plan, results, and report. Coordinate before any physical motor testing.
