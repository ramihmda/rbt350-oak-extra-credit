"""OAK-D W obstacle sensor test for RBT350 extra credit.

Camera-only: this program NEVER sends commands to robot motors.
Uses DepthAI v3 and reuses the X500 project's ROI/percentile depth logic.
"""

import argparse
import math
from collections import deque
from datetime import datetime

import cv2
import depthai as dai
import numpy as np

from extra_credit.oak_zones import HAND_BOX, ROBOT_BOX, oriented_depth, crop_box, draw_boxes
from extra_credit.depth_smoothing import TemporalDepthSmoother


def region_distance(roi_m, minimum_depth_m=0.35, maximum_depth_m=3.0,
                    near_percentile=10.0):
    """Nearest robust distance in a depth region, or NaN if insufficient data."""
    valid = roi_m[
        np.isfinite(roi_m)
        & (roi_m > minimum_depth_m)
        & (roi_m < maximum_depth_m)
    ]
    if valid.size < 20:
        return math.nan
    return float(np.percentile(valid, near_percentile))


class ObstacleState:
    """Hysteresis + confirmation frames to prevent noisy toggling."""

    def __init__(self, retract_at=0.8, extend_at=1.0, confirm_frames=5):
        if extend_at <= retract_at:
            raise ValueError("extend_at must exceed retract_at")
        self.retract_at = retract_at
        self.extend_at = extend_at
        self.confirm_frames = confirm_frames
        self.state = "NO_DEPTH"
        self.near_count = 0
        self.far_count = 0
        self.missing_count = 0

    def update(self, distance_m):
        if not math.isfinite(distance_m):
            self.near_count = 0
            self.far_count = 0
            self.missing_count += 1
            if self.missing_count >= self.confirm_frames:
                self.state = "NO_DEPTH"
            return self.state

        self.missing_count = 0
        self.near_count = self.near_count + 1 if distance_m < self.retract_at else 0
        self.far_count = self.far_count + 1 if distance_m > self.extend_at else 0

        if self.near_count >= self.confirm_frames:
            self.state = "RETRACTED"
        elif self.far_count >= self.confirm_frames:
            self.state = "EXTENDED"
        return self.state


def closest_valid_depth(roi_m, minimum_depth_m=0.35, maximum_depth_m=3.0,
                        min_pixels=10, window_size=7, depth_band_m=0.05):
    """Nearest local cluster of >= min_pixels with similar depth, in meters.

    A cluster needs at least 10 pixels in one 7x7 neighborhood, with
    depths spanning no more than about 5 cm. Isolated nearer pixels
    are ignored instead of becoming the distance measurement.
    """
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd number")
    if min_pixels < 1 or min_pixels > window_size * window_size:
        raise ValueError("min_pixels must fit inside the local window")
    if depth_band_m <= 0:
        raise ValueError("depth_band_m must be positive")

    valid = (np.isfinite(roi_m)
             & (roi_m > minimum_depth_m)
             & (roi_m < maximum_depth_m))
    if np.count_nonzero(valid) < min_pixels:
        return math.nan

    # Search depth bands from nearest to farthest. The overlapping
    # half-width steps avoid splitting one surface between two bands.
    valid_depths = roi_m[valid]
    half_band = depth_band_m / 2.0
    first = math.floor(float(valid_depths.min()) / half_band)
    last = math.ceil(float(valid_depths.max()) / half_band)
    radius = window_size // 2

    for k in range(first, last + 1):
        center_m = k * half_band
        in_band = valid & (np.abs(roi_m - center_m) <= half_band)
        if np.count_nonzero(in_band) < min_pixels:
            continue

        # Count matching pixels in a small square around every pixel.
        counts = cv2.boxFilter(
            in_band.astype(np.uint8), cv2.CV_32S,
            (window_size, window_size), normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        _, count, _, (x, y) = cv2.minMaxLoc(counts)
        if count < min_pixels:
            continue

        # Use the median depth of the confirmed local group.
        y0, y1 = max(0, y - radius), min(roi_m.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(roi_m.shape[1], x + radius + 1)
        neighborhood = roi_m[y0:y1, x0:x1]
        matches = in_band[y0:y1, x0:x1]
        return float(np.median(neighborhood[matches]))

    return math.nan


class RelativeObstacleState:
    """Retract when the nearest hand depth is within tolerance of robot depth."""

    def __init__(self, tolerance_m=0.08, confirm_frames=5):
        if tolerance_m < 0:
            raise ValueError("tolerance_m must be nonnegative")
        self.tolerance_m = tolerance_m
        self.confirm_frames = confirm_frames
        self.state = "NO_DEPTH"
        self.match_count = 0
        self.clear_count = 0
        self.missing_count = 0

    def update(self, hand_depth_m, robot_depth_m):
        if not (math.isfinite(hand_depth_m) and math.isfinite(robot_depth_m)):
            self.match_count = 0
            self.clear_count = 0
            self.missing_count += 1
            if self.missing_count >= self.confirm_frames:
                self.state = "NO_DEPTH"
            return self.state

        self.missing_count = 0
        in_band = abs(hand_depth_m - robot_depth_m) <= self.tolerance_m
        self.match_count = self.match_count + 1 if in_band else 0
        self.clear_count = self.clear_count + 1 if not in_band else 0

        if self.match_count >= self.confirm_frames:
            self.state = "RETRACTED"
        elif self.clear_count >= self.confirm_frames:
            self.state = "EXTENDED"
        return self.state


def make_depth_pipeline():
    pipeline = dai.Pipeline()
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = pipeline.create(dai.node.StereoDepth)

    left.requestFullResolutionOutput().link(stereo.left)
    right.requestFullResolutionOutput().link(stereo.right)
    stereo.setRectification(True)
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(True)

    depth_queue = stereo.depth.createOutputQueue()
    return pipeline, depth_queue


def main():
    parser = argparse.ArgumentParser(description="OAK-D W camera-only depth obstacle test")
    parser.add_argument("--tolerance", type=float, default=0.15, help="allowed hand-to-robot depth difference, meters")
    parser.add_argument("--min-depth", type=float, default=0.35, help="minimum valid measured depth, meters")
    parser.add_argument("--max-depth", type=float, default=3.0, help="maximum valid measured depth, meters")
    args = parser.parse_args()

    state = RelativeObstacleState(tolerance_m=args.tolerance)
    hand_filter = TemporalDepthSmoother()
    robot_filter = TemporalDepthSmoother()
    pipeline, queue = make_depth_pipeline()
    print("Starting OAK-D W depth stream. This test DOES NOT move the robot.", flush=True)
    print(f"Retract when abs(hand_min - robot_min) <= {args.tolerance:.2f} m", flush=True)
    print("Place the robot in the blue box and the approach area in the green box. Press s to save or q to quit.", flush=True)

    last_state = None
    frames = 0
    with pipeline:
        pipeline.start()
        while pipeline.isRunning():
            msg = queue.get()
            depth_mm = msg.getFrame()
            if depth_mm is None or depth_mm.ndim != 2:
                continue
            depth_m = oriented_depth(depth_mm)
            raw_hand_depth = closest_valid_depth(crop_box(depth_m, HAND_BOX), args.min_depth, args.max_depth)
            raw_robot_depth = closest_valid_depth(crop_box(depth_m, ROBOT_BOX), args.min_depth, args.max_depth)
            hand_depth = hand_filter.update(raw_hand_depth)
            robot_depth = robot_filter.update(raw_robot_depth)
            current = state.update(hand_depth, robot_depth)
            frames += 1

            if current != last_state or frames % 30 == 0:
                hand_str = f"{hand_depth:.3f} m" if math.isfinite(hand_depth) else "NO_DEPTH"
                robot_str = f"{robot_depth:.3f} m" if math.isfinite(robot_depth) else "NO_DEPTH"
                print(f"hand={hand_str}  robot={robot_str}  state={current}", flush=True)
                last_state = current

            # Visualize depth using a fixed color scale (not physical RGB).
            scaled = np.clip((depth_m - args.min_depth) / (args.max_depth - args.min_depth), 0, 1)
            gray = (255.0 * (1.0 - scaled)).astype(np.uint8)
            display = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
            invalid = (~np.isfinite(depth_m)) | (depth_m < args.min_depth) | (depth_m > args.max_depth)
            display[invalid] = (0, 0, 0)
            draw_boxes(display)
            hand_text = f"{hand_depth:.3f} m" if math.isfinite(hand_depth) else "NO_DEPTH"
            robot_text = f"{robot_depth:.3f} m" if math.isfinite(robot_depth) else "NO_DEPTH"
            cv2.putText(display, f"Hand nearest: {hand_text}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(display, f"Robot nearest: {robot_text}", (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(display, f"State: {current}", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("RBT350 OAK-D W Obstacle Test", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                name = f"depth_obstacle_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(name, display)
                print(f"Saved {name}")
            if key in (ord('q'), 27):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
