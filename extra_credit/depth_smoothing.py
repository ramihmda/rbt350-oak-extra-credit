"""Small temporal filter for one stereo-depth ROI reading per frame.

The spatial cluster detector runs first. This filter averages the last ten valid depth frames
and smooths readings over time. The spatial cluster detector rejects isolated spikes. It never invents a reading when depth
is invalid: the downstream safety controller sees NaN and holds its last pose.
"""

import math
from collections import deque
from statistics import fmean


class TemporalDepthSmoother:
    def __init__(self, window_size=10, alpha=1.0, reset_after_missing=5):
        if window_size < 1 or not 0.0 < alpha <= 1.0:
            raise ValueError("Expected window_size>=1 and 0<alpha<=1")
        self.history = deque(maxlen=window_size)
        self.alpha = alpha
        self.reset_after_missing = reset_after_missing
        self.missing_frames = 0
        self.smoothed = None

    def update(self, depth_m):
        if not math.isfinite(depth_m):
            self.missing_frames += 1
            if self.missing_frames >= self.reset_after_missing:
                self.history.clear()
                self.smoothed = None
            return math.nan

        self.missing_frames = 0
        self.history.append(float(depth_m))
        if len(self.history) < self.history.maxlen:
            return math.nan  # Wait for ten valid frames before accepting a depth.
        average_depth = float(fmean(self.history))
        if self.smoothed is None:
            self.smoothed = average_depth
        else:
            self.smoothed = (self.alpha * average_depth
                             + (1.0 - self.alpha) * self.smoothed)
        return self.smoothed
