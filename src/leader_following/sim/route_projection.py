"""Observer-only distance from the planned centerline at nondecreasing arclength."""

import numpy as np


class RouteProjection:
    def __init__(self, route):
        points = np.asarray(route, dtype=float)
        if points.ndim != 2 or points.shape[1] < 2 or points.shape[0] < 2:
            raise ValueError("A route requires at least two XY or XYZ points")
        points = points[:, :2]
        directions = np.diff(points, axis=0)
        lengths = np.linalg.norm(directions, axis=1)
        keep = lengths > 0
        self.starts = points[:-1][keep]
        self.lengths = lengths[keep]
        self.units = directions[keep] / self.lengths[:, None]
        self.arclengths = np.r_[0.0, np.cumsum(self.lengths)]
        self.length_m = float(self.arclengths[-1])
        self.previous = 0.0

    def distance(self, xy, *, maximum_advance_m=None):
        point = np.asarray(xy, dtype=float)
        if point.shape != (2,) or not len(self.lengths) or not np.all(np.isfinite(point)):
            return None
        valid = self.arclengths[1:] >= self.previous
        high = self.length_m if maximum_advance_m is None else min(
            self.length_m, self.previous + maximum_advance_m
        )
        valid &= self.arclengths[:-1] <= high
        offsets = point - self.starts[valid]
        starts = self.arclengths[:-1][valid]
        lower = np.maximum(self.previous - starts, 0)
        projection = np.clip(
            np.sum(offsets * self.units[valid], axis=1), lower,
            np.minimum(self.lengths[valid], high - starts)
        )
        distances = np.linalg.norm(
            offsets - projection[:, None] * self.units[valid], axis=1
        )
        best = np.argmin(distances)
        self.previous = min(self.arclengths[-1], starts[best] + projection[best])
        return float(distances[best])
