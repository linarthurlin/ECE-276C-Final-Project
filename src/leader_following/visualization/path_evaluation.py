"""Observer-only actor-origin distance to the leader's already travelled path.

This metric is neither route offset nor a controller cross-track residual.
Association starts on the first observed segment and then searches forward by
the measured ego displacement, avoiding jumps to nearby later route branches.
Unsupported endpoints remain unavailable; no tangent extension is evaluated.
"""

import math

import numpy as np


class LeaderHistoryProjection:
    def __init__(self):
        self.points = []
        self.stations = []
        self.previous_station = None
        self.previous_ego = None
        self.initial_travel = 0.0

    def update(self, leader_xy, ego_xy):
        if leader_xy is None or not all(math.isfinite(v) for v in leader_xy):
            # Missing truth is a break, never an observed straight connector.
            self.__init__()
            return None
        leader = np.asarray(leader_xy, dtype=float)
        if not self.points:
            self.points.append(leader)
            self.stations.append(0.0)
        else:
            length = float(np.linalg.norm(leader - self.points[-1]))
            if length > 1e-6:
                self.points.append(leader)
                self.stations.append(self.stations[-1] + length)
        if ego_xy is None or not all(math.isfinite(v) for v in ego_xy):
            return None
        ego = np.asarray(ego_xy, dtype=float)
        displacement = (float(np.linalg.norm(ego - self.previous_ego))
                        if self.previous_ego is not None else 0.0)
        self.previous_ego = ego
        self.initial_travel += displacement
        if len(self.points) < 2:
            return None
        lower = self.previous_station if self.previous_station is not None else 0.0
        # Initial support is acquired at the first observed leader segment.
        upper = (lower + max(1.0, 2.0 * displacement)
                 if self.previous_station is not None else self.stations[1] + self.initial_travel)
        upper = min(upper, self.stations[-1])
        points = np.asarray(self.points)
        starts = np.asarray(self.stations[:-1])
        stops = np.asarray(self.stations[1:])
        valid = (stops >= lower) & (starts <= upper)
        vectors = np.diff(points, axis=0)[valid]
        lengths = (stops - starts)[valid]
        units = vectors / lengths[:, None]
        offsets = ego - points[:-1][valid]
        along = np.sum(offsets * units, axis=1)
        projected = np.clip(along, np.maximum(0.0, lower - starts[valid]),
                            np.minimum(lengths, upper - starts[valid]))
        distances = np.linalg.norm(offsets - projected[:, None] * units, axis=1)
        best = int(np.argmin(distances))
        station = float(starts[valid][best] + projected[best])
        # Reject endpoint extrapolation and a search-window exhaustion.
        if ((station <= 1e-8 and along[best] < 0.0)
                or (station >= self.stations[-1] - 1e-8 and along[best] > lengths[best])
                or (station >= upper - 1e-8 and upper < self.stations[-1]
                    and along[best] > projected[best] + 1e-8)):
            return None
        self.previous_station = station
        return float(distances[best])
