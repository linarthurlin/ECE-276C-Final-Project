"""Diagnostic-only observed history Oracle; never a runtime sensor source."""

from dataclasses import replace
from math import cos, sin, isfinite

from leader_following.control.live_history import LiveHistoryAdapter


class ObservedOracleHistory(LiveHistoryAdapter):
    """Replace measured historical XY only, retaining the shared estimated frame.

    The simulator boundary supplies a current ego-relative actor-origin label.
    Missing observations stay missing. Latest-state velocity and odometry are
    untouched; no future samples or global truth ego pose enter the controller.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._capture_label = None

    def set_capture_label(self, frame, timestamp_s, target_id, relative_xy):
        if len(relative_xy) != 2 or not all(isfinite(v) for v in relative_xy):
            raise ValueError("Oracle label must contain finite ego-relative XY")
        self._capture_label = (frame, timestamp_s, target_id, tuple(relative_xy))

    def update(self, estimate, ego, *, dt):
        label, self._capture_label = self._capture_label, None
        raw = estimate.raw
        if (
            label is None
            or label[0] != ego.frame
            or abs(label[1] - raw.timestamp_s) > 1e-8
            or label[2] != raw.target_id
        ):
            raise ValueError("Oracle requires an aligned current-frame target label")
        if estimate.valid and raw.position_xy_m is not None:
            x, y, yaw = estimate.ego_odometry
            dx, dy = label[3]
            position = (
                x + cos(yaw) * dx - sin(yaw) * dy,
                y + sin(yaw) * dx + cos(yaw) * dy,
            )
            estimate = replace(estimate, raw=replace(raw, position_xy_m=position))
        return super().update(estimate, ego, dt=dt)
