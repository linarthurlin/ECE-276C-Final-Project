"""Shared bounded live history policy for raw, KF and fixed-lag RTS arms."""

from dataclasses import dataclass, replace
from math import hypot, isfinite
from typing import Mapping

import numpy as np

from leader_following.control.baseline import HistoryConfig, _project
from leader_following.control.path_distance import advance_station
from leader_following.control.history_commitment import (
    CommittedPoint,
    HistoryCommitment,
    ProtectedHistoryPath,
)
from leader_following.estimation.history_smoothing import CVHistorySmoother
from leader_following.estimation.object_state import ObjectEstimate
from leader_following.runtime import EgoTelemetry


@dataclass(frozen=True, slots=True)
class HistoryReadiness:
    ready: bool
    reason: str
    guard_parameter: float | None
    association_distance_m: float | None
    distinct_points: int
    latest_status: str


@dataclass(frozen=True, slots=True)
class HistoryDiagnostics:
    nominal_lag_s: float
    effective_lag_s: float | None
    strict_commits: int
    guard_commits: int
    capacity_commits: int
    committed_points: tuple[CommittedPoint, ...]
    reference_revision_m: float
    invalid_reason: str
    association_distance_m: float | None
    guard_parameter: float | None
    distinct_points: int
    latest_status: str
    predictor: dict | None = None


class LiveHistoryAdapter:
    """Refine observed history, commit it once, and protect supported geometry.

    The adapter consumes the shared object estimate and ego telemetry only.
    Simulator actors, labels and routes are intentionally absent from its API.
    """

    _STRATEGIES = {"raw_matched", "classical_kf", "classical_rts", "rtsnet_history"}

    def __init__(
        self,
        strategy: str,
        config: Mapping,
        *,
        history_config: HistoryConfig,
        preview_time_s: float,
        projection_radius_m: float,
        backward_retention_m: float = 50.0,
        smoother=None,
    ):
        if strategy == "rtsnet_ltv_mpc":
            strategy = "rtsnet_history"
        if strategy not in self._STRATEGIES:
            raise ValueError(f"Unknown live history strategy {strategy!r}")
        if strategy == "rtsnet_history" and smoother is None:
            raise ValueError("RTSNet history requires a qualified smoother")
        self._custom_smoother = smoother
        settings = config["history"]
        estimation = config["estimation"]
        self.strategy = strategy
        self.max_samples = self._positive_int(settings, "max_samples")
        self.max_path_samples = self._positive_int(settings, "max_path_samples")
        self.max_segments = self._positive_int(settings, "max_segments")
        self.min_seal_advance_m = settings.get("min_seal_advance_m", 0.0)
        if (
            isinstance(self.min_seal_advance_m, bool)
            or not isfinite(self.min_seal_advance_m)
            or self.min_seal_advance_m < 0
        ):
            raise ValueError("history.min_seal_advance_m must be finite and nonnegative")
        self.min_seal_knots = settings.get("min_seal_knots", 4)
        if type(self.min_seal_knots) is not int or self.min_seal_knots < 4:
            raise ValueError("history.min_seal_knots must be an integer of at least four")
        self.association_distance_m = self._positive(settings, "association_distance_m")
        self.minimum_distinct_points = self._positive_int(
            settings, "minimum_distinct_points"
        )
        self.acquisition_timeout_s = self._positive(settings, "acquisition_timeout_s")
        if not isfinite(preview_time_s) or preview_time_s < 0:
            raise ValueError("Preview time must be finite and nonnegative")
        if not isfinite(projection_radius_m) or projection_radius_m <= 0:
            raise ValueError("Projection radius must be finite and positive")
        if not isfinite(backward_retention_m) or backward_retention_m <= 0:
            raise ValueError("Backward retention must be finite and positive")
        self.preview_time_s = preview_time_s
        self.projection_radius_m = projection_radius_m
        self.backward_retention_m = max(backward_retention_m, projection_radius_m)
        self.nominal_lag_s = (
            0.0
            if strategy == "classical_kf"
            else self._positive(settings, "lag_seconds")
        )
        self._estimation = estimation
        self.commitment = HistoryCommitment(self.nominal_lag_s)
        self.path = ProtectedHistoryPath(
            max_samples=self.max_path_samples,
            max_segments=self.max_segments,
            history_config=history_config,
        )
        self.reset()

    @staticmethod
    def _positive(settings, name):
        value = settings[name]
        if isinstance(value, bool) or not isfinite(value) or value <= 0:
            raise ValueError(f"history.{name} must be finite and positive")
        return float(value)

    @staticmethod
    def _positive_int(settings, name):
        value = settings[name]
        if type(value) is not int or value <= 0:
            raise ValueError(f"history.{name} must be a positive integer")
        return value

    def reset(self):
        self.smoother = self._custom_smoother or CVHistorySmoother(
            self.nominal_lag_s,
            self._estimation["acceleration_spectral_density"],
            (
                (self._estimation["measurement_variance_x"], 0.0),
                (0.0, self._estimation["measurement_variance_y"]),
            ),
            self._estimation["initial_velocity_variance"],
            self.max_samples,
        )
        if self._custom_smoother is not None:
            self.smoother.reset()
        self.commitment.reset()
        self.path.reset()
        self.segment = None
        self._segment_started_s = None
        self._unsupported_since_s = None
        self._latest_status = "no_observation"
        self._failed_reason = ""
        self._near_station = None
        self._raw_positions = {}
        self._observed_positions = {}
        self._mutable_positions = {}
        self._effective_lag_s = None
        self._last_emission: tuple[CommittedPoint, ...] = ()
        self._diagnostics = HistoryDiagnostics(
            self.nominal_lag_s,
            None,
            0,
            0,
            0,
            (),
            0.0,
            "",
            None,
            None,
            0,
            self._latest_status,
            dict(self.smoother.metadata) if hasattr(self.smoother, "metadata") else None,
        )
        self._readiness = HistoryReadiness(
            False, "no_observation", None, None, 0, self._latest_status
        )

    @property
    def commitment_watermark_s(self):
        return self.commitment._watermark

    @property
    def reference_segments(self):
        return self.path.segments

    @property
    def diagnostics(self):
        return self._diagnostics

    @property
    def readiness(self):
        return self._readiness

    def update(
        self, estimate: ObjectEstimate, ego: EgoTelemetry, *, dt: float
    ) -> HistoryReadiness:
        if not isfinite(dt) or dt <= 0:
            raise ValueError("History update interval must be finite and positive")
        raw = estimate.raw
        segment = (raw.odometry_epoch, raw.target_id, raw.acquisition_id)
        if segment != self.segment:
            self.commitment.reset()
            self.path.reset()
            self._segment_started_s = raw.timestamp_s
            self._unsupported_since_s = None
            self._near_station = None
            self._raw_positions.clear()
            self._observed_positions.clear()
            self._mutable_positions.clear()
            self._effective_lag_s = None
            self._failed_reason = ""
            self.segment = segment
        if raw.position_xy_m is not None:
            self._raw_positions[raw.timestamp_s] = raw.position_xy_m
            self._observed_positions[raw.timestamp_s] = raw.position_xy_m
            while len(self._observed_positions) > self.max_path_samples:
                del self._observed_positions[min(self._observed_positions)]

        retained = self.smoother.update(raw)
        all_estimates = (*self.smoother.released, *retained)
        candidate = self._apply_strategy(all_estimates)
        revision = self._revision_magnitude(candidate)
        try:
            self.path.revise(candidate)
        except ValueError as error:
            if "capacity exhausted" not in str(error):
                raise
            self._failed_reason = "history_capacity_exhausted"

        guard, distance, support_reason, projected_station = self._guard(
            estimate, ego, dt
        )
        guard_time = (
            self.path.coverage_timestamp(guard) if support_reason == "" else None
        )
        distinct = len(set(self._observed_positions.values()))
        supported = (
            not support_reason
            and guard_time is not None
            and distinct >= self.minimum_distinct_points
            and self._failed_reason == ""
        )
        observed_times = {
            row.timestamp_s for row in candidate if row.observation_backed
        }
        promotion = (
            guard_time
            if supported
            and guard_time in observed_times
            and (
                self.commitment_watermark_s is None
                or guard_time > self.commitment_watermark_s
            )
            else None
        )
        emission = self.commitment.update(
            raw.timestamp_s,
            candidate,
            evicted=tuple(
                row
                for row in candidate
                if row.timestamp_s
                in {released.timestamp_s for released in self.smoother.released}
            ),
            promote_through=promotion,
        )
        try:
            self.path.revise(candidate, committed=emission.committed)
        except ValueError as error:
            if "capacity exhausted" not in str(error):
                raise
            self._failed_reason = "history_capacity_exhausted"
            supported = False

        if supported:
            self.path.prune_passed(
                projected_station, backward_retention_m=self.backward_retention_m
            )
            try:
                if self._should_seal(guard) and not self.path.freeze(guard):
                    supported = False
                    support_reason = "guard_not_freezable"
            except ValueError as error:
                if "capacity exhausted" not in str(error):
                    raise
                supported = False
                support_reason = self._failed_reason = "history_capacity_exhausted"
        if supported:
            self._near_station = projected_station

        self._last_emission = emission.committed
        if emission.committed:
            self._effective_lag_s = max(
                point.effective_lag_s for point in emission.committed
            )
        elif emission.watermark_s is not None:
            self._effective_lag_s = max(0.0, raw.timestamp_s - emission.watermark_s)
        retained_times = {row.timestamp_s for row in retained}
        self._raw_positions = {
            timestamp: position
            for timestamp, position in self._raw_positions.items()
            if timestamp in retained_times
        }
        self._mutable_positions = {
            row.timestamp_s: tuple(row.smoothed_state[:2]) for row in emission.mutable
        }

        latest_status = "valid_measurement" if estimate.valid else estimate.reason
        timeout_reached = False
        if supported:
            self._unsupported_since_s = None
        elif not self._failed_reason:
            if self._unsupported_since_s is None:
                self._unsupported_since_s = raw.timestamp_s
            timeout_reached = (
                raw.timestamp_s - self._unsupported_since_s
                >= self.acquisition_timeout_s
            )
        if self._failed_reason:
            latest_status = self._failed_reason
        elif not estimate.valid:
            support_reason = estimate.reason
        elif distinct < self.minimum_distinct_points:
            support_reason = "insufficient_distinct_points"
        elif support_reason:
            pass
        elif not supported:
            support_reason = "insufficient_observed_support"
        if timeout_reached:
            latest_status = "acquisition_timeout"
            support_reason = "acquisition_timeout"
        ready = bool(estimate.valid and supported and not self._failed_reason)
        reason = "" if ready else (support_reason or latest_status)
        self._latest_status = "ready" if ready else latest_status
        committed = emission.committed
        self._diagnostics = HistoryDiagnostics(
            self.nominal_lag_s,
            self._effective_lag_s,
            sum(point.provenance == "strict_lag" for point in committed),
            sum(point.provenance == "short_lag_guard" for point in committed),
            sum(point.provenance == "short_lag_capacity" for point in committed),
            committed,
            revision,
            reason,
            distance,
            guard,
            distinct,
            self._latest_status,
            dict(self.smoother.metadata) if hasattr(self.smoother, "metadata") else None,
        )
        self._readiness = HistoryReadiness(
            ready, reason, guard, distance, distinct, self._latest_status
        )
        return self._readiness

    def _should_seal(self, guard):
        # Zero preserves the historical per-tick policy for isolated callers.
        # Commitment still runs every tick; only polynomial publication waits.
        if self.min_seal_advance_m == 0.0:
            return True
        if len(self.path._points) >= self.path.max_samples - 16:
            return True
        start = 0.0 if self.path.anchor is None else self.path.anchor.station_m
        if guard - start < self.min_seal_advance_m:
            return False
        points = np.asarray(self.path.reduced_points)
        knots = start + np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        ]
        return np.count_nonzero(knots <= guard) >= self.min_seal_knots

    def _apply_strategy(self, estimates):
        if self.strategy in ("classical_rts", "rtsnet_history"):
            return tuple(estimates)
        if self.strategy == "classical_kf":
            return tuple(
                replace(row, smoothed_state=row.filtered_state) for row in estimates
            )
        result = []
        for row in estimates:
            position = self._raw_positions.get(row.timestamp_s)
            state = row.smoothed_state
            if row.observation_backed:
                if position is None:
                    raise ValueError("Raw matched history lost an observed position")
                state = (*position, *row.filtered_state[2:])
            result.append(replace(row, smoothed_state=state))
        return tuple(result)

    def _revision_magnitude(self, estimates):
        shared = (
            row
            for row in estimates
            if row.observation_backed and row.timestamp_s in self._mutable_positions
        )
        return max(
            (
                hypot(
                    row.smoothed_state[0] - self._mutable_positions[row.timestamp_s][0],
                    row.smoothed_state[1] - self._mutable_positions[row.timestamp_s][1],
                )
                for row in shared
            ),
            default=0.0,
        )

    def _guard(self, estimate, ego, dt):
        if not estimate.valid:
            return None, None, estimate.reason or "invalid_measurement", None
        segments = self.path.segments
        if not segments:
            return None, None, "insufficient_path_geometry", None
        position = estimate.ego_odometry[:2]
        try:
            station, segment = _project(
                segments,
                np.asarray(position, dtype=float),
                self._near_station,
                self.projection_radius_m,
                physical_station_metric=True,
                minimum_station=self._near_station,
            )
        except AssertionError:
            return None, None, "association_projection_failed", None
        distance = hypot(*(segment.sample(station) - position))
        if distance > self.association_distance_m:
            return None, distance, "association_distance_exceeded", station
        guard = advance_station(segments, station, ego.follower_speed_mps * (self.preview_time_s + dt))
        if guard is None:
            return None, distance, "guard_exceeds_observed_path", station
        return guard, distance, "", station
