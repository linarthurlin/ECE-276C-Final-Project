"""Observation-backed, exactly-once history commitment, without simulator inputs."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from leader_following.control.baseline import (
    HistoryConfig,
    MeasuredHistory,
    SplineSegment,
)

from leader_following.estimation.history_smoothing import HistoryEstimate
from leader_following.control.path_distance import advance_station


@dataclass(frozen=True, slots=True)
class CommittedPoint:
    timestamp_s: float
    position_xy_m: tuple[float, float]
    provenance: str
    effective_lag_s: float
    segment: tuple


@dataclass(frozen=True, slots=True)
class CommitmentUpdate:
    committed: tuple[CommittedPoint, ...]
    mutable: tuple[HistoryEstimate, ...]
    strict: HistoryEstimate | None
    watermark_s: float | None


class HistoryCommitment:
    """Emit observed points once; retain only scalar state between decisions.

    Supply the smoother's released and retained estimates together. Early
    capacity eviction promotes the released point with explicit short-lag
    provenance. A guard promotion must name an available measured timestamp;
    predicted-only states never add path support. Revisions behind a watermark
    are ignored, including estimates from later overlapping windows.
    """

    def __init__(self, lag_seconds: float):
        if not isfinite(lag_seconds) or lag_seconds < 0:
            raise ValueError("Commitment lag must be finite and nonnegative")
        self.lag_seconds = lag_seconds
        self.reset()

    def reset(self):
        self._segment = None
        self._decision = None
        self._watermark = None
        self._strict = None

    def update(self, decision_time, estimates, *, evicted=(), promote_through=None):
        estimates, evicted = tuple(estimates), tuple(evicted)
        if not isfinite(decision_time):
            raise ValueError("Decision time must be finite")
        segments = {
            (p.odometry_epoch, p.target_id, p.acquisition_id) for p in estimates
        }
        if len(segments) > 1:
            raise ValueError("History must belong to one segment")
        segment = next(iter(segments), self._segment)
        decision = None if segment != self._segment else self._decision
        watermark = None if segment != self._segment else self._watermark
        if decision is not None and decision_time <= decision:
            raise ValueError("Decision timestamps must increase within a segment")
        times = [p.timestamp_s for p in estimates]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("History timestamps must increase")
        if any(
            not isfinite(p.timestamp_s)
            or p.timestamp_s > decision_time
            or len(p.smoothed_state) != 4
            or not all(isfinite(v) for v in p.smoothed_state)
            for p in estimates
        ):
            raise ValueError("History must be finite and available by the decision")
        by_time = {p.timestamp_s: p for p in estimates}
        if any(by_time.get(p.timestamp_s) != p for p in evicted):
            raise ValueError("Evicted estimates must be present in history")
        observed = tuple(p for p in estimates if p.observation_backed)
        if promote_through is not None and promote_through not in {
            p.timestamp_s for p in observed
        }:
            raise ValueError("Guard promotion must name an available observed point")
        cutoff = decision_time - self.lag_seconds
        strict = None if segment != self._segment else self._strict
        candidate = next(
            (p for p in reversed(observed) if p.timestamp_s <= cutoff), None
        )
        if candidate is not None and (
            strict is None or candidate.timestamp_s > strict.timestamp_s
        ):
            strict = candidate
        early = {p.timestamp_s for p in evicted if p.observation_backed}
        # An early eviction may be after an already-eligible point. Preserve a
        # contiguous observed timestamp prefix through every promotion boundary.
        promote_boundary = max(
            early | ({promote_through} if promote_through is not None else set()),
            default=None,
        )
        committed = []
        for p in observed:
            if watermark is not None and p.timestamp_s <= watermark:
                continue
            if p.timestamp_s <= cutoff:
                provenance = "strict_lag"
            elif promote_boundary is not None and p.timestamp_s <= promote_boundary:
                provenance = (
                    "short_lag_capacity"
                    if any(t >= p.timestamp_s for t in early)
                    else "short_lag_guard"
                )
            else:
                continue
            committed.append(
                CommittedPoint(
                    p.timestamp_s,
                    tuple(p.smoothed_state[:2]),
                    provenance,
                    decision_time - p.timestamp_s,
                    segment,
                )
            )
        if committed:
            watermark = committed[-1].timestamp_s
        mutable = tuple(
            p for p in observed if watermark is None or p.timestamp_s > watermark
        )
        # Publish state only after every boundary validation succeeds.
        self._segment, self._decision, self._watermark = (
            segment,
            decision_time,
            watermark,
        )
        self._strict = strict
        return CommitmentUpdate(tuple(committed), mutable, strict, watermark)


@dataclass(frozen=True, slots=True)
class GuardAnchor:
    station_m: float
    position_xy_m: tuple[float, float]
    observed_through_s: float
    provenance: str = "derived_guard_anchor"


class ProtectedHistoryPath:
    """Refit a measured suffix while keeping published polynomial domains fixed.

    This is an opt-in reference builder, not A's compatibility path. Timestamp
    records remain separate from triangle-reduced geometry. The guard anchor
    is derived geometry, never an additional observed point. Capacity failures
    are explicit; the caller must brake or prune safely, never overwrite a
    published segment. Live handoff/association policy is a separate gate.
    """

    def __init__(self, *, max_samples, max_segments, history_config=None):
        if (
            type(max_samples) is not int
            or max_samples < 2
            or type(max_segments) is not int
            or max_segments < 1
        ):
            raise ValueError("Invalid protected path capacity")
        self.max_samples, self.max_segments = max_samples, max_segments
        self.history_config = history_config or HistoryConfig()
        self.reset()

    def reset(self):
        self._segment = None
        self._points = {}
        self._fixed = {}
        self._published = ()
        self._prune_station = None
        self.anchor = None

    @property
    def published(self):
        return self._published

    @property
    def raw_timestamps(self):
        return tuple(sorted(self._points))

    def revise(self, estimates, *, committed=()):
        estimates, committed = tuple(estimates), tuple(committed)
        keys = {(p.odometry_epoch, p.target_id, p.acquisition_id) for p in estimates}
        if len(keys) > 1:
            raise ValueError("Path must belong to one segment")
        segment = next(iter(keys), self._segment)
        points = {} if segment != self._segment else self._points.copy()
        anchor = None if segment != self._segment else self.anchor
        fixed = {} if segment != self._segment else self._fixed.copy()
        for p in estimates:
            if not p.observation_backed or (
                anchor is not None and p.timestamp_s <= anchor.observed_through_s
            ):
                continue
            xy = tuple(p.smoothed_state[:2])
            if len(xy) != 2 or not all(isfinite(v) for v in (*xy, p.timestamp_s)):
                raise ValueError("Path measurements must be finite")
            points[p.timestamp_s] = fixed.get(p.timestamp_s, xy)
        for p in committed:
            if p.segment != segment:
                raise ValueError("Committed point segment mismatch")
            if anchor is not None and p.timestamp_s <= anchor.observed_through_s:
                continue
            if p.timestamp_s not in points:
                raise ValueError("Committed point has no observed support")
            if p.timestamp_s in fixed and fixed[p.timestamp_s] != p.position_xy_m:
                raise ValueError("Committed measurements cannot change")
            fixed[p.timestamp_s] = points[p.timestamp_s] = p.position_xy_m
        if len(points) > self.max_samples:
            raise ValueError("Protected path sample capacity exhausted")
        if segment != self._segment:
            self.reset()
        self._segment, self._points, self._fixed = segment, points, fixed

    def _reduced_history(self):
        history = MeasuredHistory(self.history_config)
        positions = [self._points[t] for t in self.raw_timestamps]
        if self.anchor is not None:
            positions.insert(0, self.anchor.position_xy_m)
        for index, point in enumerate(positions):
            history.add(point, point_id=index)
        return history

    @property
    def reduced_points(self):
        return self._reduced_history().points

    @property
    def segments(self):
        points = self.reduced_points
        if len(points) < 2:
            return self._published
        start = 0.0 if self.anchor is None else self.anchor.station_m
        return (*self._published, SplineSegment.fit(points, start))

    def _raw_stations(self):
        positions = [self._points[t] for t in self.raw_timestamps]
        start = 0.0 if self.anchor is None else self.anchor.station_m
        if self.anchor is not None:
            positions.insert(0, self.anchor.position_xy_m)
        if not positions:
            return np.array([])
        # Interpolate original chord travel between retained point IDs onto
        # the reduced chord parameterization. Endpoints match the spline domain
        # exactly even when removed noisy samples added extra raw travel.
        raw_travel = np.r_[
            0.0,
            np.cumsum(
                np.linalg.norm(np.diff(positions, axis=0).reshape(-1, 2), axis=1)
            ),
        ]
        reduced = self._reduced_history()
        indices = list(reduced.point_ids)
        if len(indices) < 2:
            stations = np.full(len(positions), start)
        else:
            knots = (
                start
                + np.r_[
                    0.0,
                    np.cumsum(np.linalg.norm(np.diff(reduced.points, axis=0), axis=1)),
                ]
            )
            stations = np.interp(raw_travel, raw_travel[indices], knots)
        return stations if self.anchor is None else stations[1:]

    def coverage_timestamp(self, station):
        """First observed endpoint needed to cover a guard in chord station."""
        if not isfinite(station):
            raise ValueError("Coverage station must be finite")
        segments = self.segments
        if not segments or station < segments[0].start or station > segments[-1].stop:
            return None
        if self.anchor is not None and station <= self.anchor.station_m:
            return self.anchor.observed_through_s
        return next(
            (
                t
                for t, s in zip(self.raw_timestamps, self._raw_stations(), strict=True)
                if s >= station
            ),
            None,
        )

    def freeze(self, guard_station):
        """Freeze only an observation-supported prefix; leave the suffix mutable."""
        if not isfinite(guard_station):
            raise ValueError("Guard station must be finite")
        segments = self.segments
        if (
            not segments
            or guard_station < segments[0].start
            or guard_station > segments[-1].stop
        ):
            return False
        if self.anchor is not None and guard_station <= self.anchor.station_m:
            return True
        tail = segments[-1]
        if not tail.start < guard_station <= tail.stop:
            return False
        if len(self._published) == self.max_segments:
            raise ValueError("Protected path segment capacity exhausted")
        times = self.raw_timestamps
        stations = self._raw_stations()
        behind = [
            t
            for t, station in zip(times, stations, strict=True)
            if station <= guard_station
        ]
        through = max(
            behind,
            default=None if self.anchor is None else self.anchor.observed_through_s,
        )
        # A guard cannot manufacture support before the first observed point.
        if through is None:
            return False
        prefix = tail.restrict(guard_station)
        point = tuple(float(v) for v in prefix.sample(guard_station))
        self._published = (*self._published, prefix)
        self.anchor = GuardAnchor(guard_station, point, through)
        self._points = {t: xy for t, xy in self._points.items() if t > through}
        self._fixed = {t: xy for t, xy in self._fixed.items() if t > through}
        return True

    def prune(self, before_station):
        """Caller supplies a station safely behind its full projection support."""
        self._published = tuple(p for p in self._published if p.stop >= before_station)

    def prune_passed(self, ego_station, *, backward_retention_m):
        """Retain physical support behind a known, nondecreasing ego station."""
        if not isfinite(backward_retention_m) or backward_retention_m <= 0:
            raise ValueError("Backward retention must be finite and positive")
        segments = self.segments
        if (
            ego_station is None or not isfinite(ego_station) or not segments
            or not segments[0].start <= ego_station <= segments[-1].stop
            or (self._prune_station is not None and ego_station < self._prune_station)
        ):
            return
        self._prune_station = ego_station
        before = advance_station(segments, ego_station, -backward_retention_m)
        if before is not None:
            self.prune(before)
