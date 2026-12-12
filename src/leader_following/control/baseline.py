"""Nestlinger baseline using forward/left odometry coordinates and SI units."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, sin, tan

import numpy as np
from numpy.linalg import lstsq
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
from scipy.linalg import expm, solve_discrete_are

from leader_following.control.path_distance import advance_station, path_distance, station_window, nearer_station, segment_bounds

Point = tuple[float, float]
Array = NDArray[np.float64]


@dataclass(frozen=True)
class HistoryConfig:
    max_points: int = 100
    area_threshold_m2: float = 1e-4
    stationary_distance_m: float = 1e-4
    prune_behind_m: float = 30.0

    def __post_init__(self) -> None:
        if self.max_points < 2:
            raise ValueError("History needs at least two measured points")
        if (
            not all(isfinite(value) for value in (
                self.area_threshold_m2, self.stationary_distance_m, self.prune_behind_m
            ))
            or self.area_threshold_m2 < 0.0
            or min(self.stationary_distance_m, self.prune_behind_m) <= 0.0
        ):
            raise ValueError("Invalid history distance or area")


@dataclass(frozen=True)
class PathConfig:
    points_per_segment: int = 12
    max_committed_segments: int = 32
    extension_m: float = 40.0
    station_search_m: float = 20.0
    backward_retention_m: float = 50.0

    def __post_init__(self) -> None:
        if self.points_per_segment < 4 or self.max_committed_segments < 1:
            raise ValueError("Invalid spline segment capacity")
        if not all(isfinite(value) and value > 0.0 for value in (
            self.extension_m, self.station_search_m, self.backward_retention_m
        )):
            raise ValueError("Path distances must be positive and finite")


@dataclass(frozen=True)
class LateralConfig:
    sample_time_s: float = 0.05
    preview_time_s: float = 0.3
    speed_grid_mps: tuple[float, ...] = (2.0, 4.0, 7.0, 10.0, 15.0, 22.0, 30.0)
    mass_kg: float = 1600.0
    yaw_inertia_kg_m2: float = 2700.0
    front_axle_m: float = 1.2
    rear_axle_m: float = 1.6
    front_cornering_stiffness_n_per_rad: float = 80_000.0
    rear_cornering_stiffness_n_per_rad: float = 80_000.0
    steering_time_constant_s: float = 0.15
    steering_max_rad: float = 0.5
    steering_rate_max_rad_s: float = 0.8
    state_weights: tuple[float, ...] = (0.2, 0.5, 3.0, 2.0, 0.4)
    steering_weight: float = 1.0

    def __post_init__(self) -> None:
        positive = (
            self.sample_time_s, self.preview_time_s, self.mass_kg, self.yaw_inertia_kg_m2,
            self.front_axle_m, self.rear_axle_m, self.front_cornering_stiffness_n_per_rad,
            self.rear_cornering_stiffness_n_per_rad, self.steering_time_constant_s,
            self.steering_max_rad, self.steering_rate_max_rad_s, self.steering_weight,
            *self.speed_grid_mps,
        )
        if not all(isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("Lateral model parameters and bounds must be positive and finite")
        if self.steering_max_rad >= np.pi / 2:
            raise ValueError("Road-wheel angle bound must be below pi/2")
        if not self.speed_grid_mps or any(
            low >= high for low, high in zip(self.speed_grid_mps, self.speed_grid_mps[1:])
        ):
            raise ValueError("LQR speeds must be strictly increasing")
        if (
            len(self.state_weights) != 5
            or not self.state_weights[2] > 0
            or not all(isfinite(weight) and weight >= 0 for weight in self.state_weights)
        ):
            raise ValueError("LQR needs five nonnegative weights and positive lateral-error weight")


@dataclass(frozen=True)
class LongitudinalConfig:
    min_gap_m: float = 5.0
    headway_s: float = 2.0
    gap_gain: float = 0.5
    speed_gain: float = 0.8
    acceleration_kp: float = 0.25
    acceleration_ki: float = 0.35
    acceleration_min_mps2: float = -5.0
    acceleration_max_mps2: float = 2.5

    def __post_init__(self) -> None:
        positive = (self.min_gap_m, self.headway_s, self.gap_gain, self.speed_gain)
        if not all(isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("Gap and speed controller parameters must be positive and finite")
        if not all(isfinite(value) and value >= 0.0 for value in (
            self.acceleration_kp, self.acceleration_ki
        )):
            raise ValueError("PI gains must be nonnegative and finite")
        if (
            not isfinite(self.acceleration_min_mps2)
            or not isfinite(self.acceleration_max_mps2)
            or not self.acceleration_min_mps2 < 0.0 < self.acceleration_max_mps2
        ):
            raise ValueError("Acceleration limits must be finite and span zero")


@dataclass(frozen=True)
class BaselineConfig:
    history: HistoryConfig = HistoryConfig()
    path: PathConfig = PathConfig()
    lateral: LateralConfig = LateralConfig()
    longitudinal: LongitudinalConfig = LongitudinalConfig()
    ego_front_offset_m: float = 0.0
    leader_rear_offset_m: float = 0.0
    leader_bumper_path_tangent: bool = False

    def __post_init__(self) -> None:
        if not all(isfinite(value) and value >= 0.0 for value in (
            self.ego_front_offset_m, self.leader_rear_offset_m
        )):
            raise ValueError("Bumper offsets must be nonnegative and finite")


@dataclass(frozen=True)
class BaselineLongitudinal:
    along_path_gap_m: float
    target_gap_m: float
    leader_speed_mps: float
    leader_minus_ego_speed_mps: float
    desired_acceleration_mps2: float
    proportional_acceleration_mps2: float
    integral_acceleration_mps2: float



@dataclass(frozen=True)
class BaselineCommand:
    steering_rad: float
    acceleration_mps2: float
    longitudinal: BaselineLongitudinal | None = None

def triangle_area(first: Point, middle: Point, last: Point) -> float:
    dx, dy = middle[0] - first[0], middle[1] - first[1]
    ex, ey = last[0] - first[0], last[1] - first[1]
    return abs(dx * ey - dy * ex) / 2.0


class MeasuredHistory:
    """Retain the endpoints and the most significant interior measurements."""

    def __init__(self, config: HistoryConfig) -> None:
        self.config = config
        self._points: list[Point] = []
        self._point_ids: list[int | None] = []

    @property
    def points(self) -> tuple[Point, ...]:
        return tuple(self._points)

    @property
    def point_ids(self) -> tuple[int | None, ...]:
        return tuple(self._point_ids)

    def add(self, point: Point, *, point_id: int | None = None) -> bool:
        points = self._points
        if points and hypot(point[0] - points[-1][0], point[1] - points[-1][1]) <= (
            self.config.stationary_distance_m
        ):
            return False
        if len(points) >= 2 and triangle_area(*points[-2:], point) <= self.config.area_threshold_m2:
            if hypot(point[0] - points[-2][0], point[1] - points[-2][1]) > (
                self.config.stationary_distance_m
            ):
                points[-1] = point
                self._point_ids[-1] = point_id
                return True
        points.append(point)
        self._point_ids.append(point_id)
        if len(points) > self.config.max_points:
            smallest = min(
                range(1, len(points) - 1),
                key=lambda index: triangle_area(*points[index - 1:index + 2]),
            )
            del points[smallest]
            del self._point_ids[smallest]
        return True

    def _discard_prefix(self, count: int) -> None:
        del self._points[:count]
        del self._point_ids[:count]

    def prune(self, ego_position: Point, ego_yaw: float) -> float:
        """Remove the stale prefix and return how much chord station was discarded."""
        forward = np.array([cos(ego_yaw), sin(ego_yaw)])
        dropped = 0
        while dropped < len(self._points) - 2:
            behind = forward @ (np.asarray(self._points[dropped + 1]) - ego_position)
            if behind >= -self.config.prune_behind_m:
                break
            dropped += 1
        if not dropped:
            return 0.0
        removed_length = np.linalg.norm(
            np.diff(self._points[:dropped + 1], axis=0), axis=1
        ).sum()
        self._discard_prefix(dropped)
        return float(removed_length)


@dataclass(frozen=True)
class SplineSegment:
    start: float
    stop: float
    coefficients: Array
    parameter_stop: float | None = None

    @property
    def parameter_span(self) -> float:
        return (self.stop if self.parameter_stop is None else self.parameter_stop) - self.start

    def restrict(self, stop: float) -> SplineSegment:
        """Publish a prefix without changing its polynomial parameterization."""
        if not isfinite(stop) or not self.start < stop <= self.stop:
            raise ValueError("Restricted domain must lie within the spline")
        coefficients = self.coefficients.copy()
        coefficients.flags.writeable = False
        return SplineSegment(self.start, stop, coefficients, self.start + self.parameter_span)

    @classmethod
    def fit(cls, points: tuple[Point, ...], start: float) -> SplineSegment:
        positions = np.asarray(points, dtype=float)
        chords = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        station = np.r_[0.0, np.cumsum(chords)]
        span = float(station[-1])
        if span <= 0.0:
            raise ValueError("Spline needs distinct consecutive measurements")
        u = station / span
        origin = positions[0]
        chord = positions[-1] - origin
        coefficients = np.array([origin, chord, [0.0, 0.0], [0.0, 0.0]])
        if len(points) >= 4:
            # Both endpoints are fixed. The adjustment vanishes at u=0 and u=1.
            # Derivatives are free on either side of each committed junction (G0).
            residual = positions - origin - u[:, None] * chord
            basis = np.column_stack((u * (1.0 - u), u**2 * (1.0 - u)))
            first, second = lstsq(basis, residual, rcond=None)[0]
            coefficients[1] += first
            coefficients[2] = second - first
            coefficients[3] = -second
        return cls(start, start + span, coefficients)

    def sample(self, station: float) -> Array:
        u = (station - self.start) / self.parameter_span
        return np.polynomial.polynomial.polyval(u, self.coefficients)

    def tangent(self, station: float) -> Array:
        u = (station - self.start) / self.parameter_span
        _, first, second, third = self.coefficients
        derivative = first + u * (2.0 * second + 3.0 * third * u)
        length = float(np.linalg.norm(derivative))
        if length <= 1e-9:
            derivative = first + second + third
            length = float(np.linalg.norm(derivative))
        return derivative / length if length > 1e-9 else np.array([1.0, 0.0])

    def roots(self, coefficients: Array) -> list[float]:
        span = self.parameter_span
        return [
            self.start + span * float(root.real)
            for root in Polynomial(coefficients).roots()
            if abs(root.imag) <= 1e-8 and 0.0 <= root.real <= (self.stop - self.start) / span
        ]


class BaselinePath:
    """A growing measured tail and bounded, immutable fitted segments."""

    def __init__(self, history: HistoryConfig, path: PathConfig) -> None:
        self.history = MeasuredHistory(history)
        self.config = path
        self._committed: deque[SplineSegment] = deque()
        self._tail_start = 0.0
        self._initial_yaw: float | None = None
        self._prune_station: float | None = None

    def add(self, point: Point) -> None:
        at_capacity = len(self._committed) == self.config.max_committed_segments
        if at_capacity:
            previous_points = self.history._points.copy()
            previous_ids = self.history._point_ids.copy()
        if not self.history.add(point):
            return
        count = self.config.points_per_segment
        points = self.history.points
        # Leave the newest point mutable so straight-line compression never rewrites a knot.
        if len(points) > count:
            if at_capacity:
                self.history._points = previous_points
                self.history._point_ids = previous_ids
                raise ValueError("Baseline path segment capacity exhausted")
            segment = SplineSegment.fit(points[:count], self._tail_start)
            self._committed.append(segment)
            self._tail_start = segment.stop
            self.history._discard_prefix(count - 1)

    @property
    def segments(self) -> tuple[SplineSegment, ...]:
        points = self.history.points
        if len(points) < 2:
            return tuple(self._committed)
        return (*self._committed, SplineSegment.fit(points, self._tail_start))

    def prune(
        self, ego_position: Point, ego_yaw: float, ego_station: float | None, *,
        physical_station_metric=False, backward_retention_m: float | None = None,
    ) -> None:
        """Remove whole passed segments without refitting the surviving tail."""
        segments = self.segments
        if (
            ego_station is None or not isfinite(ego_station) or not segments
            or not segments[0].start <= ego_station <= segments[-1].stop
            or (self._prune_station is not None and ego_station < self._prune_station)
        ):
            return
        retention = (
            self.config.backward_retention_m
            if backward_retention_m is None else backward_retention_m
        )
        if not isfinite(retention) or retention <= 0:
            raise ValueError("Backward retention must be finite and positive")
        retention = max(retention, self.config.station_search_m)
        self._prune_station = ego_station
        # Fit stations are chord parameters, including for legacy projection.
        before = advance_station(segments, ego_station, -retention)
        if before is None:
            return
        while self._committed and (
            self._committed[0].stop < before
        ):
            self._committed.popleft()

    def geometry(self, leader_position: Point, leader_yaw: float, *, bootstrap_yaw: float | None = None) -> tuple[SplineSegment, ...]:
        if self._initial_yaw is None and self.history.points:
            self._initial_yaw = leader_yaw if bootstrap_yaw is None else bootstrap_yaw
        segments = self.segments
        extension = self.config.extension_m
        if not segments:
            anchor = np.asarray(
                self.history.points[0] if self.history.points else leader_position, dtype=float
            )
            yaw = self._initial_yaw if self._initial_yaw is not None else leader_yaw
            direction = np.array([cos(yaw), sin(yaw)])
            return (_tangent_segment(-extension, extension, anchor - extension * direction,
                                     direction),)
        first, last = segments[0], segments[-1]
        # Before the first measured station, heading at acquisition is the only
        # local directional evidence. A short noisy fit can point far off the lane.
        first_tangent = (
            np.array([cos(self._initial_yaw), sin(self._initial_yaw)])
            if first.start == 0.0 and self._initial_yaw is not None
            else first.tangent(first.start)
        )
        return (
            _tangent_segment(first.start - extension, first.start,
                             first.sample(first.start) - extension * first_tangent, first_tangent),
            *segments,
            _tangent_segment(last.stop, last.stop + extension,
                             last.sample(last.stop), last.tangent(last.stop)),
        )


def _tangent_segment(start: float, stop: float, origin: Array, direction: Array) -> SplineSegment:
    return SplineSegment(start, stop, np.array([
        origin, (stop - start) * direction, [0.0, 0.0], [0.0, 0.0]
    ]))


def _project(
    segments: tuple[SplineSegment, ...], point: Array, near: float | None, radius: float,
    *, physical_station_metric=False, minimum_station=None,
) -> tuple[float, SplineSegment]:
    low = segments[0].start if near is None else max(segments[0].start, near - radius)
    high = segments[-1].stop if near is None else min(segments[-1].stop, near + radius)
    if physical_station_metric:
        if near is not None:
            near = float(np.clip(near, segments[0].start, segments[-1].stop))
        low, high = station_window(segments, near, radius)
    if minimum_station is not None:
        low = max(low, minimum_station)
    if low > high:
        if minimum_station is not None:
            raise AssertionError("No supported forward projection domain")
        return _project(segments, point, None, radius, physical_station_metric=physical_station_metric)
    best: tuple[float, SplineSegment] | None = None
    best_score = (float("inf"), float("inf"))
    ordered = segments
    if physical_station_metric and near is not None:
        index = next((i for i, s in enumerate(segments) if s.start <= near <= s.stop), None)
        if index is not None:
            ordered = (segments[index], *segments[:index], *segments[index + 1:])
    for segment in ordered:
        start, stop = max(low, segment.start), min(high, segment.stop)
        if start > stop:
            continue
        if physical_station_metric:
            x0, y0, x1, y1 = segment_bounds(segment)
            lower_bound = max(x0 - point[0], 0., point[0] - x1)**2 + max(y0 - point[1], 0., point[1] - y1)**2
            if lower_bound > best_score[0] + 1e-12:
                continue
        relative = segment.coefficients.copy()
        relative[0] -= point
        derivative = np.arange(1, 4)[:, None] * relative[1:]
        x, y = relative.T
        dx, dy = derivative.T
        orthogonality = np.convolve(x, dx) + np.convolve(y, dy)
        for station in (start, stop, *segment.roots(orthogonality)):
            if start <= station <= stop:
                error = segment.sample(station) - point
                squared_error = float(error @ error)
                if squared_error > best_score[0]:
                    continue
                if physical_station_metric:
                    if squared_error < best_score[0] or best is None:
                        best_score = (squared_error, 0.0)
                        best = station, segment
                    elif near is not None and nearer_station(segments, near, station, best[0]):
                        best = station, segment
                    continue
                separation = abs(station - near) if near is not None else 0.0
                score = (squared_error, separation)
                if score < best_score:
                    best_score = score
                    best = station, segment
    assert best is not None
    return best


def _preview(
    segments: tuple[SplineSegment, ...],
    point: Array,
    forward: Array,
    near: float,
    radius: float,
    *, physical_station_metric=False,
) -> tuple[float, Array, Array]:
    candidates = []
    low, high = (station_window(segments, near, radius) if physical_station_metric
                 else (near - radius, near + radius))
    for segment in segments:
        if segment.stop < low or segment.start > high:
            continue
        if physical_station_metric:
            x0, y0, x1, y1 = segment_bounds(segment)
            minimum = min(x0 * forward[0], x1 * forward[0]) + min(y0 * forward[1], y1 * forward[1])
            maximum = max(x0 * forward[0], x1 * forward[0]) + max(y0 * forward[1], y1 * forward[1])
            if not minimum - 1e-10 <= point @ forward <= maximum + 1e-10:
                continue
        perpendicular = segment.coefficients @ forward
        perpendicular[0] -= point @ forward
        candidates.extend(
            (station, segment) for station in segment.roots(perpendicular)
            if low <= station <= high
        )
    if candidates:
        station, segment = candidates[0]
        for candidate, candidate_segment in candidates[1:]:
            closer = (nearer_station(segments, near, candidate, station)
                      if physical_station_metric else abs(candidate - near) < abs(station - near))
            if closer:
                station, segment = candidate, candidate_segment
        return station, segment.sample(station), segment.tangent(station)
    station, segment = _project(segments, point, near, radius, physical_station_metric=physical_station_metric)
    return station, segment.sample(station), segment.tangent(station)


class SteeringLQR:
    def __init__(self, config: LateralConfig) -> None:
        self.config = config
        self._gains = np.stack([self._discrete_gain(speed) for speed in config.speed_grid_mps])

    def _discrete_gain(self, speed: float) -> Array:
        config = self.config
        mass, inertia = config.mass_kg, config.yaw_inertia_kg_m2
        front, rear = config.front_axle_m, config.rear_axle_m
        cf = config.front_cornering_stiffness_n_per_rad
        cr = config.rear_cornering_stiffness_n_per_rad
        moment = rear * cr - front * cf
        preview = speed * config.preview_time_s
        inverse_tau = 1.0 / config.steering_time_constant_s

        # The first two rows use axle cornering stiffness. The last two error
        # states follow the paper's preview model, with a left-positive frame.
        model = np.zeros((6, 6))
        model[0, :5] = (
            -(cf + cr) / (mass * speed), moment / (mass * speed) - speed, 0, 0, cf / mass
        )
        model[1, :5] = (
            moment / (inertia * speed), -(front**2 * cf + rear**2 * cr) / (inertia * speed),
            0, 0, front * cf / inertia
        )
        model[2, :5] = (-1, -preview, 0, speed, 0)
        model[3, :5] = (0, -1, 0, 0, 0)
        model[4, 4:] = (-inverse_tau, inverse_tau)
        discrete = expm(model * config.sample_time_s)
        a, b = discrete[:5, :5], discrete[:5, 5:]
        q = np.diag(config.state_weights)
        r = np.array([[config.steering_weight]])
        riccati = solve_discrete_are(a, b, q, r)
        return np.linalg.solve(r + b.T @ riccati @ b, b.T @ riccati @ a)[0]

    def gain(self, speed: float) -> Array:
        # Below the grid floor, interpolate at the floor to avoid the model's 1/v singularity.
        return np.array([
            np.interp(speed, self.config.speed_grid_mps, component) for component in self._gains.T
        ])

    def command(
        self, speed: float, yaw_rate: float, lateral_error: float, heading_error: float,
        steering: float, dt: float,
    ) -> float:
        config = self.config
        beta = atan2(config.rear_axle_m * tan(steering), config.front_axle_m + config.rear_axle_m)
        state = np.array([speed * sin(beta), yaw_rate, lateral_error, heading_error, steering])
        previous = float(np.clip(steering, -config.steering_max_rad, config.steering_max_rad))
        rate_step = config.steering_rate_max_rad_s * dt
        return float(np.clip(
            -self.gain(speed) @ state,
            max(-config.steering_max_rad, previous - rate_step),
            min(config.steering_max_rad, previous + rate_step),
        ))


class LongitudinalController:
    def __init__(self, config: LongitudinalConfig) -> None:
        self.config = config
        self._integral = 0.0
        self.diagnostics = None

    def reset(self) -> None:
        self._integral = 0.0
        self.diagnostics = None

    def command(
        self, gap: float, leader_speed: float, ego_speed: float, actual_acceleration: float,
        dt: float,
    ) -> float:
        config = self.config
        low, high = config.acceleration_min_mps2, config.acceleration_max_mps2
        gap_reference = max(config.min_gap_m, leader_speed * config.headway_s)
        desired = float(np.clip(
            config.gap_gain * (gap - gap_reference) + config.speed_gain * (leader_speed - ego_speed),
            low, high,
        ))
        error = desired - actual_acceleration
        base = desired + config.acceleration_kp * error
        increment = config.acceleration_ki * error * dt
        candidate = base + self._integral + increment
        if low <= candidate <= high or (candidate > high and increment < 0) or (
            candidate < low and increment > 0
        ):
            self._integral += increment
        self.diagnostics = BaselineLongitudinal(
            float(gap), gap_reference, leader_speed, leader_speed - ego_speed,
            desired, config.acceleration_kp * error, self._integral,
        )
        return float(np.clip(base + self._integral, low, high))


@dataclass(frozen=True, slots=True)
class ControlReferenceTrace:
    """References to this decision's geometry; archive outside control timing."""

    segments: tuple[SplineSegment, ...]
    ego_station: float
    ego_segment: SplineSegment
    leader_station: float
    leader_segment: SplineSegment
    preview_station: float
    preview_point: Array
    preview_tangent: Array
    ego_preview_point: Array


def compute_path_associations_and_gap(segments, *, config, ego_position,
    ego_yaw, ego_speed, leader_position, leader_speed, leader_yaw,
    near_ego_station=None, near_preview_station=None,
    physical_station_metric=False, external_reference=True, measured=False,
    history_points=()):
    """Shared causal reference geometry and actor-origin bumper gap."""
    radius = config.path.station_search_m
    ego = np.asarray(ego_position, dtype=float)
    forward = np.array([cos(ego_yaw), sin(ego_yaw)])
    ego_station, ego_segment = _project(segments, ego, near_ego_station, radius, physical_station_metric=physical_station_metric)
    tail_station = segments[-1].stop - (config.path.extension_m if not external_reference else 0.0)
    if physical_station_metric and not external_reference:
        tail_station = advance_station(segments, segments[-1].stop, -config.path.extension_m)
    leader_station, leader_segment = _project(
        segments, np.asarray(leader_position, dtype=float), tail_station, radius,
        physical_station_metric=physical_station_metric,
    )

    preview_distance = ego_speed * config.lateral.preview_time_s
    expected_preview = ego_station + preview_distance
    if physical_station_metric:
        expected_preview = advance_station(segments, ego_station, preview_distance)
        if expected_preview is None:
            expected_preview = segments[-1].stop
    near = expected_preview if near_preview_station is None else near_preview_station
    if physical_station_metric:
        near = float(np.clip(near, segments[0].start, segments[-1].stop))
    preview_point = ego + preview_distance * forward
    preview_station, path_point, path_tangent = _preview(
        segments, preview_point, forward, near, radius,
        physical_station_metric=physical_station_metric,
    )
    # Project bumper offsets onto the oriented path tangents at each vehicle's station.
    leader_forward = np.array([cos(leader_yaw), sin(leader_yaw)])
    points = history_points
    leader_tangent = leader_segment.tangent(leader_station)
    if config.leader_bumper_path_tangent and measured and len(points) > 1 and hypot(
        points[-1][0] - points[0][0], points[-1][1] - points[0][1]
    ) >= 1.0:
        leader_forward = leader_tangent
    center_distance = (path_distance(segments, ego_station, leader_station)
                       if physical_station_metric else leader_station - ego_station)
    dot = float(leader_forward @ leader_tangent)
    projection = 1.0 if dot <= 0.25 and leader_speed < 0.50 else max(0.5, dot)
    gap = (
        center_distance
        - config.ego_front_offset_m * (forward @ ego_segment.tangent(ego_station))
        - config.leader_rear_offset_m * (
            projection
        )
    )
    trace = ControlReferenceTrace(segments, ego_station, ego_segment,
        leader_station, leader_segment, preview_station, path_point,
        path_tangent, preview_point)
    return trace, float(gap)


class BaselineController:
    def __init__(self, config: BaselineConfig, *, capture_reference: bool = False) -> None:
        self.config = config
        self.capture_reference = capture_reference
        self.lateral = SteeringLQR(config.lateral)
        self.longitudinal = LongitudinalController(config.longitudinal)
        self.reset()

    def reset(self) -> None:
        self.path = BaselinePath(self.config.history, self.config.path)
        self.longitudinal.reset()
        self._ego_station: float | None = None
        self._preview_station: float | None = None
        self.last_reference: ControlReferenceTrace | None = None

    def step(
        self,
        *,
        ego_position: Point,
        ego_yaw: float,
        ego_speed: float,
        ego_yaw_rate: float,
        ego_acceleration: float,
        ego_steering: float,
        leader_position: Point,
        leader_speed: float,
        leader_yaw: float,
        measured: bool,
        dt: float,
        reference_segments: tuple[SplineSegment, ...] | None = None,
        physical_station_metric: bool = False,
    ) -> BaselineCommand:
        self.last_reference = None
        if not all(isfinite(value) for value in (
            *ego_position, ego_yaw, ego_speed, ego_yaw_rate, ego_acceleration, ego_steering,
            *leader_position, leader_speed, leader_yaw, dt,
        )) or min(ego_speed, leader_speed) < 0.0 or dt <= 0.0:
            raise ValueError("Baseline requires finite observations, nonnegative speeds, and dt > 0")
        if reference_segments is None:
            if measured:
                self.path.add(leader_position)
            segments = self.path.geometry(leader_position, leader_yaw, bootstrap_yaw=ego_yaw)
        else:
            if measured or not reference_segments:
                raise ValueError("External reference needs measured=False and supported geometry")
            segments = reference_segments
        trace, gap = compute_path_associations_and_gap(segments,
            config=self.config, ego_position=ego_position, ego_yaw=ego_yaw,
            ego_speed=ego_speed, leader_position=leader_position,
            leader_speed=leader_speed, leader_yaw=leader_yaw,
            near_ego_station=self._ego_station, near_preview_station=self._preview_station,
            physical_station_metric=physical_station_metric,
            external_reference=reference_segments is not None, measured=measured,
            history_points=self.path.history.points)
        self._ego_station = trace.ego_station
        self._preview_station = trace.preview_station
        forward = np.array([cos(ego_yaw), sin(ego_yaw)])
        left = np.array([-forward[1], forward[0]])
        path_point, path_tangent = trace.preview_point, trace.preview_tangent
        preview_point = trace.ego_preview_point
        heading_error = atan2(float(left @ path_tangent), float(forward @ path_tangent))
        steering = self.lateral.command(ego_speed, ego_yaw_rate,
            float(left @ (path_point - preview_point)), heading_error, ego_steering, dt)
        acceleration = self.longitudinal.command(
            float(gap), leader_speed, ego_speed, ego_acceleration, dt
        )
        if reference_segments is None:
            self.path.prune(ego_position, ego_yaw, trace.ego_station, physical_station_metric=physical_station_metric)
        if self.capture_reference:
            self.last_reference = trace
        return BaselineCommand(steering, acceleration, self.longitudinal.diagnostics)
