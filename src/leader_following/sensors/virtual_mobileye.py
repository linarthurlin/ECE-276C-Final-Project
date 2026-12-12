"""Pure object-sensor simulation for one seeded episode."""

from dataclasses import dataclass, fields
from math import atan2, cos, hypot, isfinite, radians, remainder, sin, sqrt, tau
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class SensorProfile:
    """Provisional nominal experiment settings."""

    period_s: float = 0.05
    reference_period_s: float = 0.1
    fov_degrees: float = 90.0
    min_range_m: float = 0.5
    max_range_m: float = 100.0
    range_std_base_m: float = 0.10
    range_std_per_m: float = 0.015
    bearing_std_rad: float = radians(0.3)
    rho: float = 0.7
    range_bias_fraction: float = 0.01
    bearing_bias_rad: float = 0.0
    dropout_probability: float = 0.01
    latency_s: float = 0.0
    sensor_x_m: float = 0.0
    sensor_y_m: float = 0.0
    sensor_yaw_rad: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                raise ValueError(f"{field.name} must be a finite real number")

        for name in ("period_s", "reference_period_s"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "range_std_base_m",
            "range_std_per_m",
            "bearing_std_rad",
            "latency_s",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be nonnegative")

        if not 0.0 < self.fov_degrees <= 360.0:
            raise ValueError("fov_degrees must be in (0, 360]")
        if self.min_range_m <= 0.0:
            raise ValueError("min_range_m must be positive")
        if self.max_range_m <= self.min_range_m:
            raise ValueError("max_range_m must exceed min_range_m")
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("rho must be in [0, 1)")
        if not 0.0 <= self.dropout_probability <= 1.0:
            raise ValueError("dropout_probability must be in [0, 1]")


@dataclass(frozen=True)
class PlanarPose:
    """Pose in left-positive Cartesian coordinates, with yaw in radians."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class SensorTruth:
    """Simulator input, confined to the sensor boundary."""

    timestamp: float
    frame: int
    ego: PlanarPose
    leader: PlanarPose | None
    track_id: int


@dataclass(frozen=True)
class ObjectMeasurement:
    """Noisy leader actor origin relative to the ego actor origin."""

    measurement_timestamp: float
    available_timestamp: float
    track_id: int
    relative_position_xy: tuple[float, float] | None
    valid: bool
    frame_id: str = "ego_actor_origin_xy_left"
    reference_point: str = "leader_actor_origin"
    reason: str = ""
    capture_frame: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, Integral):
            raise ValueError("track_id must be a logical integer token")
        object.__setattr__(self, "track_id", int(self.track_id))
        if type(self.valid) is not bool:
            raise ValueError("valid must be an explicit boolean")
        if any(
            type(value) is not str
            for value in (self.frame_id, self.reference_point, self.reason)
        ):
            raise ValueError("Measurement frame/reference/reason must be strings")
        if not isfinite(self.measurement_timestamp):
            raise ValueError("measurement_timestamp must be finite")
        if (
            not isfinite(self.available_timestamp)
            or self.available_timestamp < self.measurement_timestamp
        ):
            raise ValueError(
                "available_timestamp must be finite and at least measurement_timestamp"
            )
        _validate_frame(self.capture_frame)

        if self.valid != (self.relative_position_xy is not None):
            raise ValueError("valid must match presence of relative_position_xy")
        if self.relative_position_xy is not None:
            position = tuple(self.relative_position_xy)
            if len(position) != 2 or not all(isfinite(value) for value in position):
                raise ValueError(
                    "relative_position_xy must contain two finite coordinates"
                )
            object.__setattr__(self, "relative_position_xy", position)


def _validate_frame(frame: int) -> None:
    if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0:
        raise ValueError("capture frame must be a nonnegative integer")


class VirtualMobileye:
    """Emit one measurement per scheduled input from the same episode.

    The caller schedules at the profile cadence or supplies irregular samples.
    Increasing exposure timestamps determine the interval for the noise model.
    A fresh instance and its seed initialize each episode. Track changes do
    not reset the sensor noise or random stream.
    """

    def __init__(self, profile: SensorProfile, seed: int) -> None:
        self._profile = profile
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self._noise = self._rng.standard_normal(2)
        self._last_timestamp: float | None = None
        self._last_frame: int | None = None
        self._sensor_cos = cos(profile.sensor_yaw_rad)
        self._sensor_sin = sin(profile.sensor_yaw_rad)
        self._half_fov = radians(profile.fov_degrees / 2)

    def sample(self, truth: SensorTruth) -> ObjectMeasurement:
        """Advance once at a new capture frame and exposure time."""

        timestamp = truth.timestamp
        available = timestamp + self._profile.latency_s
        if not isfinite(timestamp) or not isfinite(available):
            raise ValueError("measurement and availability timestamps must be finite")
        _validate_frame(truth.frame)
        if self._last_frame is not None and truth.frame <= self._last_frame:
            raise ValueError("capture frames must be strictly increasing")

        rho = self._profile.rho
        if self._last_timestamp is not None:
            dt = timestamp - self._last_timestamp
            if dt <= 0:
                raise ValueError("measurement timestamps must be strictly increasing")
            if rho > 0.0:
                rho **= dt / self._profile.reference_period_s

        # Always draw in this order, including on invisible and dropped slots.
        innovation = self._rng.standard_normal(2)
        dropout_draw = self._rng.random()
        self._noise = rho * self._noise + sqrt(1.0 - rho * rho) * innovation
        self._last_timestamp = timestamp
        self._last_frame = truth.frame

        position, reason = self._measure_position(truth, dropout_draw)
        return ObjectMeasurement(
            measurement_timestamp=timestamp,
            available_timestamp=available,
            track_id=truth.track_id,
            relative_position_xy=position,
            valid=position is not None,
            reason=reason,
            capture_frame=truth.frame,
        )

    def _measure_position(
        self, truth: SensorTruth, dropout_draw: float
    ) -> tuple[tuple[float, float] | None, str]:
        profile = self._profile
        ego, leader = truth.ego, truth.leader
        if leader is None or not all(
            isfinite(value)
            for value in (ego.x, ego.y, ego.yaw, leader.x, leader.y, leader.yaw)
        ):
            return None, "invalid_truth"

        dx, dy = leader.x - ego.x, leader.y - ego.y
        cos_ego, sin_ego = cos(ego.yaw), sin(ego.yaw)
        ego_x = cos_ego * dx + sin_ego * dy - profile.sensor_x_m
        ego_y = -sin_ego * dx + cos_ego * dy - profile.sensor_y_m
        sensor_x = self._sensor_cos * ego_x + self._sensor_sin * ego_y
        sensor_y = -self._sensor_sin * ego_x + self._sensor_cos * ego_y
        true_range = hypot(sensor_x, sensor_y)
        true_bearing = atan2(sensor_y, sensor_x)

        if not isfinite(true_range) or not isfinite(true_bearing):
            return None, "invalid_truth"
        if not profile.min_range_m <= true_range <= profile.max_range_m:
            return None, "out_of_range"
        if abs(true_bearing) > self._half_fov:
            return None, "out_of_fov"
        if dropout_draw < profile.dropout_probability:
            return None, "dropout"

        range_noise, bearing_noise = map(float, self._noise)
        range_std = profile.range_std_base_m + profile.range_std_per_m * true_range
        noisy_range = (
            true_range
            + profile.range_bias_fraction * true_range
            + range_std * range_noise
        )
        if noisy_range < 0.0 or not isfinite(noisy_range):
            return None, "invalid_noisy_range"
        noisy_bearing = (
            true_bearing
            + profile.bearing_bias_rad
            + profile.bearing_std_rad * bearing_noise
        )
        if not isfinite(noisy_bearing):
            return None, "invalid_noisy_bearing"
        noisy_bearing = remainder(noisy_bearing, tau)
        noisy_x = noisy_range * cos(noisy_bearing)
        noisy_y = noisy_range * sin(noisy_bearing)
        position_x = (
            profile.sensor_x_m + self._sensor_cos * noisy_x - self._sensor_sin * noisy_y
        )
        position_y = (
            profile.sensor_y_m + self._sensor_sin * noisy_x + self._sensor_cos * noisy_y
        )
        if not isfinite(position_x) or not isfinite(position_y):
            return None, "invalid_noisy_position"
        return (position_x, position_y), ""
