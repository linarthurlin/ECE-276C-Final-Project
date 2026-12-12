"""Shared odometry and causal object-state estimation."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import atan2, cos, hypot, isclose, isfinite, pi, remainder, sin, tan, tau
from numbers import Integral

from leader_following.config import validate_odometry_calibration
from leader_following.estimation.history_smoothing import (
    CVHistorySmoother,
    HistoryEstimate,
    RawLeaderObservation,
)
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


@dataclass(frozen=True, slots=True)
class ObjectEstimate:
    """Raw path input and the independent shared latest-state diagnostics."""

    raw: RawLeaderObservation
    ego_odometry: tuple[float, float, float]
    latest_filtered: HistoryEstimate | None
    leader_speed_mps: float
    leader_heading_rad: float
    valid: bool
    reason: str


class ObjectStateEstimator:
    """Integrate one episode of ego telemetry and estimate leader velocity.

    Supply the benchmark's [estimation] mapping. A new estimator starts a
    new local odometry frame. In this zero-latency runtime every accepted
    sample matches both the ego exposure time and capture frame.
    """

    def __init__(self, config: Mapping[str, object]) -> None:
        self._motion_model = config.get("odometry_model", "legacy_heading")
        if self._motion_model not in (
            "legacy_heading",
            "nestlinger_kinematic",
            "nestlinger_calibrated",
        ):
            raise ValueError("Unknown shared odometry model")
        self._sideslip_coefficient = (
            validate_odometry_calibration(config)
            if self._motion_model == "nestlinger_calibrated"
            else 0.0
        )
        self._reference_x = 0.0
        self._rear_reference = 0.0
        self._wheelbase = 1.0
        if self._motion_model != "legacy_heading":
            self._reference_x = float(config["odometry_velocity_reference_x_m"])
            rear_origin = float(config["odometry_rear_axle_to_actor_origin_m"])
            self._wheelbase = float(config["odometry_wheelbase_m"])
            self._rear_reference = rear_origin + self._reference_x
            if (
                not all(
                    isfinite(v)
                    for v in (self._reference_x, rear_origin, self._wheelbase)
                )
                or self._wheelbase <= 0
                or not 0 < self._rear_reference < self._wheelbase
            ):
                raise ValueError("Invalid odometry reference/axle geometry")
        self._maximum_age = config["maximum_age_s"]
        self._reacquisition_gap = config["reacquisition_gap_s"]
        if not isfinite(self._maximum_age) or self._maximum_age < 0:
            raise ValueError("maximum_age_s must be finite and nonnegative")
        if not isfinite(self._reacquisition_gap) or self._reacquisition_gap <= 0:
            raise ValueError("reacquisition_gap_s must be finite and positive")
        self._filter = CVHistorySmoother(
            lag_seconds=0.0,
            acceleration_spectral_density=config["acceleration_spectral_density"],
            measurement_covariance=(
                (config["measurement_variance_x"], 0.0),
                (0.0, config["measurement_variance_y"]),
            ),
            initial_velocity_variance=config["initial_velocity_variance"],
            max_samples=1,
        )
        self._previous_ego: EgoTelemetry | None = None
        self._ego_odometry = (0.0, 0.0, 0.0)
        self._last_accepted: float | None = None
        self._track_id: int | None = None
        self._acquisition = 0
        self._leader_heading: float | None = None
        self._moving_heading_count = 0
        self._heading_anchor_xy = None

    def update(self, observation: ObjectRuntimeObservation) -> ObjectEstimate:
        ego, measurement = observation.ego, observation.measurement
        self._integrate_odometry(ego)
        if (self._track_id is not None and measurement.track_id != self._track_id) or (
            self._last_accepted is not None
            and ego.timestamp > self._last_accepted + self._reacquisition_gap
        ):
            self._acquisition += 1
            self._last_accepted = None
            self._leader_heading = None
            self._moving_heading_count = 0
            self._heading_anchor_xy = None
        self._track_id = measurement.track_id

        x, y, yaw = self._ego_odometry
        position = None
        reason = self._measurement_reason(ego, measurement)
        xy = measurement.relative_position_xy
        if not reason and xy is not None:
            dx, dy = xy
            cos_yaw, sin_yaw = cos(yaw), sin(yaw)
            compensated = (
                x + cos_yaw * dx - sin_yaw * dy,
                y + sin_yaw * dx + cos_yaw * dy,
            )
            if all(isfinite(value) for value in compensated):
                position = compensated
                self._last_accepted = ego.timestamp
            else:
                reason = "nonfinite_compensated_position"

        raw = RawLeaderObservation(
            timestamp_s=ego.timestamp,
            position_xy_m=position,
            odometry_epoch=0,
            target_id=self._track_id,
            acquisition_id=self._acquisition,
        )
        history = self._filter.update(raw)
        filtered = history[-1] if history else None
        speed = 0.0
        if filtered is not None:
            _, _, vx, vy = filtered.filtered_state
            speed = hypot(vx, vy)
            if position is not None:
                self._update_leader_heading(position, vx, vy)
            else:
                self._moving_heading_count = 0
        return ObjectEstimate(
            raw=raw,
            ego_odometry=self._ego_odometry,
            latest_filtered=filtered,
            leader_speed_mps=speed,
            leader_heading_rad=yaw
            if self._leader_heading is None
            else self._leader_heading,
            valid=position is not None,
            reason=reason,
        )

    def _update_leader_heading(self, position, vx, vy):
        """Acquire direction once, then require sustained translated motion."""
        if self._heading_anchor_xy is None:
            self._heading_anchor_xy = position
        displacement = hypot(position[0] - self._heading_anchor_xy[0],
                             position[1] - self._heading_anchor_xy[1])
        speed = hypot(vx, vy)
        acquiring = self._leader_heading is None
        moving = speed > 0.15 if acquiring else speed >= 0.50
        self._moving_heading_count = self._moving_heading_count + 1 if moving else 0
        ready = ((self._moving_heading_count >= 2 or displacement >= 0.25)
                 if acquiring else
                 (self._moving_heading_count >= 3 and displacement >= 0.25))
        if ready and speed > 0.0:
            self._leader_heading = atan2(vy, vx)
            self._heading_anchor_xy = position

    def _measurement_reason(
        self, ego: EgoTelemetry, measurement: ObjectMeasurement
    ) -> str:
        if measurement.frame_id != "ego_actor_origin_xy_left":
            return "coordinate_frame_mismatch"
        if measurement.reference_point != "leader_actor_origin":
            return "reference_point_mismatch"
        if measurement.available_timestamp > ego.timestamp:
            return "measurement_unavailable"
        if ego.timestamp - measurement.measurement_timestamp > self._maximum_age:
            return "stale_measurement"
        if measurement.capture_frame != ego.frame:
            return "capture_frame_mismatch"
        if measurement.measurement_timestamp != ego.timestamp:
            return "exposure_timestamp_mismatch"
        if not measurement.valid:
            return measurement.reason or "invalid_measurement"
        return ""

    def _beta(self, ego: EgoTelemetry) -> float:
        beta = atan2(self._rear_reference * tan(ego.steering), self._wheelbase)
        if self._sideslip_coefficient != 0:
            # Each arrived sample carries its own preceding-interval mean gyro.
            beta -= (
                self._sideslip_coefficient
                * ego.follower_speed_mps
                * ego.follower_yaw_rate_rps
            )
        if not isfinite(beta) or not -pi / 2 < beta < pi / 2:
            raise ValueError("Calibrated sideslip beta is outside the supported range")
        return beta

    def _integrate_odometry(self, ego: EgoTelemetry) -> None:
        if (
            isinstance(ego.frame, bool)
            or not isinstance(ego.frame, Integral)
            or ego.frame < 0
        ):
            raise ValueError("ego frame must be a nonnegative integer")
        if not all(
            isfinite(value)
            for value in (
                ego.timestamp,
                ego.follower_speed_mps,
                ego.follower_yaw_rate_rps,
                ego.steering,
                ego.follower_acceleration_mps2,
                ego.throttle,
                ego.brake,
                ego.yaw_rate_interval_s,
            )
        ):
            raise ValueError("ego telemetry must be finite")

        if type(ego.steering_is_actual) is not bool:
            raise ValueError("actual steering provenance must be a bool")
        if self._motion_model != "legacy_heading":
            if not ego.steering_is_actual:
                raise ValueError(
                    "Nestlinger odometry requires actual front-wheel steering"
                )
            if not -pi / 2 < ego.steering < pi / 2:
                raise ValueError("actual steering must be within (-pi/2, pi/2)")
            if (
                self._motion_model == "nestlinger_calibrated"
                and ego.yaw_rate_interval_s <= 0
            ):
                raise ValueError(
                    "Calibrated odometry requires preceding-interval mean gyro"
                )
            beta_current = self._beta(ego)
        if ego.yaw_rate_interval_s < 0:
            raise ValueError("gyro interval must be nonnegative")
        previous = self._previous_ego
        if previous is not None:
            dt = ego.timestamp - previous.timestamp
            if not isfinite(dt) or dt <= 0 or ego.frame <= previous.frame:
                raise ValueError(
                    "ego timestamps and frames must be strictly increasing"
                )
            distance = dt * (
                0.5 * previous.follower_speed_mps + 0.5 * ego.follower_speed_mps
            )
            averaged_gyro = ego.yaw_rate_interval_s > 0
            if averaged_gyro != (previous.yaw_rate_interval_s > 0):
                raise ValueError("gyro sampling contract cannot change within an epoch")
            if averaged_gyro:
                if not isclose(ego.yaw_rate_interval_s, dt, rel_tol=1e-7, abs_tol=1e-8):
                    raise ValueError(
                        "gyro interval does not cover the ego sample interval"
                    )
                # Physics samples already average this entire preceding interval.
                turn = dt * ego.follower_yaw_rate_rps
            else:
                turn = dt * (
                    0.5 * previous.follower_yaw_rate_rps
                    + 0.5 * ego.follower_yaw_rate_rps
                )
            if not isfinite(distance) or not isfinite(turn):
                raise ValueError("ego motion increment must be finite")

            x, y, yaw = self._ego_odometry
            midpoint_yaw = yaw + 0.5 * turn
            if self._motion_model != "legacy_heading":
                # Eq15a,b,d at the same fixed body point as the scalar speed.
                beta_previous = self._beta(previous)
                forward = (
                    dt
                    * 0.5
                    * (
                        previous.follower_speed_mps * cos(beta_previous)
                        + ego.follower_speed_mps * cos(beta_current)
                    )
                )
                lateral = (
                    dt
                    * 0.5
                    * (
                        previous.follower_speed_mps * sin(beta_previous)
                        + ego.follower_speed_mps * sin(beta_current)
                    )
                )
                # Return actor-origin pose. The initial fixed-point offset cancels.
                dx = (
                    forward * cos(midpoint_yaw)
                    - lateral * sin(midpoint_yaw)
                    - self._reference_x * (cos(yaw + turn) - cos(yaw))
                )
                dy = (
                    forward * sin(midpoint_yaw)
                    + lateral * cos(midpoint_yaw)
                    - self._reference_x * (sin(yaw + turn) - sin(yaw))
                )
            else:
                dx, dy = distance * cos(midpoint_yaw), distance * sin(midpoint_yaw)
            odometry = (x + dx, y + dy, remainder(yaw + turn, tau))
            if not all(isfinite(value) for value in odometry):
                raise ValueError("ego odometry must be finite")
            self._ego_odometry = odometry
        self._previous_ego = ego
