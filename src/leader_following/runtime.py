"""Only object measurements and ego telemetry reach the runtime controller."""

from dataclasses import dataclass

from leader_following.sensors.virtual_mobileye import ObjectMeasurement


@dataclass(frozen=True, slots=True)
class EgoTelemetry:
    """Ego-only SI motion; no global localization or leader truth.

    Speed is native horizontal velocity magnitude (not 3D speed). Its physical
    rigid-body reference is not yet qualified as actor origin or COM. Odometry
    returns actor-origin pose; the configured motion policy declares its velocity point.
    In new captures steering is an equivalent actual front-wheel encoder angle;
    steering_is_actual=False preserves the legacy command-proxy provenance.
    A positive yaw_rate_interval_s declares a preceding-interval mean gyro;
    zero retains legacy instantaneous samples for immutable archive replay.
    """

    frame: int
    timestamp: float
    follower_speed_mps: float
    follower_yaw_rate_rps: float
    steering: float
    follower_acceleration_mps2: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    yaw_rate_interval_s: float = 0.0
    steering_is_actual: bool = False


@dataclass(frozen=True, slots=True)
class ObjectRuntimeObservation:
    """A scheduled object measurement and its aligned ego telemetry."""

    ego: EgoTelemetry
    measurement: ObjectMeasurement
