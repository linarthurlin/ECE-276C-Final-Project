"""Explicit actuator calibration; no simulator imports or side effects.

The bicycle uses left/CCW-positive steering. CARLA normally needs sign=-1;
that sign and pedal gains must be verified on the chosen vehicle at low speed.
The linear pedal approximation is a calibration interface, not a vehicle model.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass

from leader_following.models.kinematic_bicycle import BicycleControl


@dataclass(frozen=True)
class ActionCalibration:
    full_throttle_acceleration_mps2: float
    full_brake_deceleration_mps2: float
    full_scale_steering_rad: float
    carla_steering_sign: int
    speed_knots_mps: tuple[float, ...] = ()
    drag_acceleration_mps2: tuple[float, ...] = ()
    throttle_acceleration_mps2: tuple[float, ...] = ()
    brake_deceleration_mps2: tuple[float, ...] = ()

    def __post_init__(self):
        if not all(
            math.isfinite(v) and v > 0
            for v in (
                self.full_throttle_acceleration_mps2,
                self.full_brake_deceleration_mps2,
                self.full_scale_steering_rad,
            )
        ) or self.carla_steering_sign not in (-1, 1):
            raise ValueError(
                "Explicit positive actuator gains and steering sign required"
            )
        # Empty tables retain the original provisional linear pedal map.
        knots = tuple(self.speed_knots_mps)
        drag = tuple(self.drag_acceleration_mps2)
        if knots or drag:
            if (
                len(knots) < 2
                or len(knots) != len(drag)
                or not all(math.isfinite(v) and v >= 0 for v in (*knots, *drag))
                or any(b <= a for a, b in zip(knots, knots[1:]))
            ):
                raise ValueError(
                    "Drag calibration requires increasing nonnegative speed knots and drag values"
                )
        object.__setattr__(self, "speed_knots_mps", knots)
        object.__setattr__(self, "drag_acceleration_mps2", drag)
        throttle = tuple(self.throttle_acceleration_mps2)
        brake = tuple(self.brake_deceleration_mps2)
        if throttle or brake:
            if (
                len(knots) < 2
                or len(throttle) != len(knots)
                or len(brake) != len(knots)
                or not all(
                    not isinstance(v, bool) and math.isfinite(v) and v > 0
                    for v in (*throttle, *brake)
                )
            ):
                raise ValueError(
                    "Measured pedal gain tables must match speed knots and be positive"
                )
        object.__setattr__(self, "throttle_acceleration_mps2", throttle)
        object.__setattr__(self, "brake_deceleration_mps2", brake)


@dataclass(frozen=True)
class ActuatorCommand:
    throttle: float
    brake: float
    steer: float


class ActionMapper:
    def __init__(self, calibration: ActionCalibration):
        self.calibration = calibration

    def map(
        self, control: BicycleControl, measured_speed_mps: float | None = None
    ) -> ActuatorCommand:
        """Offset requested net acceleration by measured-speed road-load drag.

        Offset tables contain nonnegative effective resistance in m/s^2.
        Optional measured gain tables invert a=g(v)*throttle-b(v)*brake-d(v).
        A local fit is not a qualification across unmeasured gears or speeds.
        Interpolation is linear; speeds outside the table use its endpoints.
        Calibration beyond those endpoints still requires vehicle measurements.
        """
        if not all(math.isfinite(v) for v in vars(control).values()):
            raise ValueError("Actuator mapping requires finite commands")
        if measured_speed_mps is not None and (
            not math.isfinite(measured_speed_mps) or measured_speed_mps < 0
        ):
            raise ValueError("Measured speed must be finite and nonnegative")
        c = self.calibration
        acceleration = control.acceleration
        throttle_gain = c.full_throttle_acceleration_mps2
        brake_gain = c.full_brake_deceleration_mps2
        if c.speed_knots_mps:
            if measured_speed_mps is None:
                raise ValueError("Drag calibration requires measured speed")
            knots, drag = c.speed_knots_mps, c.drag_acceleration_mps2
            upper = bisect_right(knots, measured_speed_mps)
            if upper == 0:
                acceleration += drag[0]
                if c.throttle_acceleration_mps2:
                    throttle_gain = c.throttle_acceleration_mps2[0]
                    brake_gain = c.brake_deceleration_mps2[0]
            elif upper == len(knots):
                acceleration += drag[-1]
                if c.throttle_acceleration_mps2:
                    throttle_gain = c.throttle_acceleration_mps2[-1]
                    brake_gain = c.brake_deceleration_mps2[-1]
            else:
                fraction = (measured_speed_mps - knots[upper - 1]) / (
                    knots[upper] - knots[upper - 1]
                )
                acceleration += drag[upper - 1] + fraction * (
                    drag[upper] - drag[upper - 1]
                )
                if c.throttle_acceleration_mps2:

                    def interpolate(values):
                        return values[upper - 1] + fraction * (
                            values[upper] - values[upper - 1]
                        )

                    throttle_gain = interpolate(c.throttle_acceleration_mps2)
                    brake_gain = interpolate(c.brake_deceleration_mps2)
        return ActuatorCommand(
            min(1.0, max(0.0, acceleration / throttle_gain)),
            min(1.0, max(0.0, -acceleration / brake_gain)),
            min(
                1.0,
                max(
                    -1.0,
                    c.carla_steering_sign
                    * control.steering
                    / c.full_scale_steering_rad,
                ),
            ),
        )


class AccelerationServo:
    """Increment the actual applied pedal using the existing acceleration signal.

    The measured pedal supplies the integral memory. Clamping each command
    leaves no hidden windup or handoff state; the abstract controller is intact.
    """

    def __init__(self, mapper: ActionMapper, *, gain_s_per_m: float = 1.0):
        if (
            isinstance(gain_s_per_m, bool)
            or not math.isfinite(gain_s_per_m)
            or gain_s_per_m <= 0
        ):
            raise ValueError("Acceleration feedback gain must be finite and positive")
        self.mapper = mapper
        self.gain_s_per_m = gain_s_per_m

    def map(
        self,
        control: BicycleControl,
        *,
        measured_speed_mps: float,
        measured_acceleration_mps2: float,
        applied_throttle: float,
        applied_brake: float,
        dt_s: float,
    ) -> ActuatorCommand:
        values = (
            control.acceleration,
            control.steering,
            measured_speed_mps,
            measured_acceleration_mps2,
            applied_throttle,
            applied_brake,
            dt_s,
        )
        if (
            not all(math.isfinite(v) for v in values)
            or measured_speed_mps < 0
            or dt_s <= 0
            or not 0 <= applied_throttle <= 1
            or not 0 <= applied_brake <= 1
            or (applied_throttle > 0 and applied_brake > 0)
        ):
            raise ValueError("Invalid measured acceleration-servo inputs")
        steer = self.mapper.map(
            BicycleControl(0, control.steering), measured_speed_mps
        ).steer
        if measured_speed_mps <= 0.05 and control.acceleration <= 0:
            return ActuatorCommand(
                0.0,
                min(
                    1.0,
                    max(
                        0.05,
                        -control.acceleration
                        / self.mapper.calibration.full_brake_deceleration_mps2,
                    ),
                ),
                steer,
            )
        signed = applied_throttle - applied_brake
        if measured_speed_mps <= 0.05 and control.acceleration > 0:
            signed = max(0.0, signed)
        signed += (
            self.gain_s_per_m
            * dt_s
            * (control.acceleration - measured_acceleration_mps2)
        )
        signed = min(1.0, max(-1.0, signed))
        return ActuatorCommand(max(0.0, signed), max(0.0, -signed), steer)
