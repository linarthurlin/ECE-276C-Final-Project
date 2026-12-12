"""One immediate bounded braking fallback for all prediction methods.

The explicit negative braking target overrides normal longitudinal slew on any
fallback. Steering keeps its physical and rate bounds. Tracking loss keeps the
last bounded steering request while the follower decelerates to a stop.
This fallback is not a collision-avoidance guarantee.
"""

import math
from dataclasses import dataclass

from leader_following.models.kinematic_bicycle import BicycleControl, BicycleLimits


@dataclass(frozen=True)
class ControlRateLimits:
    acceleration_rate_max_mps3: float
    steering_rate_max_radps: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Explicit positive finite command rate limits required")


class SafeController:
    def __init__(
        self,
        limits: BicycleLimits,
        rate_limits: ControlRateLimits,
        *,
        sample_period_seconds: float,
        braking_acceleration_mps2: float,
    ):
        if (
            not math.isfinite(sample_period_seconds)
            or sample_period_seconds <= 0
            or not math.isfinite(braking_acceleration_mps2)
            or not limits.acceleration_min_mps2
            <= braking_acceleration_mps2
            <= limits.acceleration_max_mps2
            or braking_acceleration_mps2 >= 0
        ):
            raise ValueError(
                "Explicit period and bounded negative fallback braking required"
            )
        self.limits = limits
        self.rate_limits = rate_limits
        self.sample_period_seconds = sample_period_seconds
        self.braking_acceleration_mps2 = braking_acceleration_mps2

    def command(self, previous: BicycleControl) -> BicycleControl:
        return self._brake(previous, retain_steering=False)

    def stop_for_tracking_loss(
        self, previous: BicycleControl, *, follower_speed_mps: float
    ) -> BicycleControl:
        # Treat unusable speed as still moving and keep the last safe steering.
        retain = follower_speed_mps != 0
        return self._brake(previous, retain_steering=retain)

    def _brake(self, previous, *, retain_steering):
        if not math.isfinite(previous.steering):
            # No finite prior steering exists from which a rate bound can be defined.
            return BicycleControl(self.braking_acceleration_mps2, 0.0)
        limits = self.limits
        steering = min(
            limits.steering_max_rad, max(-limits.steering_max_rad, previous.steering)
        )
        if not retain_steering:
            step = self.sample_period_seconds * self.rate_limits.steering_rate_max_radps
            steering = min(steering + step, max(steering - step, 0.0))
        return BicycleControl(self.braking_acceleration_mps2, steering)
