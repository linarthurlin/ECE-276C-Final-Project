"""Forward-Euler bicycle in one fixed planning frame, x forward/y left/CCW.

State order is (x, y, heading, speed); input order is (acceleration, steering).
Controls must satisfy explicit bounds. Speed is clipped after Euler integration.
At a speed-clipping kink the returned Jacobian uses the saturated-side slope.
Heading Jacobians use a local unwrapped angle chart across the +/-pi seam.
"""

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class BicycleState:
    x: float
    y: float
    heading: float
    speed: float


@dataclass(frozen=True)
class BicycleControl:
    acceleration: float
    steering: float


@dataclass(frozen=True)
class BicycleLimits:
    acceleration_min_mps2: float
    acceleration_max_mps2: float
    steering_max_rad: float
    speed_max_mps: float

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for v in vars(self).values())
            or self.acceleration_min_mps2 >= self.acceleration_max_mps2
            or not 0 < self.steering_max_rad < math.pi / 2
            or self.speed_max_mps <= 0
        ):
            raise ValueError("Explicit finite bicycle bounds required")


class BicycleModel:
    def __init__(
        self, *, wheelbase_m: float, sample_period_seconds: float, limits: BicycleLimits
    ):
        if not all(
            math.isfinite(v) and v > 0 for v in (wheelbase_m, sample_period_seconds)
        ):
            raise ValueError("Wheelbase and sample period must be positive")
        self.wheelbase_m = wheelbase_m
        self.sample_period_seconds = sample_period_seconds
        self.limits = limits

    def _validate(self, state, control):
        if (
            not all(
                math.isfinite(v)
                for v in (*vars(state).values(), *vars(control).values())
            )
            or not 0 <= state.speed <= self.limits.speed_max_mps
            or not self.limits.acceleration_min_mps2
            <= control.acceleration
            <= self.limits.acceleration_max_mps2
            or abs(control.steering) > self.limits.steering_max_rad
        ):
            raise ValueError("State/input outside finite bicycle bounds")

    def step(self, state: BicycleState, control: BicycleControl) -> BicycleState:
        self._validate(state, control)
        dt = self.sample_period_seconds
        heading = (
            state.heading
            + dt * state.speed * math.tan(control.steering) / self.wheelbase_m
        )
        return BicycleState(
            state.x + dt * state.speed * math.cos(state.heading),
            state.y + dt * state.speed * math.sin(state.heading),
            math.atan2(math.sin(heading), math.cos(heading)),
            min(
                self.limits.speed_max_mps,
                max(0.0, state.speed + dt * control.acceleration),
            ),
        )

    def rollout(
        self, initial: BicycleState, controls: Sequence[BicycleControl]
    ) -> Tuple[BicycleState, ...]:
        states = [initial]
        for control in controls:
            states.append(self.step(states[-1], control))
        return tuple(states)

    def linearize(self, state: BicycleState, control: BicycleControl):
        """Return discrete A(4,4), B(4,2) at the supplied nominal sample."""
        self._validate(state, control)
        dt, v, psi = self.sample_period_seconds, state.speed, state.heading
        a = np.eye(4)
        a[0, 2], a[0, 3] = -dt * v * math.sin(psi), dt * math.cos(psi)
        a[1, 2], a[1, 3] = dt * v * math.cos(psi), dt * math.sin(psi)
        a[2, 3] = dt * math.tan(control.steering) / self.wheelbase_m
        b = np.zeros((4, 2))
        b[2, 1] = dt * v / (self.wheelbase_m * math.cos(control.steering) ** 2)
        interior = 0 < v + dt * control.acceleration < self.limits.speed_max_mps
        a[3, 3], b[3, 0] = float(interior), dt * float(interior)
        return a, b
