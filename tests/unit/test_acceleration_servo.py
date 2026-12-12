"""Existing-pedal incremental feedback without extra runtime state or truth."""

import math
import pytest

from leader_following.control.action_mapping import (
    ActionCalibration,
    ActionMapper,
    AccelerationServo,
)
from leader_following.models.kinematic_bicycle import BicycleControl


def servo():
    return AccelerationServo(
        ActionMapper(ActionCalibration(3, 6, 1.06, -1)), gain_s_per_m=1.0
    )


def step(
    model,
    request=0.0,
    speed=10.0,
    acceleration=0.0,
    throttle=0.6,
    brake=0.0,
    dt=0.05,
    steering=0.2,
):
    return model.map(
        BicycleControl(request, steering),
        measured_speed_mps=speed,
        measured_acceleration_mps2=acceleration,
        applied_throttle=throttle,
        applied_brake=brake,
        dt_s=dt,
    )


def test_actual_pedal_is_incremented_by_current_acceleration_error():
    x = step(servo(), request=1, acceleration=-0.2)
    assert x.throttle == pytest.approx(0.66) and x.brake == 0
    assert x.steer == pytest.approx(-0.2 / 1.06)
    # No hidden memory: repeated same arrived input gives the same command.
    assert step(servo(), request=1, acceleration=-0.2) == x


def test_brake_and_throttle_are_exclusive_and_saturation_cannot_wind_up():
    m = servo()
    for _ in range(100):
        assert step(m, request=5, throttle=1).throttle == 1
    assert step(m, request=-1, acceleration=2, throttle=1).throttle == pytest.approx(
        0.85
    )
    x = step(m, request=-6, acceleration=-2, throttle=0, brake=0.1)
    assert x.brake == pytest.approx(0.3) and x.throttle == 0


def test_standstill_holds_without_accumulating_impossible_deceleration_and_launches():
    m = servo()
    x = step(m, speed=0, request=-2, throttle=0, brake=0.9)
    assert x.throttle == 0 and x.brake == pytest.approx(2 / 6)
    assert step(m, speed=0, request=0, throttle=0.4).throttle == 0
    x = step(m, speed=0, request=1, throttle=0, brake=0.9)
    assert x.throttle == pytest.approx(0.05) and x.brake == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed": math.nan},
        {"acceleration": math.inf},
        {"throttle": math.nan},
        {"brake": 1.1},
        {"throttle": 0.5, "brake": 0.5},
        {"dt": 0},
        {"dt": -1},
    ],
)
def test_invalid_inputs_reject_before_returning_actuation(kwargs):
    with pytest.raises(ValueError):
        step(servo(), **kwargs)


def test_delayed_synthetic_plant_rejects_load_and_tracks_acceleration():
    m = servo()
    q = 0.6
    a = 0.0
    speed = 10.0
    errors = []
    for tick in range(200):
        demand = 0 if tick < 100 else 1.0
        command = step(
            m,
            request=demand,
            speed=speed,
            acceleration=a,
            throttle=max(q, 0),
            brake=max(-q, 0),
            dt=0.05,
        )
        q = command.throttle - command.brake
        a = 6 * q - (3.6 if tick < 40 else 4.2)
        speed += a * 0.05
        errors.append(abs(a - demand))
    assert max(errors[80:100]) < 0.001 and max(errors[180:]) < 0.001
