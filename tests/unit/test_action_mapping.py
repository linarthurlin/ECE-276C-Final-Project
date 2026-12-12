"""Pedal calibration tests use synthetic values, never vehicle measurements."""

import math

import pytest

from leader_following.control.action_mapping import ActionCalibration, ActionMapper
from leader_following.models.kinematic_bicycle import BicycleControl


def _calibration(**kwargs):
    return ActionCalibration(4.0, 6.0, 0.6, -1, **kwargs)


@pytest.mark.parametrize(
    "acceleration,steering,expected",
    [(2, 0.3, (0.5, 0, -0.5)), (-3, -0.3, (0, 0.5, 0.5)), (8, 2, (1, 0, -1))],
)
def test_default_pedal_map_retains_original_commands(acceleration, steering, expected):
    mapper = ActionMapper(_calibration())
    control = BicycleControl(acceleration, steering)
    assert tuple(vars(mapper.map(control)).values()) == expected
    assert mapper.map(control, measured_speed_mps=28) == mapper.map(control)


@pytest.mark.parametrize(
    "speed,acceleration,throttle,brake",
    [
        (0, 0, 0.05, 0),
        (5, 0, 0.1, 0),
        (10, 0, 0.15, 0),
        (20, 0, 0.3, 0),
        (30, 0, 0.3, 0),
        (10, -0.3, 0.075, 0),
        (10, -3.6, 0, 0.5),
        (20, 10, 1, 0),
    ],
)
def test_measured_speed_interpolates_drag_before_pedal_split(
    speed, acceleration, throttle, brake
):
    mapper = ActionMapper(
        _calibration(
            speed_knots_mps=(0, 10, 20), drag_acceleration_mps2=(0.2, 0.6, 1.2)
        )
    )
    command = mapper.map(BicycleControl(acceleration, 0.3), measured_speed_mps=speed)
    assert command.throttle == pytest.approx(throttle)
    assert command.brake == pytest.approx(brake)
    assert command.steer == pytest.approx(-0.5)


def test_nonempty_drag_table_requires_measured_speed():
    mapper = ActionMapper(
        _calibration(speed_knots_mps=(0, 10), drag_acceleration_mps2=(0.2, 0.6))
    )
    with pytest.raises(ValueError, match="speed"):
        mapper.map(BicycleControl(0, 0))


@pytest.mark.parametrize("speed", [-1, math.inf, math.nan])
def test_mapper_rejects_invalid_measured_speed_even_without_drag_table(speed):
    with pytest.raises(ValueError, match="speed"):
        ActionMapper(_calibration()).map(BicycleControl(0, 0), measured_speed_mps=speed)


@pytest.mark.parametrize(
    "knots,drag",
    [
        ((0, 10), (0.2,)),
        ((0, 0), (0.2, 0.3)),
        ((10, 0), (0.2, 0.3)),
        ((-1, 10), (0.2, 0.3)),
        ((0, math.inf), (0.2, 0.3)),
        ((0, 10), (0.2, math.nan)),
        ((0, 10), (-0.2, 0.3)),
        ((), (0.2,)),
        ((0,), (0.2,)),
    ],
)
def test_drag_table_rejects_ambiguous_or_nonphysical_calibration(knots, drag):
    with pytest.raises(ValueError):
        _calibration(speed_knots_mps=knots, drag_acceleration_mps2=drag)


def test_measured_local_gains_invert_net_acceleration_and_preserve_steering():
    mapper = ActionMapper(
        _calibration(
            speed_knots_mps=(2, 10),
            drag_acceleration_mps2=(1, 3),
            throttle_acceleration_mps2=(4, 8),
            brake_deceleration_mps2=(5, 10),
        )
    )
    # At6m/s: effective offset2, throttle gain6 and brake gain7.5.
    command = mapper.map(BicycleControl(1, 0.3), measured_speed_mps=6)
    assert command.throttle == pytest.approx(0.5) and command.brake == 0
    assert command.steer == pytest.approx(-0.5)
    command = mapper.map(BicycleControl(-5, 0), measured_speed_mps=6)
    assert command.throttle == 0 and command.brake == pytest.approx(0.4)


@pytest.mark.parametrize(
    "throttle,brake",
    [
        ((4,), (5, 10)),
        ((4, 8), ()),
        ((4, float("nan")), (5, 10)),
        ((4, -1), (5, 10)),
        ((4, 8), (0, 10)),
    ],
)
def test_partial_or_nonphysical_speed_gain_tables_rejected(throttle, brake):
    with pytest.raises(ValueError, match="gain"):
        _calibration(
            speed_knots_mps=(2, 10),
            drag_acceleration_mps2=(1, 3),
            throttle_acceleration_mps2=throttle,
            brake_deceleration_mps2=brake,
        )
