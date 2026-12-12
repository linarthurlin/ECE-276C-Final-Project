"""Qualification geometry is observer-only, not a tire-contact sensor."""

import pytest
from leader_following.sim.vehicle_physics import (
    ScenarioDriver,
    select_road_height,
    settled,
    validate_timestep,
)


def _scenario_driver():
    return ScenarioDriver([[0, 0], [10, 0], [20, 0], [30, 0]], 2.8, 0.6)


def _advance_synthetic_plant(driver, speed, target, duration, dt=0.05):
    """Synthetic pedal plant, deliberately not a CARLA calibration fixture."""
    speeds, commands = [], []
    for _ in range(round(duration / dt)):
        command = driver.command([0, 0], 0, speed, target, dt_s=dt)
        acceleration = (
            4.0 * command["throttle"] - 6.0 * command["brake"] - 0.2 - 0.002 * speed**2
        )
        speed = max(0.0, speed + dt * acceleration)
        speeds.append(speed)
        commands.append(command)
    return speeds, commands


@pytest.mark.parametrize("target", [2.0, 10.0, 25.0, 28.0])
@pytest.mark.parametrize("dt", [0.02, 0.05, 0.1])
def test_scenario_driver_removes_speed_droop_with_drag_and_friction(target, dt):
    speeds, commands = _advance_synthetic_plant(_scenario_driver(), 0, target, 100, dt)
    assert max(abs(speed - target) for speed in speeds[-round(10 / dt) :]) < 0.1
    assert all(0 <= c["throttle"] <= 0.65 and 0 <= c["brake"] <= 0.8 for c in commands)
    assert all(c["throttle"] * c["brake"] == 0 for c in commands)


def test_scenario_driver_antiwindup_recovers_from_unreachable_speed():
    driver = _scenario_driver()
    speeds, _ = _advance_synthetic_plant(driver, 0, 100, 60)
    recovered, commands = _advance_synthetic_plant(driver, speeds[-1], 2, 40)
    assert commands[0]["throttle"] == 0
    assert commands[0]["brake"] == pytest.approx(0.8)
    assert max(abs(speed - 2) for speed in recovered[-200:]) < 0.1


def test_scenario_driver_stop_then_restart_does_not_retain_integral_throttle():
    driver = _scenario_driver()
    speeds, _ = _advance_synthetic_plant(driver, 0, 10, 60)
    stopped, commands = _advance_synthetic_plant(driver, speeds[-1], 0, 20)
    assert all(c["throttle"] == 0 for c in commands)
    assert stopped[-1] == 0
    restarted, _ = _advance_synthetic_plant(driver, 0, 2, 40)
    assert max(abs(speed - 2) for speed in restarted[-200:]) < 0.1


def test_scenario_driver_reset_matches_new_driver_and_default_timestep():
    driver = _scenario_driver()
    _advance_synthetic_plant(driver, 0, 10, 5)
    driver.command([25, 0], 0, 10, 10)
    driver.reset()
    assert driver.index == 0
    assert driver.command([0, 0], 0, 1, 2) == _scenario_driver().command(
        [0, 0], 0, 1, 2, dt_s=0.05
    )


@pytest.mark.parametrize("field", ["speed", "target_speed", "dt_s"])
@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_scenario_driver_rejects_invalid_speed_and_timestep(field, value):
    args = dict(position=[0, 0], yaw_deg=0, speed=1, target_speed=2, dt_s=0.05)
    args[field] = value
    with pytest.raises(ValueError):
        _scenario_driver().command(**args)


def test_scenario_driver_rejects_zero_timestep_without_mutating_state():
    driver = _scenario_driver()
    with pytest.raises(ValueError):
        driver.command([25, 0], 0, 1, 2, dt_s=0)
    assert driver.command([0, 0], 0, 1, 2) == _scenario_driver().command(
        [0, 0], 0, 1, 2
    )


def test_ground_selection_rejects_vehicle_and_wrong_road_layer():
    hits = [
        {"label": "Vehicles", "z_m": 5.0},
        {"label": "Roads", "z_m": 0.0},
        {"label": "Roads", "z_m": 4.2},
        {"label": "RoadLines", "z_m": 4.22},
    ]
    assert select_road_height(hits, 4.2, 0.3) == pytest.approx(4.21)
    assert select_road_height(hits, 2.0, 0.3) is None


def test_settling_uses_vertical_motion_not_absolute_actor_height():
    rows = [
        {
            "z_m": 55 + i * 0.0001,
            "vertical_speed_mps": 0.001,
            "pitch_deg": 0.2,
            "roll_deg": 0.1,
            "active": True,
        }
        for i in range(10)
    ]
    assert settled(rows, 10, 0.03, 0.005, 5)
    rows[-1]["vertical_speed_mps"] = 0.4
    assert not settled(rows, 10, 0.03, 0.005, 5)
    rows[-1]["vertical_speed_mps"] = 0
    rows[-1]["active"] = False
    assert not settled(rows, 10, 0.03, 0.005, 5)


def test_inconsistent_physics_substeps_are_rejected():
    with pytest.raises(ValueError, match="1 to 16"):
        validate_timestep(
            dict(
                synchronous_mode=True,
                fixed_delta_seconds=0.1,
                substepping=True,
                max_substep_delta_time=0.005,
                max_substeps=20,
            )
        )
    validate_timestep(
        dict(
            synchronous_mode=True,
            fixed_delta_seconds=0.1,
            substepping=True,
            max_substep_delta_time=0.01,
            max_substeps=10,
        )
    )
    with pytest.raises(ValueError, match="substep"):
        validate_timestep(
            dict(
                synchronous_mode=True,
                fixed_delta_seconds=0.1,
                substepping=True,
                max_substep_delta_time=0.01,
                max_substeps=5,
            )
        )


def test_control_batch_acknowledges_every_actor_without_issuing_world_tick(monkeypatch):
    import sys
    from types import SimpleNamespace
    from leader_following.sim.vehicle_physics import apply_vehicle_controls

    monkeypatch.setitem(
        sys.modules,
        "carla",
        SimpleNamespace(
            command=SimpleNamespace(
                ApplyVehicleControl=lambda actor, control: (actor, control)
            )
        ),
    )
    seen = []

    def batch(commands, do_tick):
        seen.append((commands, do_tick))
        return [SimpleNamespace(error=""), SimpleNamespace(error="blocked actor")]

    with pytest.raises(RuntimeError, match="blocked actor"):
        apply_vehicle_controls(
            SimpleNamespace(apply_batch_sync=batch), [(1, "go"), (2, "stop")]
        )
    assert seen == [([(1, "go"), (2, "stop")], False)]


def test_ground_selection_weights_each_ray_once_when_road_marking_duplicates():
    hits = [
        {"label": "Roads", "z_m": 9.244726, "x_m": 1.0, "y_m": 2.0},
        {"label": "Roads", "z_m": 9.188346, "x_m": 3.0, "y_m": 4.0},
        {"label": "RoadLines", "z_m": 9.188346, "x_m": 3.0, "y_m": 4.0},
        {"label": "Roads", "z_m": 1.0, "x_m": 3.0, "y_m": 4.0},
        {"label": "Vehicles", "z_m": 9.2, "x_m": 1.0, "y_m": 2.0},
    ]
    assert select_road_height(hits, 9.19, 0.5) == pytest.approx(9.216536)


def test_scripted_driver_actuator_authority_is_explicit_and_backward_compatible():
    points = [[0, 0], [10, 0], [20, 0], [30, 0]]
    legacy = ScenarioDriver(points, 2.8, 0.6)
    full = ScenarioDriver(points, 2.8, 0.6, maximum_throttle=1.0)
    assert legacy.command([0, 0], 0, 0, 28)["throttle"] == 0.65
    assert full.command([0, 0], 0, 0, 28)["throttle"] == 1.0
    assert full.command([0, 0], 0, 100, 0)["throttle"] == 0.0
    assert full.command([0, 0], 0, 100, 0)["brake"] == 0.8


@pytest.mark.parametrize("cap", [0.0, -1.0, 1.01, float("nan"), float("inf")])
def test_scripted_driver_rejects_invalid_throttle_authority(cap):
    with pytest.raises(ValueError, match="throttle"):
        ScenarioDriver([[0, 0], [10, 0]], 2.8, 0.6, maximum_throttle=cap)
