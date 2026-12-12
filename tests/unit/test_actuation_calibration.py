"""Calibration rejects mixed transmission/kinematic regimes before fitting."""

import pytest

from leader_following.evaluation.actuation_calibration import (
    summarize_pulse,
    fit_models,
)


def pulse(throttle=0.5, brake=0.0, speed=10.0, gear=2, role="fit"):
    a = 5 * throttle - 20 * brake - 1
    return [
        dict(
            frame=i,
            timestamp_s=i * 0.01,
            phase="pulse",
            pulse_elapsed_s=i * 0.01,
            speed_mps=speed + a * i * 0.01,
            gear=gear,
            steer=0.0,
            front_wheel_angle_rad=0.0,
            angular_velocity_carla_degps=[0, 0, 0],
            throttle=throttle,
            brake=brake,
            requested_control={"throttle": throttle, "brake": brake},
            position_carla_xyz_m=[0, 0, 0.4],
        )
        for i in range(66)
    ]


def test_speed_derivatives_use_matching_ticks_not_target_speed():
    result = summarize_pulse(pulse(), target_mps=10, role="fit")
    assert result["status"] == "PASS"
    assert result["acceleration_mean_mps2"] == pytest.approx(1.5)
    assert result["count"] >= 10


@pytest.mark.parametrize(
    "change", ["shift", "neutral", "stopped", "curve", "wheel", "time", "applied"]
)
def test_unqualified_pulses_are_rejected(change):
    rows = pulse()
    for row in rows:
        if change == "neutral":
            row["gear"] = 0
        if change == "stopped":
            row["speed_mps"] = 0
        if change == "curve":
            row["angular_velocity_carla_degps"][2] = 2
        if change == "wheel":
            row["front_wheel_angle_rad"] = 0.02
        if change == "time":
            row["timestamp_s"] = 0
        if change == "applied":
            row["throttle"] = 0.1
        if change == "shift" and row["frame"] >= 20:
            row["gear"] = 3
    result = summarize_pulse(rows, target_mps=10, role="fit")
    assert result["status"] == "REJECT"


def summaries(speed=10):
    values = []
    for role, t, b in [
        ("fit", 0, 0),
        ("fit", 0.3, 0),
        ("fit", 0.5, 0),
        ("fit", 0.7, 0),
        ("fit", 0, 0.05),
        ("fit", 0, 0.1),
        ("validation", 0.4, 0),
        ("validation", 0, 0.075),
    ]:
        item = summarize_pulse(pulse(t, b, speed=speed), target_mps=speed, role=role)
        values.append(item)
    return values


def test_exact_affine_model_and_independent_validation():
    result = fit_models(summaries(), expected_speeds=(10,))
    assert result["status"] == "PASS"
    model = result["models"][0]
    assert model["throttle_gain_mps2"] == pytest.approx(5)
    assert model["brake_gain_mps2"] == pytest.approx(20)
    assert model["drag_mps2"] == pytest.approx(1)


def test_rejected_or_missing_speed_and_failed_validation_prevent_release():
    assert fit_models(summaries(), expected_speeds=(2, 10))["status"] == "REJECT"
    rows = summaries()
    rows[-1]["acceleration_mean_mps2"] += 0.5
    assert fit_models(rows, expected_speeds=(10,))["status"] == "REJECT"
    rows = summaries()
    rows[1]["status"] = "REJECT"
    assert fit_models(rows, expected_speeds=(10,))["status"] == "REJECT"


def test_same_speed_multi_gear_cannot_be_presented_as_one_qualified_model():
    rows = summaries()
    rows[-1]["gear"] = 3
    assert fit_models(rows, expected_speeds=(10,))["status"] == "REJECT"


def test_shift_after_fit_window_still_excludes_its_preceding_margin():
    rows = pulse()
    for row in rows:
        if row["frame"] >= 40:
            row["gear"] = 3
    assert summarize_pulse(rows, target_mps=10, role="fit")["status"] == "REJECT"


def test_native_recipe_is_bounded_and_validation_pedals_are_not_fitted():
    from scripts.diagnostics.run_actuation_calibration import pulse_cases

    cases = pulse_cases()
    assert len(cases) == 32
    assert len({c["id"] for c in cases}) == 32
    for speed in (2, 10, 25, 28):
        selected = [c for c in cases if c["target_mps"] == speed]
        fit = {(c["throttle"], c["brake"]) for c in selected if c["role"] == "fit"}
        validation = {
            (c["throttle"], c["brake"]) for c in selected if c["role"] == "validation"
        }
        assert len(fit) == 6 and len(validation) == 2 and not fit & validation
        assert all(
            0 <= c["throttle"] <= 1
            and 0 <= c["brake"] <= 1
            and not (c["throttle"] and c["brake"])
            for c in selected
        )


@pytest.mark.parametrize("field", ["wheel", "yaw", "pedal", "requested", "speed"])
def test_nonfinite_raw_physics_never_passes_quality_gate(field):
    rows = pulse()
    for row in rows:
        if field == "wheel":
            row["front_wheel_angle_rad"] = float("nan")
        if field == "yaw":
            row["angular_velocity_carla_degps"][2] = float("nan")
        if field == "pedal":
            row["throttle"] = float("nan")
        if field == "requested":
            row["requested_control"]["throttle"] = float("nan")
        if field == "speed":
            row["speed_mps"] = float("nan")
    assert summarize_pulse(rows, target_mps=10, role="fit")["status"] == "REJECT"


@pytest.mark.parametrize("index", [0, 1, -2, -1])
def test_nonfinite_summaries_never_pass_model_gate(index):
    rows = summaries()
    rows[index]["acceleration_mean_mps2"] = float("nan")
    assert fit_models(rows, expected_speeds=(10,))["status"] == "REJECT"


def test_setup_failure_retains_error_receipt_without_starting_carla(
    tmp_path, monkeypatch
):
    import json
    import sys
    from types import SimpleNamespace
    from pathlib import Path
    from scripts.diagnostics import run_actuation_calibration as runner
    from leader_following.sim import offscreen_smoke

    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace())
    monkeypatch.setattr(
        runner, "calibration_route", lambda: {"xyz": [[0, 0, 0], [400, 0, 0]]}
    )

    def fail(*args):
        raise RuntimeError("injected smoke failure")

    monkeypatch.setattr(offscreen_smoke, "verify_offscreen_smoke", fail)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="smoke failure"):
        runner.run(Path("configs/benchmark.toml"), output, speeds=(2,))
    receipt = json.loads((output / "run.json").read_text())
    assert receipt["status"] == "FAILED_SETUP" and not receipt["server_started"]


def test_existing_output_is_never_claimed_or_modified(tmp_path):
    from pathlib import Path
    from scripts.diagnostics import run_actuation_calibration as runner

    with pytest.raises(FileExistsError):
        runner.run(Path("configs/benchmark.toml"), tmp_path)
    assert not (tmp_path / "run.json").exists()


def test_mapped_hold_requires_full_five_seconds_within_original_speed_tolerance():
    from scripts.diagnostics.run_actuation_calibration import summarize_mapped_hold

    rows = [
        dict(
            timestamp_s=i * 0.01,
            phase="tracking",
            speed_mps=10.0,
            throttle=0.6,
            brake=0.0,
        )
        for i in range(516)
    ]
    assert summarize_mapped_hold(rows, 10)["status"] == "PASS"
    assert summarize_mapped_hold(rows[:100], 10)["status"] == "INCOMPLETE"
    rows[-1]["speed_mps"] = 9.79
    assert summarize_mapped_hold(rows, 10)["status"] == "FAIL"
