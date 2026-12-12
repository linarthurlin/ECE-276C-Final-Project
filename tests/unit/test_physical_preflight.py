"""Analytic observer fixtures, with no simulator or native CARLA dependency."""

import math

import numpy as np
import pytest

from leader_following.sim.physical_preflight import (
    analyze_velocity_reference,
    summarize_speed_tracking,
)


def _speed_rows(duration=10.0, speed=10.0, dt=0.1):
    return [
        {
            "timestamp_s": float(t),
            "speed_mps": speed,
            "throttle": 0.3,
            "brake": 0.0,
            "phase": "tracking",
        }
        for t in np.arange(0, duration + dt / 2, dt)
    ]


def _motion_rows(offset=(0.6, -0.2), *, variable=False, translation=False):
    rows = []
    for t in np.linspace(0, 8, 801):
        # Numeric CARLA XY: x-forward/y-right and positive yaw rotates x toward y.
        yaw = 0.2 * t + (0.025 * t**2 if variable else 0)
        omega = 0.2 + (0.05 * t if variable else 0)
        if translation:
            yaw, omega = 0.0, 0.0
            position = np.array([3 * t, -t])
            origin_velocity = np.array([3.0, -1.0])
        else:
            position = 15 * np.array([math.cos(yaw), math.sin(yaw)])
            origin_velocity = 15 * omega * np.array([-math.sin(yaw), math.cos(yaw)])
        rotation = np.array(
            [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        )
        world_offset = rotation @ offset
        native_velocity = origin_velocity + omega * np.array(
            [-world_offset[1], world_offset[0]]
        )
        rows.append(
            {
                "timestamp_s": float(t),
                "position_carla_xyz_m": [*position, 0.0],
                "velocity_carla_xyz_m": [*native_velocity, 0.0],
                "rotation_carla_deg": [0.0, math.degrees(yaw), 0.0],
                "angular_velocity_carla_degps": [0.0, 0.0, math.degrees(omega)],
            }
        )
    return rows


def test_speed_requires_complete_hold_even_if_every_sample_is_perfect():
    result = summarize_speed_tracking(_speed_rows(4.9), 10)
    assert result["status"] == "INCOMPLETE"
    assert result["settling"]["hold_progress"] == pytest.approx(0.98)
    assert not result["settling"]["settled"]
    assert summarize_speed_tracking([], 10)["status"] == "INCOMPLETE"


def test_speed_reports_settling_only_after_full_terminal_hold():
    rows = _speed_rows()
    for row in rows:
        if row["timestamp_s"] < 2:
            row["speed_mps"] = 8
    result = summarize_speed_tracking(rows, 10)
    assert result["status"] == "PASS"
    assert result["settling"]["time_s"] == pytest.approx(2)
    assert result["last_hold"]["max_abs_error_mps"] == 0
    assert result["sample_count"] == 101


def test_speed_long_tracking_fails_and_reports_saturation():
    rows = _speed_rows(speed=9.7)
    for row in rows:
        row["throttle"] = 1
    result = summarize_speed_tracking(rows, 10)
    assert result["status"] == "FAIL"
    assert result["last_hold"]["rmse_error_mps"] == pytest.approx(0.3)
    assert result["saturation"]["throttle_count"] == len(rows)
    assert result["saturation"]["any_fraction"] == 1
    assert result["settling"]["time_s"] is None


def test_coast_and_brake_cannot_complete_a_short_tracking_hold():
    rows = _speed_rows(4)
    rows += [
        dict(row, timestamp_s=row["timestamp_s"] + 4.1, phase="coast")
        for row in _speed_rows(6)
    ]
    assert summarize_speed_tracking(rows, 10)["status"] == "INCOMPLETE"


def test_last_hold_checks_all_samples_not_only_endpoint_or_average():
    rows = _speed_rows()
    rows[75]["speed_mps"] = 10.3
    assert summarize_speed_tracking(rows, 10)["status"] == "FAIL"


@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("offset", [(0.6, -0.2), (0.0, 0.0), (-0.4, 0.7)])
def test_analytic_circle_recovers_body_offset_with_raw_carla_signs(offset, variable):
    result = analyze_velocity_reference(_motion_rows(offset, variable=variable))
    assert result["status"] == "FIT"
    assert result["fit_rank"] == 2
    assert result["r_body_m"] == pytest.approx(offset, abs=2e-4)
    assert result["corrected_residual_rmse_mps"] < 1e-4
    assert result["sample_count"] == 799
    assert result["samples"][0]["timestamp_s"] == pytest.approx(0.01)
    assert result["samples"][-1]["timestamp_s"] == pytest.approx(7.99)
    assert result["analysis_role"] == "OFFLINE_OBSERVER_DIAGNOSTIC"
    assert result["actual_velocity_point"] == "UNPROVEN"
    assert result["runtime_correction_adopted"] is False
    assert "point" in " ".join(result["limitations"]).lower()
    closure = result["integrated_displacement_closure"]["endpoint_trapezoid"]
    assert closure["fit_rank"] == 2
    assert closure["r_body_m"] == pytest.approx(offset, abs=2e-4)
    assert closure["corrected_displacement_rmse_m"] < 1e-6


def test_rotation_uses_body_axes_at_each_aligned_timestamp():
    result = analyze_velocity_reference(_motion_rows((0.6, -0.2)))
    for sample in result["samples"][::100]:
        assert sample["residual_body_mps"] == pytest.approx([0.04, 0.12], abs=3e-6)
    assert result["yaw_rate_comparison"]["rmse_radps"] < 1e-10


def test_translation_only_is_insufficient_and_never_offset_pass():
    result = analyze_velocity_reference(_motion_rows(translation=True))
    assert result["status"] == "INSUFFICIENT"
    assert result["fit_rank"] == 0
    assert result["r_body_m"] is None
    assert result["corrected_residual_rmse_mps"] is None
    assert result["raw_residual_rmse_mps"] < 1e-10
    assert result["integrated_displacement_closure"]["endpoint_trapezoid"][
        "status"
    ] == ("INSUFFICIENT")


def test_displacement_closure_exposes_integration_phase_sensitivity():
    result = analyze_velocity_reference(_motion_rows(variable=True))
    closure = result["integrated_displacement_closure"]
    assert closure["endpoint_trapezoid"]["r_body_m"] != pytest.approx(
        closure["right_endpoint"]["r_body_m"], abs=1e-3
    )
    assert "timing" in " ".join(result["limitations"]).lower()


def test_nonuniform_timestamps_use_three_point_aligned_derivative():
    rows = _motion_rows()[::3]
    rows = [row for i, row in enumerate(rows) if i % 4 != 1]
    result = analyze_velocity_reference(rows)
    assert result["r_body_m"] == pytest.approx([0.6, -0.2], abs=0.002)
    assert result["corrected_residual_rmse_mps"] < 0.001


def test_tilted_samples_and_their_derivative_support_are_excluded():
    rows = _motion_rows()
    rows[400]["rotation_carla_deg"][0] = 3.1
    result = analyze_velocity_reference(rows)
    assert result["sample_count"] == 796
    assert result["excluded_tilt_support_count"] == 3
    for row in rows:
        row["rotation_carla_deg"][2] = 4
    result = analyze_velocity_reference(rows)
    assert result["status"] == "INSUFFICIENT"
    assert result["sample_count"] == 0


@pytest.mark.parametrize(
    "field",
    [
        "timestamp_s",
        "position_carla_xyz_m",
        "velocity_carla_xyz_m",
        "rotation_carla_deg",
        "angular_velocity_carla_degps",
    ],
)
def test_nonfinite_native_samples_are_rejected(field):
    rows = _motion_rows()[:5]
    if field == "timestamp_s":
        rows[2][field] = float("nan")
    else:
        rows[2][field][1] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        analyze_velocity_reference(rows)


@pytest.mark.parametrize(
    "analyzer,fixture",
    [
        (analyze_velocity_reference, _motion_rows),
        (lambda rows: summarize_speed_tracking(rows, 10), _speed_rows),
    ],
)
@pytest.mark.parametrize("timestamp", [0.0, 0.01])
def test_duplicate_or_misaligned_timestamps_are_rejected(analyzer, fixture, timestamp):
    rows = fixture()[:5]
    rows[2]["timestamp_s"] = timestamp
    with pytest.raises(ValueError, match="increasing"):
        analyzer(rows)


@pytest.mark.parametrize(
    "field,value", [("speed_mps", float("nan")), ("throttle", 1.1), ("brake", -0.1)]
)
def test_invalid_speed_samples_are_rejected(field, value):
    rows = _speed_rows()
    rows[3][field] = value
    with pytest.raises(ValueError):
        summarize_speed_tracking(rows, 10)


def test_insufficient_velocity_samples_return_no_fitted_point():
    result = analyze_velocity_reference(_motion_rows()[:2])
    assert result["status"] == "INSUFFICIENT"
    assert result["r_body_m"] is None


def test_speed_does_not_invent_a_full_hold_between_samples():
    rows = _speed_rows()
    rows[50]["timestamp_s"] = 4.99
    rows[50]["speed_mps"] = 10.21
    result = summarize_speed_tracking(rows, 10)
    assert result["status"] == "FAIL"
    assert not result["settling"]["settled"]


def test_rotating_positions_without_native_yaw_excitation_cannot_fit_closure():
    rows = _motion_rows()
    for row in rows:
        row["angular_velocity_carla_degps"][2] = 0
    result = analyze_velocity_reference(rows)
    assert result["status"] == "INSUFFICIENT"
    assert result["integrated_displacement_closure"]["endpoint_trapezoid"][
        "status"
    ] == ("INSUFFICIENT")


def test_vector_length_and_noncontiguous_tracking_are_rejected():
    rows = _motion_rows()[:5]
    rows[2]["velocity_carla_xyz_m"] = [1, 2]
    with pytest.raises(ValueError, match="three"):
        analyze_velocity_reference(rows)
    rows = _speed_rows()
    rows[3]["phase"] = "coast"
    with pytest.raises(ValueError, match="contiguous"):
        summarize_speed_tracking(rows, 10)


def test_outputs_are_json_serializable_and_do_not_mutate_input():
    import copy
    import json

    rows = _motion_rows()
    original = copy.deepcopy(rows)
    result = analyze_velocity_reference(rows)
    json.dumps(result, allow_nan=False)
    json.dumps(summarize_speed_tracking(_speed_rows(), 10), allow_nan=False)
    assert rows == original


def test_wrapped_pose_yaw_preserves_aligned_velocity_and_yaw_rate():
    rows = _motion_rows(variable=True)
    for row in rows:
        yaw = row["rotation_carla_deg"][1]
        row["rotation_carla_deg"][1] = (yaw + 180) % 360 - 180
    result = analyze_velocity_reference(rows)
    assert result["r_body_m"] == pytest.approx([0.6, -0.2], abs=2e-4)
    assert result["yaw_rate_comparison"]["rmse_radps"] < 1e-10


def test_negative_yaw_excitation_preserves_numeric_carla_cross_sign():
    rows = _motion_rows()
    for row in rows:
        row["position_carla_xyz_m"][1] *= -1
        row["velocity_carla_xyz_m"][1] *= -1
        row["rotation_carla_deg"][1] *= -1
        row["angular_velocity_carla_degps"][2] *= -1
    result = analyze_velocity_reference(rows)
    assert result["status"] == "FIT"
    assert result["r_body_m"] == pytest.approx([0.6, 0.2], abs=2e-4)


@pytest.mark.parametrize(
    "options",
    [
        {"hold_duration_s": 0},
        {"hold_duration_s": float("inf")},
        {"tolerance_mps": -0.1},
    ],
)
def test_invalid_speed_requirements_are_rejected(options):
    with pytest.raises(ValueError):
        summarize_speed_tracking(_speed_rows(), 10, **options)
