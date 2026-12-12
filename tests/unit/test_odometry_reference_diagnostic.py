"""Analytic checks for the offline reference-point diagnostic."""

import numpy as np
import pytest

from scripts.diagnose_odometry_reference import (
    integrate_body,
    load_source,
    reference_statistics,
    reconstruct_from_telemetry,
)


def reconstruct(times, speed, rate, steer=None, rear=1.25):
    return reconstruct_from_telemetry(
        np.asarray(times), np.asarray(speed), np.asarray(rate),
        np.zeros(len(times)) if steer is None else np.asarray(steer),
        rear_lever_m=rear, wheelbase_m=2.5,
    )


def test_line_uses_actual_irregular_intervals():
    times = np.array([7.0, 7.03, 7.11, 7.4, 8.0])
    models = reconstruct(times, np.full(5, 2.0), np.zeros(5))
    assert set(models) == {"current", "lever_gyro", "steer_beta", "lever_current_interval_gyro"}
    expected = np.column_stack((2 * (times - times[0]), np.zeros(5)))
    for result in models.values():
        np.testing.assert_allclose(result["xy"], expected, atol=1e-12)


def test_acceleration_trapezoid_is_exact_on_irregular_intervals():
    times = np.array([0.0, 0.07, 0.18, 0.6, 1.0])
    result = reconstruct(times, 1 + 2 * times, np.zeros(5))["current"]
    np.testing.assert_allclose(result["xy"][:, 0], times + times**2, atol=1e-12)


def test_circle_recovers_actor_origin_lateral_velocity_without_fitting():
    times = np.linspace(0, 4, 4001)
    rate = 0.3
    rear = 1.25
    longitudinal = 2.0
    lateral = rear * rate
    models = reconstruct(times, np.full(len(times), np.hypot(longitudinal, lateral)),
                         np.full(len(times), rate), rear=rear)
    yaw = rate * times
    truth = np.column_stack((
        longitudinal / rate * np.sin(yaw) + rear * (np.cos(yaw) - 1),
        longitudinal / rate * (1 - np.cos(yaw)) + rear * np.sin(yaw),
    ))
    np.testing.assert_allclose(models["lever_gyro"]["xy"], truth, atol=1e-7)
    assert np.linalg.norm(models["current"]["xy"][-1] - truth[-1]) > 1.0


def test_interval_gyro_is_not_retrapezoided_in_interval_counterfactual():
    times = np.array([0, 0.1, 0.3, 0.6])
    rate = np.array([0, 0.2, 0.5, 1.0])
    models = reconstruct(times, np.full(4, 2.0), rate)
    np.testing.assert_allclose(models["lever_current_interval_gyro"]["yaw"],
                               [0, 0.02, 0.12, 0.42])
    assert models["current"]["yaw"][-1] == pytest.approx(0.305)


def test_ground_truth_velocity_is_only_an_offline_judge_input():
    times = np.linspace(0, 2, 101)
    speed = np.full(101, 2.0)
    rate = np.full(101, 0.2)
    models = reconstruct(times, speed, rate)
    saved = {name: value["xy"].copy() for name, value in models.items()}
    yaw = rate * times
    truth = models["lever_gyro"]["xy"]
    first = reference_statistics(times, truth, yaw, np.ones((101, 2)), speed,
                                 rear_lever_m=1.25)
    second = reference_statistics(times, truth, yaw, np.full((101, 2), 10.0), speed,
                                  rear_lever_m=1.25)
    assert first["reported_velocity_vs_origin_difference"] != second["reported_velocity_vs_origin_difference"]
    for name, value in models.items():
        np.testing.assert_array_equal(value["xy"], saved[name])
    rerun = reconstruct(times, speed, rate)
    np.testing.assert_array_equal(rerun["lever_gyro"]["xy"], saved["lever_gyro"])


def test_body_integration_rejects_duplicate_time():
    with pytest.raises(ValueError, match="increasing"):
        integrate_body(np.array([0, 0]), np.ones(2), np.zeros(2), np.zeros(2))


def test_source_loader_rejects_nontraining_provenance_before_reading_files():
    with pytest.raises(ValueError, match="train"):
        load_source({"split": "validation", "manifest_path": "must-not-be-read"})


def test_rotating_velocity_reference_offset_is_measured_without_model_feedback():
    times = np.linspace(0, 4, 4001)
    rate = 0.3
    rear = 1.25
    offset = 0.5
    yaw = rate * times
    longitudinal = 2.0
    truth = np.column_stack((
        longitudinal / rate * np.sin(yaw) + rear * (np.cos(yaw) - 1),
        longitudinal / rate * (1 - np.cos(yaw)) + rear * np.sin(yaw),
    ))
    reported_lateral = (rear + offset) * rate
    reported_velocity = np.column_stack((
        longitudinal * np.cos(yaw) - reported_lateral * np.sin(yaw),
        longitudinal * np.sin(yaw) + reported_lateral * np.cos(yaw),
    ))
    result = reference_statistics(times, truth, yaw, reported_velocity,
                                  np.full(len(times), 2.0), rear_lever_m=rear)
    observed = result["reported_velocity_vs_origin_difference"]
    assert observed["lateral_difference_over_yaw_rate_median_m"] == pytest.approx(offset, abs=1e-6)
    assert result["speed_bins"][0]["origin_lateral_over_yaw_rate_diagnostic_m"] == pytest.approx(rear, abs=1e-6)


def test_rear_point_oracle_recovers_no_slip_circle_and_longitudinal_reference_invariance():
    import scripts.diagnose_odometry_reference as diagnostic

    times = np.linspace(0, 4, 4001)
    yaw = 0.3 * times
    rear = 1.25
    forward = 2.0
    outputs = []
    norms = []
    for offset in (0.0, 0.5):
        lateral = (rear + offset) * 0.3
        # CARLA right-positive Y and yaw, before conversion to local left axes.
        velocity = np.column_stack((forward * np.cos(yaw) - lateral * np.sin(yaw),
                                    -(forward * np.sin(yaw) + lateral * np.cos(yaw))))
        scalar = diagnostic.offline_forward_scalar_carla(velocity, -yaw)
        np.testing.assert_allclose(scalar, forward, atol=1e-12)
        outputs.append(diagnostic.reconstruct_rear_from_forward_scalar(
            times, scalar, np.full(len(times), 0.3), rear_lever_m=rear))
        norms.append(np.linalg.norm(velocity, axis=1))
    truth = np.column_stack((forward / 0.3 * np.sin(yaw) + rear * (np.cos(yaw) - 1),
                             forward / 0.3 * (1 - np.cos(yaw)) + rear * np.sin(yaw)))
    np.testing.assert_allclose(outputs[0]["xy"], truth, atol=1e-7)
    np.testing.assert_allclose(outputs[0]["xy"], outputs[1]["xy"], atol=1e-12)
    assert norms[1][0] > norms[0][0]


def test_rear_point_helper_uses_current_interval_gyro_and_irregular_time():
    import scripts.diagnose_odometry_reference as diagnostic

    output = diagnostic.reconstruct_rear_from_forward_scalar(
        np.array([0, 0.1, 0.3, 0.6]), np.full(4, 2.0),
        np.array([0, 0.2, 0.5, 1.0]), rear_lever_m=1.25)
    np.testing.assert_allclose(output["yaw"], [0, 0.02, 0.12, 0.42])


def test_extra_telemetry_oracle_is_opt_in_and_leaves_existing_metrics_unchanged():
    import scripts.diagnose_odometry_reference as diagnostic

    times = np.array([0.0, 0.05, 0.1, 0.15])
    source = {
        "observations": [{"timestamp_s": float(t), "follower_speed_mps": 2.0,
                          "follower_yaw_rate_rps": 0.0, "steering": 0.0} for t in times],
        "physics": [{"ego": {"yaw_deg": 0.0, "position_xyz_m": [2 * t, 0.0, 0.0],
                              "velocity_xyz_mps": [2.0, 0.0, 0.0]}} for t in times],
        "manifest": {"episode": "analytic-train", "provenance": {}},
        "physical_source_manifest": "analytic", "physical_source_manifest_sha256": "fixed",
        "dataset_manifest_sha256": "fixed", "raw_sha256": {},
    }
    kwargs = dict(index=0, expected_rmse_m=0, rear_lever_m=1.25, wheelbase_m=2.5)
    original = diagnostic.diagnose_source(source, **kwargs)
    extra = diagnostic.diagnose_source(source, include_forward_scalar_oracle=True, **kwargs)
    name = "rear_forward_scalar_extra_telemetry_oracle"
    assert name not in original["translation_rmse_m"]
    assert extra["extra_telemetry_oracle"]["classification"] == "OFFLINE_ORACLE_EXTRA_TELEMETRY_DEFINITION"
    assert extra["translation_rmse_m"][name] == pytest.approx(0.0)
    for key in ("translation_rmse_m", "translation_final_error_m", "yaw_rmse_rad"):
        for model, value in original[key].items():
            assert extra[key][model] == value
