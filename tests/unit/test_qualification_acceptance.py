import pytest

from leader_following.evaluation.qualification_acceptance import (
    _preroll_stream_hash,
    _qualification_checks,
)


def _config():
    return {
        "simulator": {"fixed_delta_seconds": 0.1},
        "controller": {"deadline_seconds": 0.04},
        "physics_qualification": {"settle_window_s": 1.0},
        "limits": {"steering_max_rad": 0.38},
        "straight_qualification": {
            "scoring_duration_s": 25.0,
            "minimum_scoring_progress_m": 25.0,
            "minimum_physical_clearance_m": 1.0,
            "maximum_fallback_fraction": 0.1,
            "maximum_steering_saturation_fraction": 0.1,
            "maximum_ground_height_deviation_m": 0.15,
        },
    }


def _valid_inputs():
    config = _config()
    rows = [
        {
            "phase": "scoring",
            "controller": {
                "used_fallback": False,
                "steering_request_rad": 0.0,
            },
            "observer": {
                "physical": {
                    name: {
                        "active": True,
                        "z_m": 0.0,
                        "ground": {"height_m": 0.0},
                        "origin_above_road_m": 0.0,
                    }
                    for name in ("ego", "leader")
                },
                "body_rectangles": {"ego": [0, 0, 0, 1, 1], "leader": [5, 0, 0, 1, 1]},
            },
        }
        for _ in range(250)
    ]
    manifest = {
        "method": "baseline",
        "parity_hash": "scenario-hash",
        "acquisition": {
            "outcome": "ready",
            "handoff_frame": 151,
            "handoff_timestamp": 15.1,
        },
        "fixed_horizon_completed": True,
        "expected_scoring_frames": 250,
        "scoring_frames": 250,
        "outcome": "horizon_reached",
        "collision_sensor_enabled": True,
        "collisions": [],
    }
    metrics = {
        "fixed_horizon_completed": True,
        "scoring_frames": 250,
        "scoring_duration_s": 25.0,
        "route_progress_m": 30.0,
        "minimum_physical_clearance_m": 2.0,
        "physical_clearance_valid_frames": 250,
        "fallback_frames": 0,
        "computation_latency_p95_ms": 10.0,
    }
    settling = [
        {name: {"z_m": 0.0, "active": True} for name in ("ego", "leader")}
        for _ in range(10)
    ]
    pre_roll_rows = [
        {
            "phase": "pre_roll",
            "observer": {
                "physical": {
                    name: {"ground": {"height_m": 0.0}} for name in ("ego", "leader")
                }
            },
        }
        for _ in range(10)
    ]
    return config, manifest, metrics, rows, settling, pre_roll_rows


def test_full_controller_deadline_cannot_be_hidden_by_neural_only_latency():
    config, manifest, metrics, rows, settling, pre_roll = _valid_inputs()
    metrics["computation_latency_p95_ms"] = 55.0
    checks = _qualification_checks(manifest, metrics, rows, settling, pre_roll, config)
    assert checks["controller_deadline_p95"]["status"] == "FAIL"


def test_early_stop_does_not_pass_even_when_position_rmse_is_low():
    config, manifest, metrics, rows, settling, pre_roll = _valid_inputs()
    manifest.update(
        fixed_horizon_completed=False,
        scoring_frames=20,
        outcome="collision",
        collisions=[35],
    )
    metrics.update(
        fixed_horizon_completed=False,
        scoring_frames=20,
        scoring_duration_s=2.0,
        route_progress_m=1.0,
        pose_position_rmse_m=0.001,
    )

    checks = _qualification_checks(
        manifest, metrics, rows[:20], settling, pre_roll, config
    )

    assert checks["fixed_horizon"]["status"] == "FAIL"
    assert checks["minimum_progress"]["status"] == "FAIL"
    assert checks["zero_collision"]["status"] == "FAIL"


def test_unknown_physical_clearance_fails_instead_of_being_ignored():
    config, manifest, metrics, rows, settling, pre_roll = _valid_inputs()
    metrics["minimum_physical_clearance_m"] = None
    metrics["physical_clearance_valid_frames"] = 0

    checks = _qualification_checks(manifest, metrics, rows, settling, pre_roll, config)

    assert checks["minimum_physical_clearance"]["status"] == "FAIL"
    assert "unknown" in checks["minimum_physical_clearance"]["reason"]


def test_unknown_ground_samples_fail_both_ground_and_height_acceptance():
    config, manifest, metrics, rows, settling, pre_roll = _valid_inputs()
    rows[0]["observer"]["physical"]["leader"]["ground"]["height_m"] = None

    checks = _qualification_checks(manifest, metrics, rows, settling, pre_roll, config)

    assert checks["all_ground_known"]["status"] == "FAIL"
    assert checks["ground_relative_height"]["status"] == "FAIL"


def test_common_preroll_hash_ignores_frame_clock_and_method_diagnostics():
    row = {
        "phase": "pre_roll",
        "observation": {
            "frame": 100,
            "timestamp": 15.0,
            "follower_speed_mps": 2.0,
            "throttle": 0.4,
        },
        "measurement": {
            "capture_frame": 100,
            "measurement_timestamp": 15.0,
            "available_timestamp": 15.0,
            "relative_position_xy": [12.0, 0.1],
            "valid": True,
        },
        "observer": {
            "physical": {
                "ego": {
                    "actor_id": 1,
                    "position_xyz_m": [1.0, 2.0, 0.0],
                    "z_m": 0.0,
                    "velocity_xyz_mps": [2.0, 0.0, 0.0],
                    "applied_control": {"throttle": 0.4, "brake": 0.0},
                    "ground": {"height_m": 0.0, "road_id": 2},
                }
            }
        },
        "controller": {"status": "raw", "history_revision": 1},
    }
    paired = {
        **row,
        "observation": {**row["observation"], "frame": 900, "timestamp": 51.0},
        "measurement": {
            **row["measurement"],
            "capture_frame": 900,
            "measurement_timestamp": 51.0,
            "available_timestamp": 51.0,
        },
        "observer": {
            "physical": {
                "ego": {
                    **row["observer"]["physical"]["ego"],
                    "actor_id": 99,
                }
            }
        },
        "controller": {"status": "classical_rts", "history_revision": 8},
    }

    assert _preroll_stream_hash([row]) == _preroll_stream_hash([paired])
    changed = {
        **paired,
        "observer": {
            "physical": {
                "ego": {
                    **paired["observer"]["physical"]["ego"],
                    "position_xyz_m": [1.1, 2.0, 0.0],
                }
            }
        },
    }
    assert _preroll_stream_hash([row]) != _preroll_stream_hash([changed])


def test_common_preroll_hash_binds_gyro_sampling_and_preserves_legacy_identity():
    legacy = {"phase": "pre_roll", "observation": {}}
    explicit_legacy = {"phase": "pre_roll", "observation": {"yaw_rate_interval_s": 0.0}}
    interval = {"phase": "pre_roll", "observation": {"yaw_rate_interval_s": 0.05}}
    assert _preroll_stream_hash([legacy]) == _preroll_stream_hash([explicit_legacy])
    assert _preroll_stream_hash([legacy]) != _preroll_stream_hash([interval])


def test_common_preroll_hash_distinguishes_actual_wheels_from_command_proxy():
    legacy = {"phase": "pre_roll", "observation": {"steering": 0.1}}
    explicit = {**legacy, "observation": {"steering": 0.1, "steering_is_actual": False}}
    actual = {**legacy, "observation": {"steering": 0.1, "steering_is_actual": True}}
    assert _preroll_stream_hash([legacy]) == _preroll_stream_hash([explicit])
    assert _preroll_stream_hash([legacy]) != _preroll_stream_hash([actual])


@pytest.mark.parametrize("method", ["rtsnet_history", "rtsnet_ltv_mpc"])
@pytest.mark.parametrize(
    "neural_frames,status", [(225, "PASS"), (224, "FAIL"), (0, "FAIL")]
)
def test_both_neural_methods_require_qualified_history_coverage(
    method, neural_frames, status
):
    config, manifest, metrics, rows, settling, pre_roll = _valid_inputs()
    manifest["method"] = method
    for row in rows[:neural_frames]:
        row["controller"]["history_diagnostics"] = {"predictor": {"status": "rtsnet"}}
    checks = _qualification_checks(manifest, metrics, rows, settling, pre_roll, config)
    assert checks["neural_history_coverage"]["status"] == status
    assert checks["neural_history_coverage"]["observed"] == neural_frames / 250


def test_scenario_acceptance_overrides_apply_to_neural_coverage_and_safety():
    config, manifest, metrics, rows, settling, pre_roll = _valid_inputs()
    manifest.update(
        method="rtsnet_ltv_mpc",
        acceptance_criteria={
            "maximum_fallback_fraction": 0.02,
            "minimum_physical_clearance_m": 3.0,
        },
    )
    for row in rows[:244]:
        row["controller"]["history_diagnostics"] = {"predictor": {"status": "rtsnet"}}
    checks = _qualification_checks(manifest, metrics, rows, settling, pre_roll, config)
    assert checks["neural_history_coverage"]["status"] == "FAIL"
    assert checks["minimum_physical_clearance"]["status"] == "FAIL"
    assert "98%" in checks["neural_history_coverage"]["required"]
