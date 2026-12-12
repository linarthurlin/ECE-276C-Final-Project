"""Observed Oracle is an isolated diagnostic history intervention."""

from dataclasses import replace
from pathlib import Path
import pytest
from leader_following.evaluation.live_oracle import ObservedOracleHistory
from leader_following.control.following import FollowingController
from leader_following.config import load_benchmark
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


def setup():
    c = FollowingController(
        load_benchmark(Path("configs/benchmark.toml")), "raw_matched"
    )
    a = c.history_adapter
    oracle = ObservedOracleHistory(
        "raw_matched",
        load_benchmark(Path("configs/benchmark.toml")),
        history_config=c.baseline.config.history,
        preview_time_s=a.preview_time_s,
        projection_radius_m=a.projection_radius_m,
    )
    observation = ObjectRuntimeObservation(
        EgoTelemetry(10, 1.0, 2.0, 0.0, 0.0, yaw_rate_interval_s=0.05, steering_is_actual=True),
        ObjectMeasurement(1.0, 1.0, 1, (10.3, 0.2), True, capture_frame=10),
    )
    return oracle, c.estimator.update(observation), observation.ego


def test_oracle_requires_current_aligned_label_and_preserves_latest_estimate():
    oracle, estimate, ego = setup()
    with pytest.raises(ValueError, match="aligned"):
        oracle.update(estimate, ego, dt=0.1)
    oracle.set_capture_label(10, 1.0, 1, (10.0, 0.0))
    latest = estimate.latest_filtered
    oracle.update(estimate, ego, dt=0.1)
    assert oracle._raw_positions[1.0] == (10.0, 0.0)
    assert estimate.raw.position_xy_m == (10.3, 0.2)
    assert estimate.latest_filtered is latest
    with pytest.raises(ValueError, match="aligned"):
        oracle.update(estimate, replace(ego, frame=11), dt=0.1)


def test_missing_measurements_cannot_gain_oracle_support():
    oracle, estimate, ego = setup()
    missing = replace(
        estimate, raw=replace(estimate.raw, position_xy_m=None), valid=False
    )
    oracle.set_capture_label(10, 1.0, 1, (10.0, 0.0))
    oracle.update(missing, ego, dt=0.1)
    assert not oracle._raw_positions


def test_oracle_uses_estimated_ego_frame_and_rejects_future_or_other_target():
    oracle, estimate, ego = setup()
    oracle.set_capture_label(10, 1.1, 1, (10.0, 0.0))
    with pytest.raises(ValueError, match="aligned"):
        oracle.update(estimate, ego, dt=0.1)
    oracle.set_capture_label(10, 1.0, 2, (10.0, 0.0))
    with pytest.raises(ValueError, match="aligned"):
        oracle.update(estimate, ego, dt=0.1)
    oracle.set_capture_label(10, 1.0, 1, (10.0, 0.0))
    oracle.update(replace(estimate, ego_odometry=(3.0, 4.0, 0.0)), ego, dt=0.1)
    assert oracle._raw_positions[1.0] == (13.0, 4.0)
