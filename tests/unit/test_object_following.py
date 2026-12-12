"""Formal controller consumes noisy objects and ego telemetry only."""

from dataclasses import fields
from pathlib import Path

import pytest

from leader_following.config import load_benchmark
from leader_following.control.following import FollowingController
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


def observation(frame, xy, *, track=1):
    t = frame * 0.1
    return ObjectRuntimeObservation(
        EgoTelemetry(frame, t, 0.0, 0.0, 0.0, yaw_rate_interval_s=0.1, steering_is_actual=True),
        ObjectMeasurement(t, t, track, xy, xy is not None, capture_frame=frame),
    )


def test_baseline_appends_raw_object_position_not_velocity_filter_output():
    controller = FollowingController(
        load_benchmark(Path("configs/benchmark.toml")), "baseline"
    )
    controller.step(observation(0, (13.0, 0.0)))
    result = controller.step(observation(1, (14.0, 0.2)))
    assert not result.used_fallback
    assert result.history[-1] == (14.0, 0.2)
    assert abs(result.command.steering) <= 0.38
    assert result.baseline_longitudinal.leader_speed_mps >= 0


def test_dropout_brakes_without_inserting_predicted_or_true_points():
    controller = FollowingController(
        load_benchmark(Path("configs/benchmark.toml")), "baseline"
    )
    before = controller.step(observation(0, (13.0, 0.0)))
    missing = controller.step(observation(1, None))
    assert missing.used_fallback
    assert missing.command.acceleration < 0
    assert missing.history == before.history


def test_new_target_clears_old_reference_history():
    controller = FollowingController(
        load_benchmark(Path("configs/benchmark.toml")), "baseline"
    )
    controller.step(observation(0, (13.0, 0.0)))
    result = controller.step(observation(1, (20.0, 1.0), track=2))
    assert result.history == ((20.0, 1.0),)


def test_runtime_fields_exclude_rgb_actor_and_labels():
    assert {f.name for f in fields(ObjectRuntimeObservation)} == {"ego", "measurement"}
    assert {f.name for f in fields(EgoTelemetry)} == {
        "frame",
        "timestamp",
        "follower_speed_mps",
        "follower_yaw_rate_rps",
        "steering",
        "follower_acceleration_mps2",
        "throttle",
        "brake",
        "yaw_rate_interval_s",
        "steering_is_actual",
    }


def test_no_fake_rtsnet_runtime_without_checkpoint():
    with pytest.raises(ValueError, match="not qualified"):
        FollowingController(
            load_benchmark(Path("configs/benchmark.toml")), "rtsnet_history"
        )


def test_no_truth_or_rgb_keyword_can_enter_step():
    controller = FollowingController(
        load_benchmark(Path("configs/benchmark.toml")), "baseline"
    )
    with pytest.raises(TypeError):
        controller.step(observation(0, (13.0, 0.0)), leader_truth=(12, 0))
