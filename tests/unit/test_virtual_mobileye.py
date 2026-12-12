from dataclasses import FrozenInstanceError, fields, replace
from math import atan2, cos, hypot, pi, sin

import numpy as np
import pytest

from leader_following.sensors.virtual_mobileye import (
    ObjectMeasurement,
    PlanarPose,
    SensorProfile,
    SensorTruth,
    VirtualMobileye,
)


CLEAN = SensorProfile(
    fov_degrees=38.0,
    range_std_base_m=0.0,
    range_std_per_m=0.0,
    bearing_std_rad=0.0,
    rho=0.0,
    range_bias_fraction=0.0,
    dropout_probability=0.0,
)
ORIGIN = PlanarPose(0.0, 0.0, 0.0)


def test_formal_sensor_configuration_and_defaults_use_90_degree_horizontal_fov():
    from pathlib import Path
    from leader_following.config import load_benchmark, sensor_profile

    profile = sensor_profile(load_benchmark(Path("configs/benchmark.toml")))
    assert profile.fov_degrees == 90.0
    assert profile.period_s == 0.05
    assert SensorProfile().fov_degrees == 90.0
    assert SensorProfile().period_s == 0.05


@pytest.mark.parametrize(
    "angle,visible", [(-45.0, True), (45.0, True), (-45.01, False), (45.01, False)]
)
def test_wide_sensor_boundaries_and_invalid_truth_isolation(angle, visible):
    profile = replace(CLEAN, fov_degrees=90.0)
    x, y = 10 * cos(angle * pi / 180), 10 * sin(angle * pi / 180)
    result = VirtualMobileye(profile, seed=4).sample(truth_at(x, y))
    assert result.valid is visible
    assert (result.relative_position_xy is not None) is visible


def test_fov_migration_keeps_noise_rng_and_extrinsics_identical_when_both_visible():
    narrow = replace(
        CLEAN, range_std_base_m=0.1, rho=0.7, sensor_x_m=1.0, sensor_y_m=0.2
    )
    wide = replace(narrow, fov_degrees=90.0)
    first, second = VirtualMobileye(narrow, seed=276), VirtualMobileye(wide, seed=276)
    for i in range(8):
        truth = truth_at(12.0, 0.5, timestamp=i * 0.05, frame=i)
        assert first.sample(truth) == second.sample(truth)


def truth_at(x=10.0, y=0.0, *, timestamp=0.0, frame=1, ego=ORIGIN, track_id=7):
    return SensorTruth(timestamp, frame, ego, PlanarPose(x, y, 0.0), track_id)


def test_left_positive_ego_coordinates_with_rotated_ego_and_sensor():
    mounted = replace(CLEAN, sensor_x_m=1.0, sensor_y_m=3.0, sensor_yaw_rad=pi / 2)
    truth = truth_at(8.0, 31.0, ego=PlanarPose(20.0, 30.0, pi / 2))

    measurement = VirtualMobileye(mounted, seed=5).sample(truth)

    assert measurement.valid
    assert measurement.relative_position_xy == pytest.approx((1.0, 12.0))
    assert measurement.frame_id == "ego_actor_origin_xy_left"
    assert measurement.reference_point == "leader_actor_origin"


@pytest.mark.parametrize(
    ("x", "y", "expected_valid"),
    [
        (0.5, 0.0, True),
        (0.49, 0.0, False),
        (100.0, 0.0, True),
        (100.01, 0.0, False),
        (-10.0, 0.0, False),
        (10.0 * cos(19 * pi / 180), 10.0 * sin(19 * pi / 180), True),
        (10.0 * cos(20 * pi / 180), -10.0 * sin(20 * pi / 180), False),
    ],
)
def test_sensor_visibility_bounds_are_inclusive(x, y, expected_valid):
    measurement = VirtualMobileye(CLEAN, seed=0).sample(truth_at(x, y))

    assert measurement.valid is expected_valid
    if expected_valid:
        assert measurement.relative_position_xy == pytest.approx((x, y))
    else:
        assert measurement.relative_position_xy is None


def test_visibility_range_uses_sensor_origin():
    mounted = replace(CLEAN, sensor_x_m=1.0)

    measurement = VirtualMobileye(mounted, seed=0).sample(truth_at(1.49))

    assert not measurement.valid
    assert measurement.relative_position_xy is None


def test_range_and_bearing_bias_apply_in_sensor_frame():
    mounted = replace(
        CLEAN,
        sensor_x_m=1.0,
        sensor_y_m=-2.0,
        sensor_yaw_rad=pi / 2,
        range_bias_fraction=0.2,
        bearing_bias_rad=pi / 2 + 2 * pi,
    )

    measurement = VirtualMobileye(mounted, seed=0).sample(truth_at(1.0, 8.0))

    assert measurement.valid
    assert measurement.relative_position_xy == pytest.approx((-11.0, -2.0))


@pytest.mark.parametrize("range_std", [200.0, 1.7e308])
def test_negative_or_nonfinite_noisy_range_has_no_fallback(range_std):
    # Seed 3 starts with a positive Gaussian greater than two. A negative
    # range uses the negative Gaussian from seed 4, which starts below -0.5.
    seed = 4 if range_std > 200.0 else 6
    noisy = replace(CLEAN, range_std_base_m=range_std)

    measurement = VirtualMobileye(noisy, seed=seed).sample(truth_at())

    assert not measurement.valid
    assert measurement.relative_position_xy is None


def test_dropout_exposes_only_scheduled_measurement_metadata():
    profile = replace(CLEAN, dropout_probability=1.0, latency_s=0.15)

    measurement = VirtualMobileye(profile, seed=0).sample(
        truth_at(timestamp=2.0, frame=99, track_id=42)
    )

    assert measurement.measurement_timestamp == 2.0
    assert measurement.available_timestamp == pytest.approx(2.15)
    assert measurement.track_id == 42
    assert measurement.capture_frame == 99
    assert not measurement.valid
    assert measurement.relative_position_xy is None
    assert measurement.reason
    assert {field.name for field in fields(ObjectMeasurement)} == {
        "measurement_timestamp",
        "available_timestamp",
        "track_id",
        "relative_position_xy",
        "valid",
        "frame_id",
        "reference_point",
        "reason",
        "capture_frame",
    }


def test_inputs_and_outputs_are_immutable():
    truth = truth_at()
    measurement = VirtualMobileye(CLEAN, seed=0).sample(truth)

    with pytest.raises(FrozenInstanceError):
        CLEAN.period_s = 0.2
    with pytest.raises(FrozenInstanceError):
        truth.timestamp = 1.0
    with pytest.raises(FrozenInstanceError):
        truth.leader.x = 100.0
    with pytest.raises(FrozenInstanceError):
        measurement.valid = False
    assert isinstance(measurement.relative_position_xy, tuple)


def test_invalid_samples_advance_paired_random_stream():
    profile = replace(CLEAN, range_std_base_m=1.0, bearing_std_rad=0.02, rho=0.7)
    baseline = VirtualMobileye(profile, seed=723)
    variant = VirtualMobileye(replace(profile, dropout_probability=0.5), seed=723)
    other_seed = VirtualMobileye(profile, seed=724)
    geometry_invalid_count = 0
    dropout_count = 0
    valid_count = 0
    different_seed_count = 0

    for frame in range(120):
        timestamp = frame * 0.1
        visible = truth_at(timestamp=timestamp, frame=frame)
        expected = baseline.sample(visible)
        actual = variant.sample(
            truth_at(-10.0, timestamp=timestamp, frame=frame)
            if frame % 4 == 0
            else visible
        )
        different_seed_count += other_seed.sample(visible) != expected
        if frame % 4 == 0:
            assert not actual.valid
            geometry_invalid_count += 1
        elif actual.valid:
            assert actual == expected
            valid_count += 1
        else:
            dropout_count += 1

    assert geometry_invalid_count and dropout_count and valid_count
    assert different_seed_count == 120


@pytest.mark.parametrize("rho", [0.0, 0.75])
def test_stationary_standardized_noise_scales_correlation_with_actual_interval(rho):
    profile = replace(
        CLEAN,
        period_s=0.1,
        reference_period_s=0.1,
        range_std_base_m=0.15,
        range_std_per_m=0.025,
        bearing_std_rad=0.03,
        rho=rho,
    )
    sensor = VirtualMobileye(profile, seed=124)
    timestamp = 0.0
    noise = []
    first_range_noise = []
    intervals = []

    for seed in range(800):
        first_measurement = VirtualMobileye(profile, seed=seed).sample(truth_at(6.0))
        first_range_noise.append(
            (hypot(*first_measurement.relative_position_xy) - 6.0) / 0.3
        )

    for frame in range(16_000):
        dt = (0.05, 0.1, 0.3)[frame % 3]
        range_m, sigma = (6.0, 0.3) if frame % 2 else (30.0, 0.9)
        timestamp += dt
        sample = sensor.sample(truth_at(range_m, timestamp=timestamp, frame=frame))
        x, y = sample.relative_position_xy
        noise.append(((hypot(x, y) - range_m) / sigma, atan2(y, x) / 0.03))
        intervals.append(dt)

    values = np.asarray(noise)
    assert np.std(first_range_noise) == pytest.approx(1.0, abs=0.10)
    assert values.mean(axis=0) == pytest.approx((0.0, 0.0), abs=0.08)
    assert values.std(axis=0) == pytest.approx((1.0, 1.0), abs=0.06)
    assert np.corrcoef(values.T)[0, 1] == pytest.approx(0.0, abs=0.06)
    for dt in (0.05, 0.1, 0.3):
        mask = np.asarray(intervals[1:]) == dt
        for column in values.T:
            corr = np.corrcoef(column[:-1][mask], column[1:][mask])[0, 1]
            assert corr == pytest.approx(rho ** (dt / 0.1), abs=0.06)


def test_bad_timestamps_leave_the_random_stream_unchanged():
    profile = replace(CLEAN, range_std_base_m=1.0, rho=0.7)
    sensor = VirtualMobileye(profile, seed=6)
    reference = VirtualMobileye(profile, seed=6)
    assert sensor.sample(truth_at(timestamp=1.0)) == reference.sample(
        truth_at(timestamp=1.0)
    )

    for timestamp in (float("nan"), float("inf"), 0.9, 1.0):
        with pytest.raises(ValueError):
            sensor.sample(truth_at(timestamp=timestamp, frame=2))

    assert sensor.sample(truth_at(timestamp=1.025, frame=2)) == reference.sample(
        truth_at(timestamp=1.025, frame=2)
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("period_s", 0.0),
        ("reference_period_s", -0.1),
        ("fov_degrees", 0.0),
        ("fov_degrees", 361.0),
        ("min_range_m", -1.0),
        ("max_range_m", 0.5),
        ("range_std_base_m", -0.1),
        ("range_std_per_m", -0.1),
        ("bearing_std_rad", -0.1),
        ("rho", -0.1),
        ("rho", 1.0),
        ("range_bias_fraction", float("nan")),
        ("bearing_bias_rad", float("inf")),
        ("dropout_probability", -0.01),
        ("dropout_probability", 1.01),
        ("latency_s", -0.1),
        ("sensor_x_m", float("inf")),
        ("sensor_y_m", float("nan")),
        ("sensor_yaw_rad", float("-inf")),
    ],
)
def test_invalid_profile_values_are_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        replace(CLEAN, **{name: value})


def test_missing_truth_advances_noise_across_track_changes():
    profile = replace(CLEAN, range_std_base_m=1.0, rho=0.7)
    reference = VirtualMobileye(profile, seed=8)
    sensor = VirtualMobileye(profile, seed=8)
    first_truth = truth_at(frame=1, track_id=7)
    reference.sample(first_truth)
    missing = sensor.sample(replace(first_truth, leader=None))
    assert not missing.valid
    assert missing.relative_position_xy is None
    assert missing.capture_frame == 1
    reacquired_truth = truth_at(timestamp=0.1, frame=2, track_id=8)
    expected = reference.sample(replace(reacquired_truth, track_id=7))
    assert sensor.sample(reacquired_truth) == replace(expected, track_id=8)


@pytest.mark.parametrize("frame", [-1, 3.5, True])
def test_capture_frame_must_be_a_nonnegative_integer(frame):
    sensor = VirtualMobileye(CLEAN, seed=0)
    with pytest.raises(ValueError, match="frame"):
        sensor.sample(truth_at(frame=frame))


def test_rho_zero_uses_the_scheduled_innovation_after_episode_initialization():
    profile = replace(CLEAN, range_std_base_m=1.0)

    measurement = VirtualMobileye(profile, seed=0).sample(truth_at())

    assert measurement.relative_position_xy == pytest.approx((10.640422650443283, 0.0))


def test_nonfinite_pose_is_an_invalid_scheduled_observation():
    measurement = VirtualMobileye(CLEAN, seed=0).sample(truth_at(float("nan")))

    assert not measurement.valid
    assert measurement.relative_position_xy is None


def test_nonincreasing_capture_frame_leaves_random_stream_unchanged():
    profile = replace(CLEAN, range_std_base_m=1.0, rho=0.7)
    sensor = VirtualMobileye(profile, seed=6)
    reference = VirtualMobileye(profile, seed=6)
    first = truth_at(timestamp=1.0, frame=10)
    assert sensor.sample(first) == reference.sample(first)

    for frame in (9, 10):
        with pytest.raises(ValueError, match="frame"):
            sensor.sample(truth_at(timestamp=1.1, frame=frame))

    next_sample = truth_at(timestamp=1.2, frame=14)
    assert sensor.sample(next_sample) == reference.sample(next_sample)


@pytest.mark.parametrize(
    "changes",
    [
        {"valid": False},
        {"relative_position_xy": None},
        {"relative_position_xy": (float("nan"), 1.0)},
        {"relative_position_xy": (1.0,)},
        {"measurement_timestamp": float("nan")},
        {"available_timestamp": float("inf")},
        {"available_timestamp": -1.0},
        {"capture_frame": -1},
    ],
)
def test_measurement_rejects_invalid_values(changes):
    valid = ObjectMeasurement(0.0, 0.0, 7, (1.0, 2.0), True)
    with pytest.raises(ValueError):
        replace(valid, **changes)


@pytest.mark.parametrize(
    "field,value",
    [
        ("track_id", object()),
        ("valid", 1),
        ("reason", object()),
        ("frame_id", object()),
        ("reference_point", object()),
    ],
)
def test_measurement_cannot_hide_simulator_objects_in_metadata(field, value):
    values = dict(
        measurement_timestamp=0.0,
        available_timestamp=0.0,
        track_id=1,
        relative_position_xy=(10.0, 0.0),
        valid=True,
    )
    values[field] = value
    with pytest.raises(ValueError):
        ObjectMeasurement(**values)
