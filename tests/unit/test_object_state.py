from dataclasses import FrozenInstanceError, fields, replace
from math import cos, pi, sin

import pytest

from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


CONFIG = {
    "maximum_age_s": 0.3,
    "reacquisition_gap_s": 0.6,
    "acceleration_spectral_density": 0.5,
    "measurement_variance_x": 0.25,
    "measurement_variance_y": 0.04,
    "initial_velocity_variance": 4.0,
}


def observation(
    frame, timestamp, xy=(10.0, 0.0), *, speed=0.0, yaw_rate=0.0, track_id=7
):
    ego = EgoTelemetry(frame, timestamp, speed, yaw_rate, steering=0.0)
    measurement = ObjectMeasurement(
        timestamp, timestamp, track_id, xy, xy is not None, capture_frame=frame
    )
    return ObjectRuntimeObservation(ego, measurement)


def test_stationary_leader_does_not_gain_velocity_when_ego_turns():
    estimator = ObjectStateEstimator(CONFIG)

    for frame in range(20):
        timestamp = frame * 0.1
        yaw = 0.7 * timestamp
        xy = (8.0 * cos(yaw) + 2.0 * sin(yaw), -8.0 * sin(yaw) + 2.0 * cos(yaw))
        estimate = estimator.update(observation(frame, timestamp, xy, yaw_rate=0.7))
        assert estimate.valid
        assert estimate.ego_odometry == pytest.approx((0.0, 0.0, yaw))
        assert estimate.raw.position_xy_m == pytest.approx((8.0, 2.0))
        assert estimate.leader_speed_mps == pytest.approx(0.0, abs=1e-10)


def test_odometry_uses_trapezoid_body_speed_at_actual_intervals():
    estimator = ObjectStateEstimator(CONFIG)
    estimator.update(observation(5, 2.0, speed=0.0))
    first = estimator.update(observation(7, 2.2, speed=4.0))
    second = estimator.update(observation(10, 2.6, speed=2.0))

    assert first.ego_odometry == pytest.approx((0.4, 0.0, 0.0))
    assert second.ego_odometry == pytest.approx((1.6, 0.0, 0.0))
    assert second.raw.position_xy_m == pytest.approx((11.6, 0.0))


def test_odometry_uses_midpoint_heading_and_trapezoid_yaw_rate():
    estimator = ObjectStateEstimator(CONFIG)
    estimator.update(observation(1, 0.0, speed=2.0))
    sample = estimator.update(observation(2, 0.5, speed=2.0, yaw_rate=2 * pi))

    assert sample.ego_odometry == pytest.approx((2**-0.5, 2**-0.5, pi / 2))
    assert sample.raw.position_xy_m == pytest.approx((2**-0.5, 10.0 + 2**-0.5))


def test_shared_causal_filter_recovers_velocity_without_replacing_raw_xy():
    estimator = ObjectStateEstimator(CONFIG)
    first = estimator.update(observation(0, 0.0, (5.0, 1.0), speed=1.0))
    assert first.leader_speed_mps == 0.0
    assert first.leader_heading_rad == 0.0

    for frame in range(1, 61):
        timestamp = frame * 0.1
        estimate = estimator.update(
            observation(frame, timestamp, (5.0 + timestamp, 1.0 + timestamp), speed=1.0)
        )
    assert estimate.leader_speed_mps == pytest.approx(5**0.5, abs=0.025)
    assert estimate.leader_heading_rad == pytest.approx(0.4636476, abs=0.02)
    assert estimate.latest_filtered.observation_backed

    outlier = estimator.update(observation(61, 6.1, (20.0, 2.0), speed=1.0))
    assert outlier.raw.position_xy_m == pytest.approx((26.1, 2.0))
    assert outlier.latest_filtered.filtered_state[:2] != pytest.approx((26.1, 2.0))


@pytest.mark.parametrize(
    "changes",
    [
        {"capture_frame": 7},
        {"measurement_timestamp": 0.0, "available_timestamp": 0.0},
        {"measurement_timestamp": 0.59, "available_timestamp": 0.59},
        {"available_timestamp": 0.61},
        {"frame_id": "sensor_xy"},
        {"reference_point": "leader_box_center"},
    ],
)
def test_unusable_measurements_are_never_observation_backed(changes):
    estimator = ObjectStateEstimator(CONFIG)
    estimator.update(observation(1, 0.1, speed=1.0))
    aligned = observation(6, 0.6, speed=1.0)
    invalid = replace(aligned, measurement=replace(aligned.measurement, **changes))

    result = estimator.update(invalid)

    assert not result.valid
    assert result.reason
    assert result.raw.timestamp_s == 0.6
    assert result.raw.position_xy_m is None
    assert result.latest_filtered is not None
    assert not result.latest_filtered.observation_backed
    assert result.ego_odometry == pytest.approx((0.5, 0.0, 0.0))


def test_dropout_without_an_initial_measurement_has_no_filtered_state():
    estimator = ObjectStateEstimator(CONFIG)
    sample = observation(1, 0.1, None)
    sample = replace(sample, measurement=replace(sample.measurement, reason="dropout"))

    result = estimator.update(sample)

    assert not result.valid
    assert result.reason == "dropout"
    assert result.raw.position_xy_m is None
    assert result.latest_filtered is None
    assert result.leader_speed_mps == 0.0


def test_short_dropout_does_not_append_real_points_or_reset_acquisition():
    estimator = ObjectStateEstimator(CONFIG)
    first = estimator.update(observation(1, 0.1))
    dropout = estimator.update(observation(2, 0.2, None))
    recovered = estimator.update(observation(3, 0.3, (11.0, 0.0)))

    assert dropout.raw.position_xy_m is None
    assert not dropout.latest_filtered.observation_backed
    assert recovered.raw.acquisition_id == first.raw.acquisition_id
    assert recovered.leader_speed_mps > 0.15


@pytest.mark.parametrize(
    ("recovery_time", "recovery_track"),
    [(0.95, 7), (0.3, 8)],
)
def test_reacquisition_resets_filter_and_keeps_ego_odometry(
    recovery_time, recovery_track
):
    estimator = ObjectStateEstimator(CONFIG)
    first = estimator.update(observation(1, 0.1, speed=1.0))
    moving = estimator.update(observation(2, 0.2, (12.0, 0.0), speed=1.0))
    assert moving.leader_speed_mps > 0.15

    recovered = estimator.update(
        observation(10, recovery_time, (15.0, 0.0), speed=1.0, track_id=recovery_track)
    )

    assert recovered.raw.acquisition_id == first.raw.acquisition_id + 1
    assert recovered.raw.target_id == recovery_track
    assert recovered.ego_odometry[0] == pytest.approx(recovery_time - 0.1)
    assert recovered.leader_speed_mps == 0.0
    assert recovered.latest_filtered.filtered_state == (
        *recovered.raw.position_xy_m,
        0.0,
        0.0,
    )


def test_invalid_measurement_on_new_track_resets_stale_filter():
    estimator = ObjectStateEstimator(CONFIG)
    first = estimator.update(observation(1, 0.1))
    dropout = estimator.update(observation(2, 0.2, None, track_id=9))
    recovered = estimator.update(observation(3, 0.3, track_id=9))

    assert dropout.raw.target_id == 9
    assert dropout.raw.acquisition_id == first.raw.acquisition_id + 1
    assert dropout.latest_filtered is None
    assert recovered.raw.acquisition_id == dropout.raw.acquisition_id
    assert recovered.leader_speed_mps == 0.0


def test_expired_loss_resets_only_once_during_dropout():
    estimator = ObjectStateEstimator(CONFIG)
    first = estimator.update(observation(1, 0.1))
    expired = estimator.update(observation(2, 0.8, None))
    later = estimator.update(observation(3, 0.9, None))
    recovered = estimator.update(observation(4, 1.0))

    assert expired.raw.acquisition_id == first.raw.acquisition_id + 1
    assert expired.latest_filtered is None
    assert later.raw.acquisition_id == expired.raw.acquisition_id
    assert recovered.raw.acquisition_id == expired.raw.acquisition_id


def test_out_of_order_ego_input_does_not_change_estimator_state():
    estimator = ObjectStateEstimator(CONFIG)
    estimator.update(observation(10, 1.0, speed=1.0))
    with pytest.raises(ValueError):
        estimator.update(observation(11, 0.9, speed=100.0))
    with pytest.raises(ValueError):
        estimator.update(observation(9, 1.1, speed=100.0))

    assert estimator.update(
        observation(11, 1.2, speed=1.0)
    ).ego_odometry == pytest.approx((0.2, 0.0, 0.0))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("maximum_age_s", -0.1),
        ("reacquisition_gap_s", 0.0),
        ("acceleration_spectral_density", -0.1),
        ("measurement_variance_x", 0.0),
        ("measurement_variance_y", float("nan")),
        ("initial_velocity_variance", -0.1),
    ],
)
def test_object_estimation_config_rejects_invalid_values(key, value):
    with pytest.raises(ValueError):
        ObjectStateEstimator({**CONFIG, key: value})


def test_runtime_input_and_outputs_are_immutable_records():
    obs = observation(1, 0.1)
    estimate = ObjectStateEstimator(CONFIG).update(obs)

    assert {field.name for field in fields(ObjectRuntimeObservation)} == {
        "ego",
        "measurement",
    }
    assert {field.name for field in fields(EgoTelemetry)} == {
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
    with pytest.raises(FrozenInstanceError):
        obs.ego.frame = 2
    with pytest.raises(FrozenInstanceError):
        obs.ego = None
    with pytest.raises(FrozenInstanceError):
        estimate.valid = False


def test_interval_averaged_gyro_is_integrated_once_at_actual_dt():
    estimator = ObjectStateEstimator(CONFIG)
    first = observation(10, 1.0, speed=2.0, yaw_rate=99.0)
    first = replace(first, ego=replace(first.ego, yaw_rate_interval_s=0.2))
    estimator.update(first)
    second = observation(12, 1.2, speed=2.0, yaw_rate=1.5)
    second = replace(second, ego=replace(second.ego, yaw_rate_interval_s=0.2))
    value = estimator.update(second)
    assert value.ego_odometry == pytest.approx((0.4*cos(0.15), 0.4*sin(0.15), 0.3))


def test_interval_gyro_rejects_missing_physics_support_and_mixed_sampling():
    for interval in (0.1, 0.0):
        estimator = ObjectStateEstimator(CONFIG)
        first = observation(1, 1.0)
        estimator.update(replace(first, ego=replace(first.ego, yaw_rate_interval_s=0.2)))
        second = observation(3, 1.2)
        with pytest.raises(ValueError, match="gyro"):
            estimator.update(replace(second, ego=replace(second.ego, yaw_rate_interval_s=interval)))


@pytest.mark.parametrize("interval", [-0.1, float("nan"), float("inf")])
def test_invalid_gyro_interval_is_rejected(interval):
    obs = observation(1, 1.0)
    with pytest.raises(ValueError, match="gyro|finite"):
        ObjectStateEstimator(CONFIG).update(replace(obs, ego=replace(obs.ego, yaw_rate_interval_s=interval)))

def test_heading_hysteresis_rejects_stopped_reversal_and_tracks_moving_uturn():
    from math import pi
    estimator = ObjectStateEstimator(CONFIG)
    estimator._leader_heading = 0.0
    estimator._heading_anchor_xy = (0.0, 0.0)
    for i in range(10):
        estimator._update_leader_heading((0.01 * (i % 2), 0.0), -0.25, 0.0)
    assert estimator._leader_heading == 0.0
    for i in range(1, 8):
        estimator._update_leader_heading((-0.06 * i, 0.0), -0.60, 0.0)
    assert abs(estimator._leader_heading) == pytest.approx(pi)


def test_heading_initial_acquisition_requires_two_ticks_or_displacement():
    estimator = ObjectStateEstimator(CONFIG)
    estimator._update_leader_heading((0., 0.), 0.2, 0.)
    assert estimator._leader_heading is None
    estimator._update_leader_heading((0.01, 0.), 0.2, 0.)
    assert estimator._leader_heading == 0.
