"""Nestlinger Eq15 with actual steering and explicit speed/sensor reference points."""

from dataclasses import replace
from math import atan2, cos, sin, tan

import pytest

from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


CONFIG = dict(
    maximum_age_s=0.3,
    reacquisition_gap_s=0.6,
    acceleration_spectral_density=0.5,
    measurement_variance_x=0.25,
    measurement_variance_y=0.04,
    initial_velocity_variance=4.0,
    odometry_model="nestlinger_kinematic",
    odometry_wheelbase_m=2.5,
    odometry_rear_axle_to_actor_origin_m=1.0,
    odometry_velocity_reference_x_m=0.5,
)


def observation(frame, time, *, speed=2.0, delta=0.2, rate=0.16, xy=None):
    ego = EgoTelemetry(
        frame,
        time,
        speed,
        rate,
        delta,
        yaw_rate_interval_s=0.05,
        steering_is_actual=True,
    )
    return ObjectRuntimeObservation(
        ego, ObjectMeasurement(time, time, 7, xy, xy is not None, capture_frame=frame)
    )


@pytest.mark.parametrize("delta", [0.2, -0.2, 0.0])
def test_eq15_beta_is_used_in_shared_position_with_measured_gyro(delta):
    model = ObjectStateEstimator(CONFIG)
    first = observation(1, 1.0, delta=delta)
    model.update(first)
    result = model.update(observation(2, 1.05, delta=delta))
    beta = atan2(1.5 * tan(delta), 2.5)
    yaw = 0.05 * 0.16
    assert result.ego_odometry == pytest.approx(
        (
            0.1 * cos(beta + yaw / 2) - 0.5 * (cos(yaw) - 1),
            0.1 * sin(beta + yaw / 2) - 0.5 * sin(yaw),
            yaw,
        ),
        abs=1e-12,
    )


def test_eq15_actor_origin_is_used_once_when_compensating_object_measurement():
    model = ObjectStateEstimator(CONFIG)
    model.update(observation(0, 0.0))
    beta = atan2(1.5 * tan(0.2), 2.5)
    x, y = 0.0, 0.0
    for frame in range(1, 101):
        yaw = 0.16 * 0.05 * frame
        previous_yaw = yaw - 0.16 * 0.05
        x += 0.1 * cos(beta + (yaw + previous_yaw) / 2) - 0.5 * (
            cos(yaw) - cos(previous_yaw)
        )
        y += 0.1 * sin(beta + (yaw + previous_yaw) / 2) - 0.5 * (
            sin(yaw) - sin(previous_yaw)
        )
        dx, dy = 10.0 - x, 3.0 - y
        relative = (cos(yaw) * dx + sin(yaw) * dy, -sin(yaw) * dx + cos(yaw) * dy)
        value = model.update(observation(frame, frame * 0.05, xy=relative))
        assert value.raw.position_xy_m == pytest.approx((10.0, 3.0), abs=1e-10)


def test_eq15_refuses_command_proxy_and_invalid_geometry():
    obs = observation(0, 0.0)
    with pytest.raises(ValueError, match="actual"):
        ObjectStateEstimator(CONFIG).update(
            replace(obs, ego=replace(obs.ego, steering_is_actual=False))
        )
    for changes in (
        {"odometry_wheelbase_m": 0.0},
        {"odometry_rear_axle_to_actor_origin_m": 3.0},
        {"odometry_velocity_reference_x_m": float("nan")},
    ):
        with pytest.raises(ValueError, match="geometry"):
            ObjectStateEstimator(CONFIG | changes)


def test_legacy_mode_retains_old_heading_only_without_actual_steering_tag():
    config = {k: v for k, v in CONFIG.items() if not k.startswith("odometry_")}
    model = ObjectStateEstimator(config)
    first = observation(0, 0.0)
    model.update(replace(first, ego=replace(first.ego, steering_is_actual=False)))
    last = observation(1, 0.05)
    value = model.update(replace(last, ego=replace(last.ego, steering_is_actual=False)))
    assert value.ego_odometry == pytest.approx(
        (0.1 * cos(0.004), 0.1 * sin(0.004), 0.008)
    )


def test_varying_steering_and_irregular_steps_integrate_velocity_components():
    # With zero gyro and r_P=0, piecewise-linear body velocity has an exact
    # trapezoid integral, including sign changes and a stopped interval.
    model = ObjectStateEstimator(CONFIG | {"odometry_velocity_reference_x_m": 0.0})
    samples = [(0.0, 2.0, 0.3), (0.07, 4.0, -0.2), (0.18, 0.0, 0.1), (0.31, 0.0, -0.4)]
    velocities = []
    expected = [0.0, 0.0]
    previous_time = 0.0
    for frame, (time, speed, delta) in enumerate(samples):
        beta = atan2(tan(delta), 2.5)
        velocities.append((speed * cos(beta), speed * sin(beta)))
        if frame:
            for axis in (0, 1):
                expected[axis] += (
                    (time - previous_time)
                    * (velocities[-2][axis] + velocities[-1][axis])
                    / 2
                )
        obs = observation(frame, time, speed=speed, delta=delta, rate=0.0)
        obs = replace(
            obs,
            ego=replace(
                obs.ego, yaw_rate_interval_s=(time - previous_time if frame else 0.07)
            ),
        )
        value = model.update(obs)
        assert value.ego_odometry == pytest.approx((*expected, 0.0), abs=1e-12)
        previous_time = time


def test_nonzero_sensor_extrinsics_are_resolved_before_shared_compensation():
    from leader_following.sensors.virtual_mobileye import (
        PlanarPose,
        SensorProfile,
        SensorTruth,
        VirtualMobileye,
    )

    profile = SensorProfile(
        sensor_x_m=1.3,
        sensor_y_m=0.2,
        sensor_yaw_rad=0.1,
        range_std_base_m=0,
        range_std_per_m=0,
        range_bias_fraction=0,
        bearing_std_rad=0,
        bearing_bias_rad=0,
        dropout_probability=0,
    )
    sensor = VirtualMobileye(profile, seed=1)
    model = ObjectStateEstimator(CONFIG)
    for frame in (0, 1):
        time = frame * 0.05
        obs = observation(frame, time, speed=0, delta=0, rate=0)
        measurement = sensor.sample(
            SensorTruth(time, frame, PlanarPose(0, 0, 0), PlanarPose(10, 2, 0), 7)
        )
        value = model.update(replace(obs, measurement=measurement))
        assert value.raw.position_xy_m == pytest.approx((10, 2), abs=1e-12)
