"""Physical/sign/timing and frozen-calibration boundaries for shared odometry."""

from dataclasses import replace
import hashlib
import json
from math import atan2, cos, sin, tan
from pathlib import Path

import numpy as np
import pytest

from leader_following import config as config_module
from leader_following.config import load_benchmark
from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


@pytest.fixture
def calibrated(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "_PROJECT_ROOT", tmp_path, raising=False)
    geometry = dict(
        odometry_wheelbase_m=2.5,
        odometry_rear_axle_to_actor_origin_m=1.0,
        odometry_velocity_reference_x_m=0.5,
    )
    receipt = dict(
        schema="nestlinger-sideslip-calibration-v1",
        policy="nestlinger_calibrated",
        coefficient_s2_per_m=0.01,
        geometry=geometry,
        gyro_sampling="preceding_interval_mean",
        status="DEVELOPMENT",
    )
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return dict(
        maximum_age_s=0.3,
        reacquisition_gap_s=0.6,
        acceleration_spectral_density=0.5,
        measurement_variance_x=0.25,
        measurement_variance_y=0.04,
        initial_velocity_variance=4.0,
        odometry_model="nestlinger_calibrated",
        **geometry,
        odometry_sideslip_coefficient_s2_per_m=0.01,
        odometry_sideslip_calibration_receipt="calibration.json",
        odometry_sideslip_calibration_sha256=hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
    )


def observation(frame, time, *, speed=2.0, delta=0.2, rate=0.16, dt=0.05, actual=True):
    ego = EgoTelemetry(
        frame,
        time,
        speed,
        rate,
        delta,
        yaw_rate_interval_s=dt,
        steering_is_actual=actual,
    )
    measurement = ObjectMeasurement(time, time, 1, None, False, capture_frame=frame)
    return ObjectRuntimeObservation(ego, measurement)


def rewrite_receipt(config, root, **changes):
    path = root / config["odometry_sideslip_calibration_receipt"]
    receipt = json.loads(path.read_text()) | changes
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return config | {
        "odometry_sideslip_calibration_sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    }


@pytest.mark.parametrize("sign", [1, -1])
def test_corrected_beta_changes_direction_but_not_measured_yaw(calibrated, sign):
    model = ObjectStateEstimator(calibrated)
    model.update(observation(0, 0, delta=sign * 0.2, rate=sign * 0.16))
    result = model.update(observation(1, 0.05, delta=sign * 0.2, rate=sign * 0.16))
    beta = atan2(1.5 * tan(sign * 0.2), 2.5) - 0.01 * 2 * sign * 0.16
    yaw = sign * 0.008
    assert result.ego_odometry == pytest.approx(
        (
            0.1 * cos(beta + yaw / 2) - 0.5 * (cos(yaw) - 1),
            0.1 * sin(beta + yaw / 2) - 0.5 * sin(yaw),
            yaw,
        ),
        abs=1e-12,
    )


def test_zero_coefficient_is_exactly_original_eq15_for_irregular_motion(
    calibrated, tmp_path
):
    calibrated = rewrite_receipt(calibrated, tmp_path, coefficient_s2_per_m=0.0)
    calibrated["odometry_sideslip_coefficient_s2_per_m"] = 0.0
    corrected = ObjectStateEstimator(calibrated)
    original = ObjectStateEstimator(
        calibrated | {"odometry_model": "nestlinger_kinematic"}
    )
    for frame, (time, dt, speed, delta, rate) in enumerate(
        [
            (0, 0.03, 0, 0.2, 0),
            (0.03, 0.03, 2, -0.1, 0.2),
            (0.14, 0.11, 4, 0.15, -0.1),
            (0.21, 0.07, 0, 0, 0),
            (0.31, 0.1, 0, 0, 0),
        ]
    ):
        obs = observation(frame, time, dt=dt, speed=speed, delta=delta, rate=rate)
        assert np.array_equal(
            np.array(corrected.update(obs).ego_odometry).view(np.uint64),
            np.array(original.update(obs).ego_odometry).view(np.uint64),
        )


def test_variable_endpoints_use_each_arrived_interval_mean_once(calibrated):
    model = ObjectStateEstimator(calibrated)
    model.update(observation(0, 0, speed=2, delta=0.2, rate=0.1, dt=0.07))
    result = model.update(observation(1, 0.07, speed=4, delta=-0.1, rate=0.3, dt=0.07))
    betas = [
        atan2(1.5 * tan(d), 2.5) - 0.01 * v * r
        for d, v, r in [(0.2, 2, 0.1), (-0.1, 4, 0.3)]
    ]
    bx = 0.07 / 2 * (2 * cos(betas[0]) + 4 * cos(betas[1]))
    by = 0.07 / 2 * (2 * sin(betas[0]) + 4 * sin(betas[1]))
    yaw = 0.07 * 0.3
    assert result.ego_odometry == pytest.approx(
        (
            bx * cos(yaw / 2) - by * sin(yaw / 2) - 0.5 * (cos(yaw) - 1),
            bx * sin(yaw / 2) + by * cos(yaw / 2) - 0.5 * sin(yaw),
            yaw,
        ),
        abs=1e-12,
    )


@pytest.mark.parametrize("speed,rate", [(0, 0.1), (2, 0)])
def test_no_speed_or_no_yaw_rate_leaves_original_unchanged(calibrated, speed, rate):
    new = ObjectStateEstimator(calibrated)
    old = ObjectStateEstimator(calibrated | {"odometry_model": "nestlinger_kinematic"})
    for frame in [0, 1]:
        obs = observation(frame, frame * 0.05, speed=speed, rate=rate)
        assert new.update(obs).ego_odometry == old.update(obs).ego_odometry


@pytest.mark.parametrize(
    "value", [-0.1, float("nan"), float("inf"), True, "0.01", None]
)
def test_invalid_coefficient_is_rejected(calibrated, value):
    with pytest.raises(ValueError, match="coefficient"):
        ObjectStateEstimator(
            calibrated | {"odometry_sideslip_coefficient_s2_per_m": value}
        )


@pytest.mark.parametrize(
    "field",
    [
        "odometry_sideslip_coefficient_s2_per_m",
        "odometry_sideslip_calibration_receipt",
        "odometry_sideslip_calibration_sha256",
    ],
)
def test_missing_calibration_never_activates_a_default(calibrated, field):
    del calibrated[field]
    with pytest.raises(ValueError, match="calibration|coefficient"):
        ObjectStateEstimator(calibrated)


@pytest.mark.parametrize(
    "changes",
    [
        {"odometry_sideslip_coefficient_s2_per_m": 0.02},
        {"odometry_sideslip_calibration_sha256": "0" * 64},
        {"odometry_velocity_reference_x_m": 0.6},
        {"odometry_sideslip_calibration_receipt": "missing.json"},
        {"odometry_sideslip_calibration_receipt": "../escape.json"},
    ],
)
def test_receipt_constant_hash_geometry_and_path_are_bound(calibrated, changes):
    with pytest.raises(ValueError, match="calibration"):
        ObjectStateEstimator(calibrated | changes)


def test_wrong_sampling_receipt_rejected_even_with_updated_hash(calibrated, tmp_path):
    calibrated = rewrite_receipt(calibrated, tmp_path, gyro_sampling="instantaneous")
    with pytest.raises(ValueError, match="calibration"):
        ObjectStateEstimator(calibrated)


@pytest.mark.parametrize("dt,actual", [(0.0, True), (0.05, False)])
def test_calibrated_mode_requires_actual_wheel_and_mean_gyro(calibrated, dt, actual):
    with pytest.raises(ValueError, match="actual|interval"):
        ObjectStateEstimator(calibrated).update(observation(0, 0, dt=dt, actual=actual))


def test_large_beta_is_rejected_without_clipping_or_mutating_state(calibrated):
    model = ObjectStateEstimator(calibrated)
    with pytest.raises(ValueError, match="beta|sideslip"):
        model.update(observation(0, 0, speed=100, rate=2))
    assert model.update(observation(0, 0)).ego_odometry == (0, 0, 0)


def test_config_load_checks_receipt_before_any_runtime_effect(calibrated, tmp_path):
    path = tmp_path / "benchmark.toml"
    path.write_text(
        '[estimation]\nodometry_model="nestlinger_calibrated"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="coefficient|calibration"):
        load_benchmark(path)


def test_calibration_identity_survives_an_archived_config(calibrated, tmp_path):
    def toml_value(value):
        return json.dumps(value)

    path = tmp_path / "archived.toml"
    path.write_text(
        "[estimation]\n"
        + "".join(f"{k}={toml_value(v)}\n" for k, v in calibrated.items()),
        encoding="utf-8",
    )
    assert load_benchmark(path)["estimation"] == calibrated


def test_pure_eq15_does_not_load_or_use_the_new_calibration(calibrated):
    config = {
        k: v for k, v in calibrated.items() if not k.startswith("odometry_sideslip_")
    }
    config["odometry_model"] = "nestlinger_kinematic"
    model = ObjectStateEstimator(config)
    assert model.update(observation(0, 0)).ego_odometry == (0, 0, 0)


def test_versioned_calibration_bytes_match_lf_checkout_and_config_identity():
    root = Path(__file__).resolve().parents[2]
    payload = (root / "configs/calibration/ego-motion.json").read_bytes()
    # The scoped eol=lf Git attribute must preserve the same bytes after checkout.
    assert b"\r" not in payload
    config = load_benchmark(root / "configs/benchmark.toml")["estimation"]
    assert (
        hashlib.sha256(payload).hexdigest()
        == config["odometry_sideslip_calibration_sha256"]
    )


def test_calibration_is_read_at_construction_not_per_control_tick(calibrated, tmp_path):
    model = ObjectStateEstimator(calibrated)
    (tmp_path / calibrated["odometry_sideslip_calibration_receipt"]).unlink()
    model.update(observation(0, 0))
    assert model.update(observation(1, 0.05)).ego_odometry[0] > 0


def test_moving_calibrated_pose_composes_nonzero_sensor_extrinsics_once(calibrated):
    from leader_following.sensors.virtual_mobileye import (
        PlanarPose,
        SensorProfile,
        SensorTruth,
        VirtualMobileye,
    )

    sensor = VirtualMobileye(
        SensorProfile(
            sensor_x_m=1.3,
            sensor_y_m=0.2,
            sensor_yaw_rad=0.1,
            range_std_base_m=0,
            range_std_per_m=0,
            range_bias_fraction=0,
            bearing_std_rad=0,
            bearing_bias_rad=0,
            dropout_probability=0,
        ),
        seed=1,
    )
    model = ObjectStateEstimator(calibrated)
    beta = atan2(1.5 * tan(0.2), 2.5) - 0.01 * 2 * 0.16
    x, y, old_yaw = 0.0, 0.0, 0.0
    for frame in range(41):
        yaw = frame * 0.05 * 0.16
        if frame:
            x += 0.1 * cos(beta + (old_yaw + yaw) / 2) - 0.5 * (cos(yaw) - cos(old_yaw))
            y += 0.1 * sin(beta + (old_yaw + yaw) / 2) - 0.5 * (sin(yaw) - sin(old_yaw))
        obs = observation(frame, frame * 0.05)
        measurement = sensor.sample(
            SensorTruth(
                frame * 0.05, frame, PlanarPose(x, y, yaw), PlanarPose(10, 3, 0), 1
            )
        )
        result = model.update(replace(obs, measurement=measurement))
        assert result.raw.position_xy_m == pytest.approx((10, 3), abs=1e-10)
        old_yaw = yaw
