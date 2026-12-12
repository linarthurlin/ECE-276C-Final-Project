import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leader_following.evaluation.history_calibration import (
    calibrate_episodes,
    calibrate_manifests,
    fit_cv_spectral_density,
)
from leader_following.evaluation import history_calibration
from leader_following.config import load_benchmark
from leader_following.evaluation.object_dataset import (
    ObjectEpisode,
    ObjectLabel,
    generate_object_dataset,
)
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "benchmark.toml"


def episode(
    positions,
    offsets,
    *,
    split="train",
    source="a" * 64,
    frame="capture_estimated_ego_odometry_xy_left",
):
    observations, labels = [], []
    for index, (truth, error) in enumerate(zip(positions, offsets, strict=True)):
        timestamp = float(index) * 0.1
        ego = EgoTelemetry(
            index, timestamp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, steering_is_actual=True, yaw_rate_interval_s=0.1
        )
        measurement = ObjectMeasurement(
            timestamp,
            timestamp,
            0,
            (truth[0] + error[0], truth[1] + error[1]),
            True,
            "ego_actor_origin_xy_left",
            "leader_actor_origin",
            "",
            index,
        )
        observations.append(ObjectRuntimeObservation(ego, measurement))
        labels.append(
            ObjectLabel(
                "episode",
                index,
                timestamp,
                (0.0, 0.0, 0.0),
                (truth[0], truth[1], 0.0),
                frame,
                "leader_actor_origin",
            )
        )
    return ObjectEpisode(
        {
            "split": split,
            "episode": "episode",
            "route_group": "route",
            "trajectory_family": "route",
            "source_trajectory_sha256": source,
            "sensor_profile_name": "synthetic",
            "sensor_model_version": "test",
            "sensor_seed": 1,
            "config_sha256": "b" * 64,
            "sensor_profile_sha256": "c" * 64,
            "source_sha256": {"geometry": "d" * 64},
            "files": {"observations": {"sha256": "e" * 64}},
        },
        tuple(observations),
        tuple(labels),
    )


def test_residual_stats_use_bias_aware_second_moment_and_actual_frame():
    truth = [(1.0, 2.0), (1.5, 2.0), (2.0, 2.0), (2.5, 2.0)]
    errors = [(1.0, -2.0), (3.0, 0.0), (1.0, 2.0), (3.0, 0.0)]
    report = calibrate_episodes([episode(truth, errors)])
    global_stats = report["measurement_residuals"]["all_ranges_m"]
    values = np.asarray(errors)
    assert global_stats["mean_m"] == pytest.approx(values.mean(axis=0))
    assert global_stats["covariance_centered_m2"] == pytest.approx(
        np.cov(values, rowvar=False, ddof=1)
    )
    assert global_stats["second_moment_m2"] == pytest.approx(
        values.T @ values / len(values)
    )
    assert report["measurement_residuals"]["frame_id"] == (
        "capture_estimated_ego_odometry_xy_left"
    )


def test_cv_q_uses_continuous_white_acceleration_and_actual_dt():
    dt = [0.1, 0.2]
    q_unit = np.array([[dt[1] ** 3 / 3, dt[1] ** 2 / 2], [dt[1] ** 2 / 2, dt[1]]])
    base = np.kron(q_unit, np.eye(2))
    residual = np.array([0.03, -0.02, 0.2, -0.1])
    expected = residual @ np.linalg.solve(base, residual) / 4
    assert fit_cv_spectral_density([residual], [dt[1]]) == pytest.approx(expected)


def test_world_labels_are_aligned_to_the_capture_odometry_anchor():
    truth = [(10.0, 2.0), (10.5, 2.0), (11.0, 2.0), (11.5, 2.0)]
    errors = [(0.2, -0.1)] * len(truth)
    report = calibrate_episodes([episode(truth, errors, frame="carla_world_xy_left")])
    stats = report["measurement_residuals"]["all_ranges_m"]
    assert report["ego_odometry_mismatch"]["episodes_with_world_pose_labels"] == 1
    assert stats["mean_m"] == pytest.approx(errors[0])
    assert stats["covariance_centered_m2"] == pytest.approx(np.zeros((2, 2)))


def test_derived_labels_rebase_nonzero_ego_pose_and_follow_moving_odometry():
    ep = episode([(5.0, 7.0)] * 3, [(0.0, 0.0)] * 3)
    observations = tuple(
        replace(
            obs,
            ego=replace(obs.ego, follower_speed_mps=10.0),
            measurement=replace(obs.measurement, relative_position_xy=(10.0, 0.0)),
        )
        for obs in ep.observations
    )
    labels = tuple(
        replace(
            label,
            ego_actor_origin_xyyaw=(5.0, -3.0 + index, np.pi / 2),
            leader_actor_origin_xyyaw=(5.0, 7.0 + index, 0.0),
        )
        for index, label in enumerate(ep.labels)
    )
    ep = replace(ep, observations=observations, labels=labels)

    report = calibrate_episodes([ep])

    assert report["measurement_residuals"]["all_ranges_m"]["mean_m"] == pytest.approx(
        [0.0, 0.0], abs=1e-12
    )
    assert report["ego_odometry_mismatch"]["episodes_with_world_pose_labels"] == 0


def test_lag1_does_not_bridge_target_acquisition_change():
    ep = episode(
        [(float(index), 0.0) for index in range(4)],
        [(float(index % 2), 0.0) for index in range(4)],
    )
    observations = tuple(
        replace(obs, measurement=replace(obs.measurement, track_id=int(index >= 2)))
        for index, obs in enumerate(ep.observations)
    )

    report = calibrate_episodes([replace(ep, observations=observations)])

    assert report["measurement_residuals"]["lag1"]["pair_count"] == 2


@pytest.mark.parametrize("gap_kind", ["dropout", "skipped_frame"])
def test_lag1_does_not_bridge_invalid_or_skipped_exposure(gap_kind):
    ep = episode(
        [(float(index), 0.0) for index in range(4)],
        [(float(index % 2), 0.0) for index in range(4)],
    )
    observations = list(ep.observations)
    labels = list(ep.labels)
    if gap_kind == "dropout":
        observations[1] = replace(
            observations[1],
            measurement=replace(
                observations[1].measurement,
                relative_position_xy=None,
                valid=False,
                reason="dropout",
            ),
        )
    else:
        for index, frame in ((2, 3), (3, 4)):
            observations[index] = replace(
                observations[index],
                ego=replace(observations[index].ego, frame=frame),
                measurement=replace(
                    observations[index].measurement, capture_frame=frame
                ),
            )
            labels[index] = replace(labels[index], capture_frame=frame)

    report = calibrate_episodes(
        [replace(ep, observations=tuple(observations), labels=tuple(labels))]
    )

    expected_pairs = 1 if gap_kind == "dropout" else 2
    assert report["measurement_residuals"]["lag1"]["pair_count"] == expected_pairs


def _write_dataset(tmp_path, split, *, config_path=CONFIG):
    source_dir = tmp_path / f"source-{split}"
    source_dir.mkdir()
    import gzip

    geometry, ego = [], []
    for frame in range(3):
        common = {
            "episode": f"episode-{split}",
            "frame": frame,
            "timestamp_s": frame * 0.1,
        }
        geometry.append(
            {
                **common,
                "ego_actor_origin_xyz_m": [0.0, 0.0, 0.0],
                "leader_actor_origin_xyz_m": [10.0 + frame, 0.0, 0.0],
                "ego_carla_yaw_rad": 0.0,
                "leader_carla_yaw_rad": 0.0,
            }
        )
        ego.append(
            {
                **common,
                "follower_speed_mps": 0.0,
                "follower_yaw_rate_rps": 0.0,
                "yaw_rate_interval_s": 0.1,
                "follower_acceleration_mps2": 0.0,
                "steering": 0.0,
                "steering_is_actual": True,
                "throttle": 0.0,
                "brake": 0.0,
                "ego_xyyaw": [0.0, 0.0, 0.0],
            }
        )
    for name, rows in (("truth.jsonl.gz", geometry), ("observation.jsonl.gz", ego)):
        (source_dir / name).write_bytes(
            gzip.compress(
                "".join(json.dumps(row) + "\n" for row in rows).encode(), mtime=0
            )
        )
    return generate_object_dataset(
        source_dir / "truth.jsonl.gz",
        config_path,
        tmp_path / f"dataset-{split}",
        profile_name="zero",
        seed=1,
        route_group=f"route-{split}",
        split=split,
    )


def test_manifest_calibration_rejects_nontrain_before_fitting(tmp_path):
    manifest = _write_dataset(tmp_path, "test")
    with pytest.raises(ValueError, match="train split"):
        calibrate_manifests([manifest], config_path=CONFIG)


def test_manifest_calibration_rejects_duplicate_source_variants(tmp_path):
    manifest = _write_dataset(tmp_path, "train")
    duplicate = manifest.parent.parent / "variant"
    metadata = json.loads(manifest.read_text())
    # A valid second sensor variant over exactly the same source is generated
    # through the public generator, which prevents hand-edited metadata shortcuts.
    source = manifest.parent.parent / "source-train" / "truth.jsonl.gz"
    variant_manifest = generate_object_dataset(
        source,
        CONFIG,
        duplicate,
        profile_name="low",
        seed=2,
        route_group="route-train",
        split="train",
    )
    assert (
        metadata["source_trajectory_sha256"]
        == json.loads(variant_manifest.read_text())["source_trajectory_sha256"]
    )
    with pytest.raises(ValueError, match="duplicate underlying source"):
        calibrate_manifests([manifest, variant_manifest], config_path=CONFIG)


def test_manifest_calibration_uses_custom_estimation_config(tmp_path, monkeypatch):
    custom_config = tmp_path / "benchmark-custom.toml"
    config_text = CONFIG.read_text(encoding="utf-8").replace(
        "acceleration_spectral_density = 0.5",
        "acceleration_spectral_density = 2.5",
    )
    custom_config.write_text(config_text, encoding="utf-8")
    manifest = _write_dataset(tmp_path, "train", config_path=custom_config)
    original = history_calibration.calibrate_episodes
    captured = {}

    def capture(episodes, *, estimation_config=None):
        captured["estimation_config"] = estimation_config
        return original(episodes, estimation_config=estimation_config)

    monkeypatch.setattr(history_calibration, "calibrate_episodes", capture)

    report = calibrate_manifests([manifest], config_path=custom_config)

    expected = load_benchmark(custom_config)["estimation"]
    assert captured["estimation_config"] == expected
    assert report["estimation_config_used"] == expected
