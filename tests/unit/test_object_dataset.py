import gzip
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

import pytest

from leader_following.config import load_benchmark
from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.evaluation.object_dataset import (
    generate_object_dataset,
    load_object_dataset,
    load_object_observations,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "benchmark.toml"


def write_rows(path, rows):
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(gzip.compress(payload, mtime=0))


def read_rows(path):
    return [
        json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()
    ]


def source_episode(directory, *, derived=False):
    directory.mkdir()
    source = directory / ("derived-geometry.jsonl.gz" if derived else "truth.jsonl.gz")
    geometry, ego = [], []
    for frame in (10, 11, 12):
        key = {
            "episode": "episode-a",
            "frame": frame,
            "timestamp_s": (frame - 10) * 0.1,
        }
        pose = (
            {
                "ego_xyyaw": [25.0, 40.0, 0.0],
                "leader_xyyaw_in_estimated_ego_odometry": [35.0, 41.0, 0.0],
            }
            if derived
            else {
                "ego_actor_origin_xyz_m": [25.0, 40.0, 5.0],
                "leader_actor_origin_xyz_m": [35.0, 39.0, 5.0],
                "ego_carla_yaw_rad": 0.0,
                "leader_carla_yaw_rad": 0.0,
            }
        )
        geometry.append({**key, **pose})
        ego.append(
            {
                **key,
                "follower_speed_mps": 2.0,
                "follower_yaw_rate_rps": 0.0,
                "yaw_rate_interval_s": 0.1,
                "follower_acceleration_mps2": 0.0,
                "steering": 0.0,
                "steering_is_actual": True,
                "throttle": 0.25,
                "brake": 0.0,
                "ego_xyyaw": [25.0, 40.0, 0.0],
            }
        )
    write_rows(source, geometry)
    write_rows(source.with_name("observation.jsonl.gz"), ego)
    return source


def generate(
    source, output, *, profile="zero", seed=276, route="route-a", split="train"
):
    return generate_object_dataset(
        source,
        CONFIG,
        output,
        profile_name=profile,
        seed=seed,
        route_group=route,
        split=split,
    )


@pytest.mark.parametrize("derived", [False, True])
def test_zero_noise_roundtrip_and_no_truth_in_runtime_records(tmp_path, derived):
    source = source_episode(tmp_path / "converted", derived=derived)
    manifest = generate(source, tmp_path / "zero")

    (episode,) = load_object_dataset([manifest], config_path=CONFIG)
    assert episode.metadata["trajectory_family"] == "route-a"
    assert episode.metadata["sensor_model_version"] == "virtual-mobileye-polar-ar1-v1"
    assert len(episode.labels) == len(episode.observations) == 3
    assert episode.labels[0].leader_actor_origin_xyyaw == pytest.approx(
        (35.0, 41.0 if derived else -39.0, 0.0)
    )
    estimator = ObjectStateEstimator(load_benchmark(CONFIG)["estimation"])
    for offset, obs in enumerate(episode.observations):
        assert obs.measurement.relative_position_xy == pytest.approx((10.0, 1.0))
        assert obs.ego.frame == obs.measurement.capture_frame == 10 + offset
        assert obs.ego.timestamp == obs.measurement.measurement_timestamp
        assert asdict(obs.ego).keys() == {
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
        result = estimator.update(obs)
        assert result.raw.position_xy_m == pytest.approx((10.0 + offset * 0.2, 1.0))
    disk_rows = read_rows(manifest.with_name("observations.jsonl.gz"))
    assert set(disk_rows[0]) == {"ego", "measurement"}


def test_episode_seed_is_reproducible_and_variants_share_split(tmp_path):
    source = source_episode(tmp_path / "converted")
    manifests = [
        generate(source, tmp_path / name, profile="low", seed=seed)
        for name, seed in (("first", 10), ("repeated", 10), ("other", 11))
    ]
    first, repeated, other = load_object_dataset(manifests)
    assert first.observations == repeated.observations
    assert first.observations != other.observations
    assert first.labels == repeated.labels == other.labels
    assert (
        len(
            {ep.metadata["source_trajectory_sha256"] for ep in (first, repeated, other)}
        )
        == 1
    )


@pytest.mark.parametrize("route", ["route-a", "renamed-route"])
def test_source_variants_in_different_splits_are_rejected_before_payload_reads(
    tmp_path, route
):
    source = source_episode(tmp_path / "converted")
    train = generate(source, tmp_path / "train", profile="low")
    test = generate(source, tmp_path / "test", route=route, split="test")
    train.with_name("observations.jsonl.gz").unlink()

    with pytest.raises(ValueError, match="split"):
        load_object_dataset([train, test])


def test_route_family_cannot_cross_splits_on_distinct_episodes(tmp_path):
    first = source_episode(tmp_path / "converted-a")
    second = source_episode(tmp_path / "converted-b")
    for path in (second, second.with_name("observation.jsonl.gz")):
        rows = read_rows(path)
        for row in rows:
            row["episode"] = "episode-b"
        write_rows(path, rows)
    train = generate(first, tmp_path / "train")
    test = generate(second, tmp_path / "test", split="test")

    with pytest.raises(ValueError, match="split"):
        load_object_dataset([train, test])


def update_payload(manifest, key, rows):
    file = manifest.with_name(f"{key}.jsonl.gz")
    write_rows(file, rows)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    metadata["files"][key]["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(metadata), encoding="utf-8")


def test_runtime_loader_is_independent_of_labels_and_training_checks_label_hash(
    tmp_path,
):
    manifest = generate(source_episode(tmp_path / "converted"), tmp_path / "generated")
    expected = load_object_observations(manifest)
    labels = manifest.with_name("labels.jsonl.gz")
    modified = read_rows(labels)
    modified[0]["leader_actor_origin_xyyaw"][0] = 999.0
    write_rows(labels, modified)

    assert load_object_observations(manifest) == expected
    with pytest.raises(ValueError, match="SHA256"):
        load_object_dataset([manifest])

    update_payload(manifest, "labels", modified)
    (episode,) = load_object_dataset([manifest])
    assert episode.observations == expected
    assert episode.labels[0].leader_actor_origin_xyyaw[0] == 999.0


@pytest.mark.parametrize(
    ("key", "field", "value"),
    [
        ("labels", "measurement_timestamp", 0.02),
        ("labels", "capture_frame", 9),
        ("labels", "reference_point", "leader_box_center"),
        ("observations", "available_timestamp", -0.1),
        ("observations", "available_timestamp", 0.1),
        ("observations", "frame_id", "world"),
        ("observations", "reference_point", "leader_box_center"),
        ("observations", "capture_frame", 9),
    ],
)
def test_loader_rejects_payload_contract_mismatch_after_valid_hash(
    tmp_path, key, field, value
):
    manifest = generate(source_episode(tmp_path / "converted"), tmp_path / "generated")
    rows = read_rows(manifest.with_name(f"{key}.jsonl.gz"))
    target = rows[0] if key == "labels" else rows[0]["measurement"]
    target[field] = value
    update_payload(manifest, key, rows)

    with pytest.raises(ValueError):
        load_object_dataset([manifest])


def test_loader_rejects_tampered_embedded_profile(tmp_path):
    manifest = generate(source_episode(tmp_path / "converted"), tmp_path / "generated")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    metadata["sensor_profile"]["range_std_base_m"] = 0.5
    manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="profile SHA256"):
        load_object_dataset([manifest])


@pytest.mark.parametrize("change", ["missing_file", "missing_speed", "wrong_time"])
def test_incomplete_ego_inputs_are_unqualified(tmp_path, change):
    source = source_episode(tmp_path / "converted")
    ego = source.with_name("observation.jsonl.gz")
    rows = read_rows(ego)
    if change == "missing_file":
        ego.unlink()
    elif change == "missing_speed":
        del rows[0]["follower_speed_mps"]
        write_rows(ego, rows)
    else:
        rows[0]["timestamp_s"] += 0.01
        write_rows(ego, rows)
    output = tmp_path / "generated"

    with pytest.raises(ValueError, match="ego|telemetry|join"):
        generate(source, output)
    assert not output.exists()


def test_dataset_imports_without_carla_or_rgb_pipeline():
    code = """
import sys

class RejectLegacyImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'carla', 'cv2', 'ultralytics', 'torch'}:
            raise RuntimeError(fullname)
        if fullname.startswith('leader_following.perception.'):
            raise RuntimeError(fullname)

sys.meta_path.insert(0, RejectLegacyImports())
from leader_following.evaluation import object_dataset
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_interval_gyro_contract_survives_generation_and_loading(tmp_path):
    source = source_episode(tmp_path / "source")
    ego_path = source.with_name("observation.jsonl.gz")
    rows = read_rows(ego_path)
    for row in rows:
        row["yaw_rate_interval_s"] = 0.1
    write_rows(ego_path, rows)
    manifest = generate(source, tmp_path / "dataset")
    (episode,) = load_object_dataset([manifest], config_path=CONFIG)
    assert all(obs.ego.yaw_rate_interval_s == 0.1 for obs in episode.observations)


def test_legacy_object_payload_without_interval_field_still_loads_as_instantaneous(
    tmp_path,
):
    source = source_episode(tmp_path / "source")
    manifest = generate(source, tmp_path / "dataset")
    observation_path = manifest.with_name("observations.jsonl.gz")
    rows = read_rows(observation_path)
    for row in rows:
        del row["ego"]["yaw_rate_interval_s"]
    update_payload(manifest, "observations", rows)
    (episode,) = load_object_dataset([manifest], config_path=CONFIG)
    assert all(obs.ego.yaw_rate_interval_s == 0.0 for obs in episode.observations)


def test_new_kinematic_dataset_refuses_legacy_command_steering(tmp_path):
    source = source_episode(tmp_path / "source")
    ego_path = source.with_name("observation.jsonl.gz")
    rows = read_rows(ego_path)
    for row in rows:
        del row["steering_is_actual"]
    write_rows(ego_path, rows)
    with pytest.raises(ValueError, match="actual"):
        generate(source, tmp_path / "rejected")


def test_actual_steering_provenance_roundtrip_and_legacy_payload(tmp_path):
    manifest = generate(source_episode(tmp_path / "source"), tmp_path / "dataset")
    (episode,) = load_object_dataset([manifest], config_path=CONFIG)
    assert all(row.ego.steering_is_actual for row in episode.observations)
    path = manifest.with_name("observations.jsonl.gz")
    rows = read_rows(path)
    for row in rows:
        del row["ego"]["steering_is_actual"]
    update_payload(manifest, "observations", rows)
    (legacy,) = load_object_dataset([manifest], config_path=CONFIG)
    assert all(not row.ego.steering_is_actual for row in legacy.observations)
    with pytest.raises(ValueError, match="actual"):
        ObjectStateEstimator(load_benchmark(CONFIG)["estimation"]).update(
            legacy.observations[0]
        )


@pytest.mark.parametrize("actual,interval", [(False, 0.1), (True, 0.0), (True, 0.05)])
def test_calibrated_generation_refuses_wrong_encoder_or_interval_contract(
    tmp_path, actual, interval
):
    source = source_episode(tmp_path / "source")
    path = source.with_name("observation.jsonl.gz")
    rows = read_rows(path)
    for row in rows:
        row.update(steering_is_actual=actual, yaw_rate_interval_s=interval)
    write_rows(path, rows)
    config = tmp_path / "calibrated.toml"
    config.write_text(
        CONFIG.read_text().replace('"nestlinger_kinematic"', '"nestlinger_calibrated"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="actual|interval"):
        generate_object_dataset(
            source,
            config,
            tmp_path / "rejected",
            profile_name="zero",
            seed=1,
            route_group="test-family",
            split="train",
        )
    assert not (tmp_path / "rejected").exists()


def test_calibrated_dataset_roundtrip_preserves_frozen_config_and_sampling(tmp_path):
    source = source_episode(tmp_path / "source")
    path = source.with_name("observation.jsonl.gz")
    rows = read_rows(path)
    for row in rows:
        row["yaw_rate_interval_s"] = 0.1
    write_rows(path, rows)
    config = tmp_path / "calibrated.toml"
    config.write_text(
        CONFIG.read_text().replace('"nestlinger_kinematic"', '"nestlinger_calibrated"'),
        encoding="utf-8",
    )
    manifest = generate_object_dataset(
        source,
        config,
        tmp_path / "dataset",
        profile_name="zero",
        seed=1,
        route_group="test-family",
        split="train",
    )
    (episode,) = load_object_dataset([manifest], config_path=config)
    assert (
        episode.metadata["config_sha256"]
        == hashlib.sha256(config.read_bytes()).hexdigest()
    )
    estimator = ObjectStateEstimator(load_benchmark(config)["estimation"])
    for obs in episode.observations:
        assert obs.ego.steering_is_actual
        assert obs.ego.yaw_rate_interval_s == 0.1
        estimator.update(obs)
