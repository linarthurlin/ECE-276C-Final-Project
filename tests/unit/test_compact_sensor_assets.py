import gzip
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/maintenance/compact_sensor_assets.py"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def receipt(root, mode, *, exit_code=0):
    dest = root / f"results/sensor-migration/{mode}.json"
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), f"--{mode}", "--root", str(root), "--output", str(dest)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    return json.loads(dest.read_bytes())


def dataset(root, *, label_time=1.0, relative_x=3.0, with_manifest=True):
    dataset_dir = root / "data/pilot"
    episode_dir = dataset_dir / "episode"
    key = {"episode": "episode", "frame": 7, "timestamp_s": 1.0, "epoch": 1, "target_id": 0}
    obs = write_json(episode_dir / "observations.json", [{
        **key,
        "ego": {"frame": 7, "timestamp": 1.0, "follower_speed_mps": 2.0, "rgb": "fake-media"},
        "odometry": [1.0, 2.0, math.pi / 2],
        "motion_odom": [999, 999, 999],
        "mask_path": "episode/000007.mask",
    }])
    label = write_json(episode_dir / "labels.json", [{
        **key, "timestamp_s": label_time,
        "relative_pose": [relative_x, 4.0, math.pi / 2],
        "state_odom": [30.0, 40.0, 0.2, 5.0],
    }])
    if with_manifest:
        write_json(dataset_dir / "manifest.json", {"route_sha256": "route", "episodes": [{
            "episode": "episode", "route_group": "curve", "split": "validation",
            "labels": "episode/labels.json", "observations": "episode/observations.json",
            "sha256": {"labels": sha(label), "observations": sha(obs)},
        }]})
    return obs, label


def snapshot(root, *, observation_time=3.0, camera_time=3.0):
    directory = root / "results/legacy-pair/baseline"
    directory.mkdir(parents=True)
    path = directory / "snapshots.jsonl"
    row = {
        "schema_version": 1,
        "snapshot": {
            "camera": {"frame": 8, "timestamp": camera_time, "rgb": {"rgb_base64": "fake-media"}},
            "observation": {"frame": 8, "timestamp": observation_time, "follower_speed_mps": 2.0},
            "observer": {
                "follower_position": [1, 2, 3], "leader_position": [4, 6, 7],
                "follower_heading_rad": 0.1, "leader_heading_rad": 0.2,
            },
            "track": {"status": "TRACKED", "mask": {"rgb_base64": "fake-media"}},
            "controller": {"used_fallback": False, "acceleration_request_mps2": 0.4},
        },
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_json(directory / "manifest.json", {"method": "baseline", "snapshots_sha256": sha(path)})
    return path


def test_numeric_conversion_preserves_aligned_geometry_and_source_hashes(tmp_path):
    observation, label = dataset(tmp_path)
    traces = snapshot(tmp_path)
    binary = tmp_path / "results/legacy-pair/clip.mp4"
    binary.write_bytes(b"fake-media")
    original_log = tmp_path / "results/legacy-pair/controller.log"
    original_log.write_text("solver diagnostics\n")

    report = receipt(tmp_path, "convert")
    episodes = {item["kind"]: item for item in report["conversions"]}
    data, run = episodes["dataset"], episodes["snapshot"]
    assert data["episode"] == "episode"
    assert data["split"] == "validation"
    assert data["route_group"] == "curve"
    assert data["source"]["labels"]["sha256"] == sha(label)
    assert run["source"]["snapshots"]["sha256"] == sha(traces)
    assert run["media_replay_available"] is False
    assert data["rows"] == run["rows"] == 1
    for item in episodes.values():
        for file in item["outputs"].values():
            assert sha(tmp_path / file["path"]) == file["sha256"]
            assert all("fake-media" not in str(row) for row in jsonl(tmp_path / file["path"]))

    truth = jsonl(tmp_path / data["outputs"]["truth"]["path"])[0]
    obs = jsonl(tmp_path / data["outputs"]["observation"]["path"])[0]
    geometry = jsonl(tmp_path / data["outputs"]["derived_geometry"]["path"])[0]
    assert truth["relative_leader_actor_origin_xyyaw"][:2] == [3, 4]
    assert geometry["leader_xyyaw_in_estimated_ego_odometry"] == pytest.approx([-3, 5, -math.pi])
    assert obs["ego_pose_source"] == "estimated_odometry"
    assert obs["ego_xyyaw"] == [1, 2, math.pi / 2]
    assert "motion_odom" not in str(obs)
    assert truth["frame"] == obs["frame"] == 7
    assert truth["timestamp_s"] == obs["timestamp_s"] == 1.0

    run_truth = jsonl(tmp_path / run["outputs"]["truth"]["path"])[0]
    run_obs = jsonl(tmp_path / run["outputs"]["observation"]["path"])[0]
    assert run_truth["ego_actor_origin_xyz_m"] == [1, 2, 3]
    assert run_truth["leader_actor_origin_xyz_m"] == [4, 6, 7]
    assert "leader_actor_origin_xyz_m" not in run_obs
    with ZipFile(tmp_path / report["legacy_metadata"]["archive"]["path"]) as archive:
        assert archive.read("results/legacy-pair/controller.log") == original_log.read_bytes()
        assert archive.read(label.relative_to(tmp_path).as_posix()) == label.read_bytes()
        assert b"fake-media" not in archive.read(observation.relative_to(tmp_path).as_posix())
        assert str(binary.relative_to(tmp_path).as_posix()) not in archive.namelist()
    assert report["legacy_metadata"]["skipped_binary"][".mp4"]["files"] == 1
    assert traces.exists() and label.exists() and binary.exists()


def test_numeric_conversion_retains_actual_steering_boolean(tmp_path):
    observation, _ = dataset(tmp_path)
    source = json.loads(observation.read_bytes())
    source[0]["ego"].update(steering=0.1, steering_is_actual=True)
    write_json(observation, source)
    # Refresh the fixture manifest rather than bypassing its identity check.
    manifest_path = observation.parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["episodes"][0]["sha256"]["observations"] = sha(observation)
    write_json(manifest_path, manifest)
    report = receipt(tmp_path, "convert")
    converted = next(item for item in report["conversions"] if item["kind"] == "dataset")
    row = jsonl(tmp_path / converted["outputs"]["observation"]["path"])[0]
    assert row["steering_is_actual"] is True
    assert row["steering"] == 0.1


@pytest.mark.parametrize(
    ("label_time", "relative_x", "reason"),
    [(1.1, 3.0, "join mismatch"), (1.0, float("nan"), "non-finite")],
)
def test_rejects_invalid_dataset_alignment_and_values(tmp_path, label_time, relative_x, reason):
    dataset(tmp_path, label_time=label_time, relative_x=relative_x)
    report = receipt(tmp_path, "convert", exit_code=2)
    assert report["conversions"] == []
    assert reason in report["review"][0]["reason"]


def test_rejects_snapshot_clock_mismatch(tmp_path):
    snapshot(tmp_path, observation_time=3.1)
    report = receipt(tmp_path, "convert", exit_code=2)
    assert report["conversions"] == []
    assert "observation clock mismatch" in report["review"][0]["reason"]


def test_rejects_snapshot_digest_mismatch(tmp_path):
    traces = snapshot(tmp_path)
    traces.write_bytes(traces.read_bytes().replace(b"fake-media", b"modified-media"))
    report = receipt(tmp_path, "convert", exit_code=2)
    assert report["conversions"] == []
    assert "SHA256 differs" in report["review"][0]["reason"]


def test_legacy_leader_label_is_preserved_without_an_invented_ego_pose(tmp_path):
    observation, label = dataset(tmp_path, with_manifest=False)
    labels = json.loads(label.read_bytes())
    labels[0].pop("relative_pose")
    write_json(label, labels)
    observations = json.loads(observation.read_bytes())
    observations[0].pop("odometry")
    observations[0].pop("ego")
    write_json(observation, observations)

    compact = receipt(tmp_path, "convert")
    conversion = compact["conversions"][0]
    assert conversion["coverage"] == "partial_geometry"
    assert list(conversion["outputs"]) == ["truth"]
    truth = jsonl(tmp_path / conversion["outputs"]["truth"]["path"])[0]
    assert truth["leader_actor_origin_xyyaw_in_capture_initial_ego_frame"] == [30, 40, 0.2]


def test_inventory_excludes_repository_and_environment_contents(tmp_path):
    dataset(tmp_path, with_manifest=False)
    write_json(tmp_path / ".git/objects/hidden.json", {})
    write_json(tmp_path / ".venv-gpu/hash.json", {})
    inventory = receipt(tmp_path, "inventory")
    assert inventory["roots"]["data"]["files"] == 2
    assert inventory["roots"]["data"]["bytes"] > 0
    assert not any(entry["path"].startswith((".git/", ".venv")) for entry in inventory["files"])
    compact = receipt(tmp_path, "convert")
    assert compact["conversions"][0]["split"] is None
    assert compact["conversions"][0]["source"]["manifest"] is None


def test_compaction_preserves_interval_gyro_semantics():
    from scripts.maintenance.compact_sensor_assets import telemetry
    assert telemetry({"yaw_rate_interval_s": 0.05}) == {"yaw_rate_interval_s": 0.05}
    assert "yaw_rate_interval_s" not in telemetry({})
