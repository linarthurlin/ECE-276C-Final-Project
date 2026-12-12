"""Generate and validate numeric Virtual Mobileye episodes offline."""

import gzip
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from math import isclose, isfinite
from pathlib import Path

from leader_following.config import file_digest, load_benchmark, sensor_profile
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import (
    ObjectMeasurement,
    PlanarPose,
    SensorProfile,
    SensorTruth,
    VirtualMobileye,
)


SCHEMA = "virtual-mobileye-object-episode-v1"
SENSOR_VERSION = "virtual-mobileye-polar-ar1-v1"
FRAME = "ego_actor_origin_xy_left"
REFERENCE = "leader_actor_origin"
SPLITS = ("train", "validation", "test")
GEOMETRY_FRAMES = {
    "truth.jsonl.gz": "carla_world_xy_left",
    "derived-geometry.jsonl.gz": "capture_estimated_ego_odometry_xy_left",
}
TELEMETRY = {field.name for field in fields(EgoTelemetry)} - {
    "frame",
    "timestamp",
    "yaw_rate_interval_s",
    "steering_is_actual",
}
MEASUREMENT_FIELDS = {field.name for field in fields(ObjectMeasurement)}
PROFILE_FIELDS = {field.name for field in fields(SensorProfile)}


@dataclass(frozen=True, slots=True)
class ObjectLabel:
    """Offline actor-origin geometry at exposure, in the declared source frame."""

    episode: str
    capture_frame: int
    measurement_timestamp: float
    ego_actor_origin_xyyaw: tuple[float, float, float]
    leader_actor_origin_xyyaw: tuple[float, float, float]
    frame_id: str
    reference_point: str


@dataclass(frozen=True, slots=True)
class ObjectEpisode:
    metadata: dict
    observations: tuple[ObjectRuntimeObservation, ...]
    labels: tuple[ObjectLabel, ...]


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json(value) -> bytes:
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read {path}") from exc


def _json_rows(path: Path, payload: bytes) -> list[dict]:
    try:
        rows = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError(f"Invalid gzipped JSONL stream: {path}") from exc
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected nonempty JSON object rows in {path}")
    return rows


def _text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _actual_steering_flag(ego):
    flag = ego.get("steering_is_actual", False)
    if type(flag) is not bool:
        raise ValueError("actual steering provenance must be bool")
    return flag


def _float(value, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be finite numeric data")
    return float(value)


def _integer(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _triple(value, name: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain three numbers")
    x, y, third = value
    return _float(x, name), _float(y, name), _float(third, name)


def _clock(frame, timestamp) -> tuple[int, float]:
    return _integer(frame, "capture frame"), _float(timestamp, "exposure timestamp")


def _check_order(
    previous: tuple[int, float] | None, current: tuple[int, float]
) -> None:
    if previous is not None and (
        current[0] <= previous[0] or current[1] <= previous[1]
    ):
        raise ValueError("Capture frame and exposure timestamp must strictly increase")


def _source_poses(row: dict, source_name: str):
    if source_name == "truth.jsonl.gz":
        ego_x, ego_y, _ = _triple(row.get("ego_actor_origin_xyz_m"), "ego actor XYZ")
        lead_x, lead_y, _ = _triple(
            row.get("leader_actor_origin_xyz_m"), "leader actor XYZ"
        )
        return (
            (ego_x, -ego_y, -_float(row.get("ego_carla_yaw_rad"), "ego CARLA yaw")),
            (
                lead_x,
                -lead_y,
                -_float(row.get("leader_carla_yaw_rad"), "leader CARLA yaw"),
            ),
        )
    return (
        _triple(row.get("ego_xyyaw"), "ego derived XY yaw"),
        _triple(
            row.get("leader_xyyaw_in_estimated_ego_odometry"), "leader derived XY yaw"
        ),
    )


def _encode_rows(rows: list[dict]) -> bytes:
    return gzip.compress(b"".join(_json(row) + b"\n" for row in rows), mtime=0)


def generate_object_dataset(
    source: Path,
    config_path: Path,
    output: Path,
    *,
    profile_name: str,
    seed: int,
    route_group: str,
    split: str,
) -> Path:
    """Generate one numeric episode from a compact trajectory and its ego stream."""

    if source.name not in GEOMETRY_FRAMES:
        raise ValueError("Source must be truth.jsonl.gz or derived-geometry.jsonl.gz")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    _text(route_group, "route group")
    _integer(seed, "sensor seed")
    config = load_benchmark(config_path)
    if config["sensor"].get("model_version") != SENSOR_VERSION:
        raise ValueError("Benchmark sensor model version does not match this generator")
    profile = sensor_profile(config, profile_name)
    sensor = VirtualMobileye(profile, seed)

    ego_path = source.with_name("observation.jsonl.gz")
    geometry_payload, ego_payload = _read_bytes(source), _read_bytes(ego_path)
    geometry_rows, ego_rows = (
        _json_rows(source, geometry_payload),
        _json_rows(ego_path, ego_payload),
    )
    if len(geometry_rows) != len(ego_rows):
        raise ValueError("Geometry and ego streams have different join lengths")
    episode = _text(geometry_rows[0].get("episode"), "source episode")
    label_frame = GEOMETRY_FRAMES[source.name]
    observations, labels = [], []
    previous = None

    for geometry, ego in zip(geometry_rows, ego_rows, strict=True):
        current = _clock(geometry.get("frame"), geometry.get("timestamp_s"))
        _check_order(previous, current)
        previous_time = None if previous is None else previous[1]
        previous = current
        if (
            _clock(ego.get("frame"), ego.get("timestamp_s")) != current
            or geometry.get("episode") != episode
            or ego.get("episode") != episode
            or any(
                geometry.get(key) != ego.get(key)
                for key in ("epoch", "odometry_epoch", "target_id")
            )
        ):
            raise ValueError(f"Geometry and ego join mismatch at frame {current[0]}")

        frame, timestamp = current
        telemetry = EgoTelemetry(
            frame=frame,
            timestamp=timestamp,
            steering_is_actual=_actual_steering_flag(ego),
            yaw_rate_interval_s=_float(
                ego.get("yaw_rate_interval_s", 0.0), "gyro interval"
            ),
            **{
                name: _float(ego.get(name), f"ego telemetry {name}")
                for name in TELEMETRY
            },
        )
        policy = config.get("estimation", {}).get("odometry_model")
        if (
            policy in ("nestlinger_kinematic", "nestlinger_calibrated")
            and not telemetry.steering_is_actual
        ):
            raise ValueError(
                "Nestlinger dataset generation requires actual wheel-angle telemetry"
            )
        if policy == "nestlinger_calibrated" and (
            telemetry.yaw_rate_interval_s <= 0
            or (
                previous_time is not None
                and not isclose(
                    telemetry.yaw_rate_interval_s,
                    timestamp - previous_time,
                    rel_tol=1e-7,
                    abs_tol=1e-8,
                )
            )
        ):
            raise ValueError(
                "Calibrated dataset gyro interval must cover the exposure interval"
            )
        ego_pose, leader_pose = _source_poses(geometry, source.name)
        # The source contains one known leader. Legacy tracker IDs are join keys.
        measurement = sensor.sample(
            SensorTruth(
                timestamp, frame, PlanarPose(*ego_pose), PlanarPose(*leader_pose), 0
            )
        )
        observations.append(
            {"ego": asdict(telemetry), "measurement": asdict(measurement)}
        )
        labels.append(
            asdict(
                ObjectLabel(
                    episode,
                    frame,
                    timestamp,
                    ego_pose,
                    leader_pose,
                    label_frame,
                    REFERENCE,
                )
            )
        )

    streams = {
        "observations": _encode_rows(observations),
        "labels": _encode_rows(labels),
    }
    profile_fields = asdict(profile)
    manifest = {
        "schema": SCHEMA,
        "episode": episode,
        "sensor_seed": seed,
        "sensor_model_version": SENSOR_VERSION,
        "sensor_profile_name": profile_name,
        "sensor_profile": profile_fields,
        "sensor_profile_sha256": _sha256(_json(profile_fields)),
        "config_sha256": file_digest(config_path),
        "source_geometry": source.name,
        "source_sha256": {
            "geometry": _sha256(geometry_payload),
            "ego_telemetry": _sha256(ego_payload),
        },
        "source_trajectory_sha256": _sha256(_json(geometry_rows)),
        "route_group": route_group,
        "trajectory_family": route_group,
        "split": split,
        "frame_id": FRAME,
        "reference_point": REFERENCE,
        "label_frame_id": label_frame,
        "rows": len(observations),
        "files": {
            name: {"sha256": _sha256(payload)} for name, payload in streams.items()
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, payload in streams.items():
        (output / f"{name}.jsonl.gz").write_bytes(payload)
    manifest_path = output / "manifest.json"
    manifest_path.write_bytes(_json(manifest) + b"\n")
    return manifest_path


def _check_sha256(digest, field: str) -> None:
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise ValueError(f"Invalid SHA256 for {field}")


def _manifest(path: Path, config: dict | None, config_sha: str | None) -> dict:
    metadata = json.loads(_read_bytes(path))
    if not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA:
        raise ValueError("Unsupported object dataset manifest schema")
    if metadata.get("sensor_model_version") != SENSOR_VERSION:
        raise ValueError("Unsupported object dataset sensor model version")
    _text(metadata.get("episode"), "episode")
    _integer(metadata.get("sensor_seed"), "sensor seed")
    name = _text(metadata.get("sensor_profile_name"), "sensor profile name")
    family = _text(metadata.get("trajectory_family"), "trajectory family")
    if metadata.get("route_group") != family or metadata.get("split") not in SPLITS:
        raise ValueError("Invalid route family or split")
    if _integer(metadata.get("rows"), "row count") == 0:
        raise ValueError("Dataset must contain at least one row")
    geometry = _text(metadata.get("source_geometry"), "source geometry")
    if (
        metadata.get("frame_id") != FRAME
        or metadata.get("reference_point") != REFERENCE
        or geometry not in GEOMETRY_FRAMES
        or metadata.get("label_frame_id") != GEOMETRY_FRAMES[geometry]
    ):
        raise ValueError(
            "Unexpected measurement or label coordinate frame/reference point"
        )
    for key in ("config_sha256", "sensor_profile_sha256", "source_trajectory_sha256"):
        _check_sha256(metadata.get(key), key)
    source_hashes = metadata.get("source_sha256")
    if not isinstance(source_hashes, dict) or source_hashes.keys() != {
        "geometry",
        "ego_telemetry",
    }:
        raise ValueError("Missing source SHA256 digests")
    for name_in_source, digest in source_hashes.items():
        _check_sha256(digest, name_in_source)

    profile = metadata.get("sensor_profile")
    if not isinstance(profile, dict) or profile.keys() != PROFILE_FIELDS:
        raise ValueError("Unexpected embedded sensor profile fields")
    SensorProfile(**profile)
    if _sha256(_json(profile)) != metadata["sensor_profile_sha256"]:
        raise ValueError("Sensor profile SHA256 mismatch")
    if config is not None and (
        metadata["config_sha256"] != config_sha
        or config["sensor"].get("model_version") != SENSOR_VERSION
        or profile != asdict(sensor_profile(config, name))
    ):
        raise ValueError("Benchmark configuration SHA256/version/profile mismatch")

    files = metadata.get("files")
    if not isinstance(files, dict) or files.keys() != {"observations", "labels"}:
        raise ValueError("Unexpected object dataset stream list")
    for stream, description in files.items():
        if not isinstance(description, dict):
            raise ValueError(f"Missing SHA256 record for {stream}")
        _check_sha256(description.get("sha256"), stream)
    return metadata


def _verified_rows(path: Path, metadata: dict, stream: str) -> list[dict]:
    path = path.with_name(f"{stream}.jsonl.gz")
    payload = _read_bytes(path)
    if _sha256(payload) != metadata["files"][stream]["sha256"]:
        raise ValueError(f"SHA256 mismatch for {path}")
    rows = _json_rows(path, payload)
    if len(rows) != metadata["rows"]:
        raise ValueError(f"Row count mismatch for {path}")
    return rows


def _observations(path: Path, metadata: dict) -> tuple[ObjectRuntimeObservation, ...]:
    result = []
    previous = None
    latency = metadata["sensor_profile"]["latency_s"]
    for row in _verified_rows(path, metadata, "observations"):
        if row.keys() != {"ego", "measurement"}:
            raise ValueError("Unexpected runtime observation fields")
        ego, measurement = row["ego"], row["measurement"]
        required = TELEMETRY | {"frame", "timestamp"}
        optional = {"yaw_rate_interval_s", "steering_is_actual"}
        if (
            not isinstance(ego, dict)
            or not required <= ego.keys()
            or ego.keys() - required - optional
        ):
            raise ValueError("Unexpected ego telemetry fields")
        if (
            not isinstance(measurement, dict)
            or measurement.keys() != MEASUREMENT_FIELDS
        ):
            raise ValueError("Unexpected measurement fields")
        current = _clock(ego["frame"], ego["timestamp"])
        _check_order(previous, current)
        previous = current
        if (
            _clock(measurement["capture_frame"], measurement["measurement_timestamp"])
            != current
            or _float(measurement["available_timestamp"], "availability timestamp")
            != current[1] + latency
            or measurement["frame_id"] != FRAME
            or measurement["reference_point"] != REFERENCE
        ):
            raise ValueError("Measurement frame/reference point/clock mismatch")
        if type(measurement["valid"]) is not bool or not isinstance(
            measurement["reason"], str
        ):
            raise ValueError("Invalid measurement validity metadata")
        _integer(measurement["track_id"], "logical track ID")
        xy = measurement["relative_position_xy"]
        if xy is not None:
            if not isinstance(xy, list) or len(xy) != 2:
                raise ValueError("Measurement XY must contain two numbers")
            measurement["relative_position_xy"] = tuple(
                _float(value, "measured XY") for value in xy
            )
        result.append(
            ObjectRuntimeObservation(
                EgoTelemetry(
                    *current,
                    steering_is_actual=_actual_steering_flag(ego),
                    yaw_rate_interval_s=_float(
                        ego.get("yaw_rate_interval_s", 0.0), "gyro interval"
                    ),
                    **{name: _float(ego[name], name) for name in TELEMETRY},
                ),
                ObjectMeasurement(**measurement),
            )
        )
    return tuple(result)


def _labels(
    path: Path, metadata: dict, observations: tuple[ObjectRuntimeObservation, ...]
) -> tuple[ObjectLabel, ...]:
    result = []
    expected_fields = {field.name for field in fields(ObjectLabel)}
    for row, obs in zip(
        _verified_rows(path, metadata, "labels"), observations, strict=True
    ):
        if row.keys() != expected_fields:
            raise ValueError("Unexpected offline label fields")
        if (
            _clock(row["capture_frame"], row["measurement_timestamp"])
            != (obs.ego.frame, obs.ego.timestamp)
            or row["episode"] != metadata["episode"]
            or row["frame_id"] != metadata["label_frame_id"]
            or row["reference_point"] != REFERENCE
        ):
            raise ValueError("Label episode/clock/frame/reference point mismatch")
        row["ego_actor_origin_xyyaw"] = _triple(
            row["ego_actor_origin_xyyaw"], "label ego pose"
        )
        row["leader_actor_origin_xyyaw"] = _triple(
            row["leader_actor_origin_xyyaw"], "label leader pose"
        )
        result.append(ObjectLabel(**row))
    return tuple(result)


def load_object_observations(path: Path) -> tuple[ObjectRuntimeObservation, ...]:
    """Validate and read the runtime stream without opening the label payload."""

    return _observations(path, _manifest(path, config=None, config_sha=None))


def load_object_dataset(
    manifests: Iterable[Path], *, config_path: Path | None = None
) -> tuple[ObjectEpisode, ...]:
    """Check all split assignments before loading any observation or label rows."""

    config = load_benchmark(config_path) if config_path is not None else None
    config_sha = file_digest(config_path) if config_path is not None else None
    episodes = [(path, _manifest(path, config, config_sha)) for path in manifests]
    splits = {}
    for _, metadata in episodes:
        for key in ("trajectory_family", "source_trajectory_sha256", "episode"):
            identity = (key, metadata[key])
            split = metadata["split"]
            if splits.setdefault(identity, split) != split:
                raise ValueError(f"Data split leak for {key} {metadata[key]!r}")

    results = []
    for path, metadata in episodes:
        observations = _observations(path, metadata)
        results.append(
            ObjectEpisode(metadata, observations, _labels(path, metadata, observations))
        )
    return tuple(results)
