"""Read the single shared benchmark configuration and verify local inputs."""

import hashlib
import json
from math import isfinite
from numbers import Real
import tomllib
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def validate_odometry_calibration(config) -> float:
    """Bind an explicit calibrated policy to its local, immutable constants.

    Read only the small configuration receipt, never its source telemetry or
    labels. This also protects direct estimator construction without a loader.
    """
    coefficient = config.get("odometry_sideslip_coefficient_s2_per_m")
    if (
        isinstance(coefficient, bool)
        or not isinstance(coefficient, Real)
        or not isfinite(coefficient)
        or coefficient < 0
    ):
        raise ValueError("Odometry sideslip coefficient must be finite and nonnegative")
    relative = config.get("odometry_sideslip_calibration_receipt")
    digest = config.get("odometry_sideslip_calibration_sha256")
    if (
        not isinstance(relative, str)
        or not relative
        or Path(relative).is_absolute()
        or not isinstance(digest, str)
        or len(digest) != 64
    ):
        raise ValueError("Missing or invalid odometry calibration identity")
    path = (_PROJECT_ROOT / relative).resolve()
    try:
        path.relative_to(_PROJECT_ROOT.resolve())
        payload = path.read_bytes()
        receipt = json.loads(payload)
    except (OSError, ValueError) as error:
        raise ValueError("Invalid odometry calibration receipt") from error
    geometry = {
        name: config.get(name)
        for name in (
            "odometry_wheelbase_m",
            "odometry_rear_axle_to_actor_origin_m",
            "odometry_velocity_reference_x_m",
        )
    }
    if (
        hashlib.sha256(payload).hexdigest() != digest
        or not isinstance(receipt, dict)
        or receipt.get("schema") != "nestlinger-sideslip-calibration-v1"
        or receipt.get("policy") != "nestlinger_calibrated"
        or type(receipt.get("coefficient_s2_per_m")) not in (int, float)
        or receipt.get("coefficient_s2_per_m") != coefficient
        or receipt.get("geometry") != geometry
        or receipt.get("gyro_sampling") != "preceding_interval_mean"
        or receipt.get("status") != "DEVELOPMENT"
    ):
        raise ValueError(
            "Odometry calibration hash, coefficient, geometry or sampling mismatch"
        )
    return float(coefficient)


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_benchmark(path: Path) -> dict:
    with path.open("rb") as file:
        config = tomllib.load(file)
    estimation = config.get("estimation", {})
    if estimation.get("odometry_model") == "nestlinger_calibrated":
        validate_odometry_calibration(estimation)
    return config


def sensor_profile(config: dict, name: str | None = None):
    """Build the single shared artificial sensor profile from benchmark TOML."""
    from dataclasses import fields
    from leader_following.sensors.virtual_mobileye import SensorProfile

    sensor = config["sensor"]
    selected = sensor["profile"] if name is None else name
    if selected not in sensor["profiles"]:
        raise ValueError(f"Unknown sensor profile {selected!r}")
    allowed = {item.name for item in fields(SensorProfile)}
    values = {key: value for key, value in sensor.items() if key in allowed}
    values.update(sensor["profiles"][selected])
    return SensorProfile(**values)
