"""Bounded, observer-only collection of physical CARLA route trajectories."""

import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from leader_following.runtime import EgoTelemetry
from leader_following.sim.scoring_geometry import capture_geometry_receipt
from leader_following.sim.ego_motion import TELEMETRY_CONTRACT, front_wheel_angle_sample, planar_speed_mps
from leader_following.sim.vehicle_physics import (
    ScenarioDriver,
    apply_vehicle_controls,
    observer_geometry,
    settled,
    validate_timestep,
    control_stride,
    tick_control_interval,
)


DEFAULT_EPISODE_DURATION_S = 35.0
INITIAL_PATH_GAP_M = 13.0
TARGET_SPEED_MPS = 2.0
MIN_ROUTE_PROGRESS_M = 20.0
MIN_COVERAGE = 0.95
MAX_YAW_RATE_DISCREPANCY_RPS = 0.03
MAX_INTEGRATED_YAW_ERROR_RAD = 0.10
_SPLIT_ORDER = {"development": 0, "train": 1, "validation": 2}
_RAW_FIELDS = ("truth.jsonl.gz", "observation.jsonl.gz", "physics.jsonl.gz")
COLLECTION_WEATHER_PRESETS = ("ClearNoon", "WetNoon", "HardRainSunset")
_WEATHER_FIELDS = (
    "cloudiness", "precipitation", "precipitation_deposits", "wind_intensity",
    "sun_azimuth_angle", "sun_altitude_angle", "fog_density", "fog_distance",
    "wetness", "fog_falloff", "scattering_intensity", "mie_scattering_scale",
    "rayleigh_scattering_scale", "dust_storm",
)


def validate_collection_weather_preset(preset):
    if not isinstance(preset, str) or preset not in COLLECTION_WEATHER_PRESETS:
        raise ValueError("weather_preset must be ClearNoon, WetNoon or HardRainSunset")
    return preset


def _prepare_collection_world(session, weather_preset, weather_parameters, provenance):
    """Set and archive weather after the owned session's possible world reload."""
    validate_collection_weather_preset(weather_preset)
    session.prepare_episode()
    world = session.world
    expected = getattr(weather_parameters, weather_preset)
    world.set_weather(expected)
    # CARLA applies this command on a world tick; immediate readback can still
    # describe the previous map default. This tick precedes vehicle settling.
    session.tick()
    actual = world.get_weather()
    values = {name: float(getattr(actual, name)) for name in _WEATHER_FIELDS}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Weather readback must contain finite fields")
    matches = all(math.isclose(values[name], float(getattr(expected, name)),
                               rel_tol=1e-6, abs_tol=1e-5) for name in _WEATHER_FIELDS)
    provenance["weather"] = {
        "preset": weather_preset, "actual": values, "preset_match": matches,
        "scope": "CARLA world weather; object-sensor noise unchanged; tire-friction effect unqualified",
    }
    if not matches:
        raise RuntimeError("Weather readback does not match the requested preset")
    return world


def select_reserved_routes(roster, *, include_development=False, route_ids=None):
    """Select reserved development/train/validation rows; final_test is never capturable."""
    if roster.get("status") != "reserved" or not isinstance(
        roster.get("reservations"), list
    ):
        raise ValueError("A successful route reservation receipt is required")
    allowed = {"train", "validation"}
    if include_development:
        allowed.add("development")
    requested = None if route_ids is None else set(route_ids)
    if requested is not None:
        final_ids = {
            row.get("route_id")
            for row in roster["reservations"]
            if row.get("split") == "final_test"
        }
        if requested & final_ids:
            raise ValueError("final_test routes cannot be captured")

    selected = []
    for source in roster["reservations"]:
        split = source.get("split")
        if split == "final_test":
            continue
        if split not in allowed:
            continue
        if requested is not None and source.get("route_id") not in requested:
            continue
        route = dict(source)
        if route.get("status", route.get("actual_status")) != "reserved":
            raise ValueError("Route {} is not reserved".format(route.get("route_id")))
        if not all(
            isinstance(route.get(name), str) and route[name]
            for name in (
                "route_id",
                "map",
                "family_id",
                "route_sha256",
            )
        ):
            raise ValueError("Reserved route is missing ID, map, family, or route hash")
        if len(route["route_sha256"]) != 64 or any(
            char not in "0123456789abcdef" for char in route["route_sha256"]
        ):
            raise ValueError("Reserved route has an invalid SHA256")
        if type(route.get("seed")) is not int or route["seed"] < 0:
            raise ValueError("Reserved route needs a nonnegative seed")
        points = route.get("xyz")
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError("Reserved route needs ordered XYZ geometry")
        selected.append(route)
    if requested is not None and {row["route_id"] for row in selected} != requested:
        raise ValueError(
            "Requested route IDs are missing or are not capturable reservations"
        )
    families = {}
    for route in selected:
        previous = families.setdefault(route["family_id"], route["split"])
        if previous != route["split"]:
            raise ValueError("A route family crosses dataset splits")
    return sorted(
        selected,
        key=lambda row: (_SPLIT_ORDER[row["split"]], row["map"], row["route_id"]),
    )


def _collection_speed_schedule(profile, duration_s, maximum_speed_mps):
    if profile == "stop_go":
        return ((0.0, 0.0), (2.0, maximum_speed_mps),
                (10.0, maximum_speed_mps), (12.0, 0.0),
                (16.0, 0.0), (18.0, maximum_speed_mps))
    if profile == "cruise":
        return ((0.0, maximum_speed_mps),)
    if profile == "accelerate_cruise":
        return ((0.0, 0.0), (duration_s * 0.2, maximum_speed_mps))
    raise ValueError("Unknown leader speed profile: {}".format(profile))


def collection_settings_for_route(
    route,
    collection_cfg,
    *,
    overrides=None,
    vehicle_cfg=None,
    minimum_body_clearance_m=1.0,
):
    """Resolve and validate one physical episode's reproducible capture settings."""
    settings = {
        "capture_id": None,
        "duration_s": float(collection_cfg.get("duration_s", DEFAULT_EPISODE_DURATION_S)),
        "initial_gap_m": float(collection_cfg.get("initial_path_gap_m", INITIAL_PATH_GAP_M)),
        "leader_speed_profile": "stop_go",
        "leader_speed_schedule_mps": None,
        "seed": int(route["seed"]),
        "maximum_speed_mps": float(collection_cfg.get("target_speed_mps", TARGET_SPEED_MPS)),
        "minimum_body_clearance_m": float(minimum_body_clearance_m),
    }
    route_settings = route.get("collection", {})
    if not isinstance(route_settings, dict):
        raise ValueError("route.collection must be an object")
    settings.update(route_settings)
    settings.update({key: value for key, value in (overrides or {}).items() if value is not None})

    capture_id = settings.get("capture_id")
    if capture_id is not None and (
        not isinstance(capture_id, str)
        or not capture_id
        or capture_id in (".", "..")
        or any(char in capture_id for char in "/\\")
    ):
        raise ValueError("capture_id must be a nonempty filename-safe ID")
    duration = settings["duration_s"]
    gap = settings["initial_gap_m"]
    maximum_speed = settings["maximum_speed_mps"]
    clearance = settings["minimum_body_clearance_m"]
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 30.0 <= duration <= 60.0:
        raise ValueError("Collection duration must be between 30 and 60 seconds")
    if any(
        not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
        for value in (gap, maximum_speed, clearance)
    ) or maximum_speed <= 0:
        raise ValueError("Collection gap, speed and clearance must be finite and nonnegative")
    vehicle_cfg = vehicle_cfg or {}
    safe_gap = (
        float(vehicle_cfg.get("ego_front_offset_m", 0.0))
        + float(vehicle_cfg.get("leader_rear_offset_m", 0.0))
        + clearance
    )
    if gap < safe_gap:
        raise ValueError(
            "Initial center gap {:.3f} m is below the configured safe minimum {:.3f} m".format(
                gap, safe_gap
            )
        )
    if type(settings["seed"]) is not int or settings["seed"] < 0:
        raise ValueError("Collection seed must be a nonnegative integer")

    schedule = settings.get("leader_speed_schedule_mps")
    if schedule is None:
        profile = settings["leader_speed_profile"]
        schedule = _collection_speed_schedule(profile, float(duration), maximum_speed)
    else:
        profile = "custom"
    if not isinstance(schedule, (list, tuple)) or not schedule:
        raise ValueError("Leader speed schedule must be a nonempty sequence")
    parsed = []
    previous_time = -1.0
    for point in schedule:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Leader speed schedule points must be [time_s, speed_mps]")
        time_s, speed_mps = point
        if (
            not isinstance(time_s, (int, float))
            or not isinstance(speed_mps, (int, float))
            or not math.isfinite(time_s)
            or not math.isfinite(speed_mps)
            or time_s < 0
            or time_s <= previous_time
            or time_s > duration
            or speed_mps < 0
            or speed_mps > maximum_speed
        ):
            raise ValueError("Leader speed schedule has invalid times or speeds")
        parsed.append([float(time_s), float(speed_mps)])
        previous_time = time_s
    if parsed[0][0] != 0.0:
        raise ValueError("Leader speed schedule must start at time zero")
    settings["duration_s"] = float(duration)
    settings["initial_gap_m"] = float(gap)
    settings["maximum_speed_mps"] = float(maximum_speed)
    settings["minimum_body_clearance_m"] = float(clearance)
    settings["leader_speed_profile"] = profile
    settings["leader_speed_schedule_mps"] = parsed
    return settings


def leader_target_speed(elapsed_s, maximum_speed_mps=TARGET_SPEED_MPS, *, schedule_mps=None):
    """A deterministic 2 m/s accelerate/cruise/stop/go scenario profile."""
    if (
        not math.isfinite(elapsed_s)
        or elapsed_s < 0
        or not math.isfinite(maximum_speed_mps)
        or maximum_speed_mps < 0
    ):
        raise ValueError("Elapsed episode time must be finite and nonnegative")
    if schedule_mps is not None:
        if elapsed_s <= schedule_mps[0][0]:
            return float(schedule_mps[0][1])
        for (left_t, left_v), (right_t, right_v) in zip(schedule_mps, schedule_mps[1:]):
            if elapsed_s <= right_t:
                fraction = (elapsed_s - left_t) / (right_t - left_t)
                return float(left_v + fraction * (right_v - left_v))
        return float(schedule_mps[-1][1])
    if elapsed_s < 2.0:
        return maximum_speed_mps * elapsed_s / 2.0
    if elapsed_s < 10.0:
        return maximum_speed_mps
    if elapsed_s < 12.0:
        return maximum_speed_mps * (12.0 - elapsed_s) / 2.0
    if elapsed_s < 16.0:
        return 0.0
    if elapsed_s < 18.0:
        return maximum_speed_mps * (elapsed_s - 16.0) / 2.0
    return maximum_speed_mps


def follower_target_speed(
    *,
    leader_actual_speed_mps,
    gap_m,
    desired_gap_m=INITIAL_PATH_GAP_M,
    gain_per_s=0.35,
    maximum_speed_mps=3.0,
):
    """Privileged scenario driver only; follow measured motion, not its setpoint."""
    if (
        not all(
            math.isfinite(value)
            for value in (
                leader_actual_speed_mps,
                gap_m,
                desired_gap_m,
                gain_per_s,
                maximum_speed_mps,
            )
        )
        or min(leader_actual_speed_mps, gap_m, desired_gap_m, gain_per_s) < 0
        or maximum_speed_mps <= 0
    ):
        raise ValueError("Follower target inputs must be finite and nonnegative")
    target = leader_actual_speed_mps + gain_per_s * (gap_m - desired_gap_m)
    return min(maximum_speed_mps, max(0.0, target))


def yaw_rate_consistency(
    *,
    previous_pose_yaw_rad,
    pose_yaw_rad,
    raw_angular_rate_rps,
    dt,
    cumulative_error_rad,
    cumulative_absolute_error_rad=0.0,
):
    """Compare measured angular velocity with pose-yaw delta without substituting either."""
    if (
        not all(
            math.isfinite(value)
            for value in (
                previous_pose_yaw_rad,
                pose_yaw_rad,
                raw_angular_rate_rps,
                dt,
                cumulative_error_rad,
                cumulative_absolute_error_rad,
            )
        )
        or dt <= 0
    ):
        raise ValueError("Yaw consistency inputs must be finite and dt positive")
    delta = math.atan2(
        math.sin(pose_yaw_rad - previous_pose_yaw_rad),
        math.cos(pose_yaw_rad - previous_pose_yaw_rad),
    )
    pose_rate = delta / dt
    error = raw_angular_rate_rps - pose_rate
    cumulative = cumulative_error_rad + error * dt
    return {
        "raw_angular_rate_rps": raw_angular_rate_rps,
        "pose_delta_yaw_rate_rps": pose_rate,
        "signed_discrepancy_rps": error,
        "absolute_discrepancy_rps": abs(error),
        "cumulative_integral_error_rad": cumulative,
        "cumulative_absolute_error_rad": cumulative_absolute_error_rad
        + abs(error * dt),
    }


def evaluate_episode_quality(
    physics_rows,
    *,
    expected_frames,
    settling_passed,
    collision_events,
    minimum_progress_m=MIN_ROUTE_PROGRESS_M,
    minimum_coverage=MIN_COVERAGE,
    maximum_vertical_speed_mps=0.15,
    maximum_height_deviation_m=0.15,
    maximum_yaw_rate_discrepancy_rps=MAX_YAW_RATE_DISCREPANCY_RPS,
    maximum_integrated_yaw_error_rad=MAX_INTEGRATED_YAW_ERROR_RAD,
    minimum_body_clearance_m=1.0,
):
    if type(expected_frames) is not int or expected_frames < 1:
        raise ValueError("Expected episode frames must be a positive integer")
    rows = [row for row in physics_rows if row.get("phase") == "motion"]
    frame_coverage = len(rows) / expected_frames
    checks = {"settling": "PASS" if settling_passed else "FAIL"}
    metrics = {
        "motion_frames": len(rows),
        "expected_frames": expected_frames,
        "frame_coverage": frame_coverage,
    }
    vertical_speeds, height_deviations, ground_ratios, progresses = {}, {}, {}, {}
    active = True
    finite = True
    # Full physical captures bind relative motion to their actual timestamps.
    # Only old coordinate-free, timestamp-free fixtures use the absolute gate.
    ground_relative_motion = any(
        "timestamp_s" in row
        or any(
            "z_m" in row.get(role, {})
            or "position_xyz_m" in row.get(role, {})
            or "hits" in row.get(role, {}).get("ground", {})
            for role in ("ego", "leader")
        )
        for row in rows
    )
    timestamps = [row.get("timestamp_s") for row in rows]
    valid_timestamps = len(rows) >= 2 and all(
        type(value) in (int, float) and math.isfinite(value) for value in timestamps
    )
    if valid_timestamps:
        valid_timestamps = all(
            current > previous
            for previous, current in zip(timestamps[:-1], timestamps[1:], strict=True)
        )
    if ground_relative_motion:
        finite &= valid_timestamps
    relative_vertical_speeds, relative_vertical_coverage = {}, {}
    for role in ("ego", "leader"):
        physical = [row.get(role, {}) for row in rows]
        active &= bool(physical) and all(
            sample.get("active") is True for sample in physical
        )
        speeds = [sample.get("vertical_speed_mps") for sample in physical]
        finite &= bool(speeds) and all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in speeds
        )
        vertical_speeds[role] = max(
            (
                abs(value)
                for value in speeds
                if isinstance(value, (int, float)) and math.isfinite(value)
            ),
            default=math.inf,
        )
        heights = [sample.get("origin_above_road_m") for sample in physical]
        valid_heights = [
            value
            for value in heights
            if isinstance(value, (int, float)) and math.isfinite(value)
        ]
        ground_ratios[role] = len(valid_heights) / max(1, len(physical))
        if ground_relative_motion:
            relative_speeds = []
            if valid_timestamps:
                for index in range(1, len(rows)):
                    previous, current = heights[index - 1], heights[index]
                    if all(
                        type(value) in (int, float) and math.isfinite(value)
                        for value in (previous, current)
                    ):
                        relative_speeds.append(
                            abs(current - previous)
                            / (timestamps[index] - timestamps[index - 1])
                        )
            relative_vertical_speeds[role] = max(relative_speeds, default=math.inf)
            relative_vertical_coverage[role] = len(relative_speeds) / max(1, len(rows) - 1)
        baseline = (
            median(valid_heights[: min(5, len(valid_heights))])
            if valid_heights
            else None
        )
        deviations = []
        for row, sample in zip(rows, physical, strict=True):
            height = sample.get("origin_above_road_m")
            reference = row.get("ground_baseline_m", {}).get(role, baseline)
            if (
                isinstance(height, (int, float))
                and math.isfinite(height)
                and isinstance(reference, (int, float))
                and math.isfinite(reference)
            ):
                deviations.append(abs(height - reference))
        height_deviations[role] = max(deviations, default=math.inf)
        stations = [row.get(role + "_station_m") for row in rows]
        progresses[role] = (
            float(stations[-1] - stations[0])
            if len(stations) >= 2
            and all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in stations
            )
            else 0.0
        )
    discrepancies = [
        abs(value)
        for row in rows
        if isinstance((value := row.get("ego_yaw_rate_discrepancy_rps")), (int, float))
        and math.isfinite(value)
    ]
    integrated = [
        value
        for row in rows
        if isinstance(
            (
                value := row.get(
                    "ego_cumulative_absolute_yaw_error_rad",
                    abs(row.get("ego_integrated_yaw_error_rad", math.inf)),
                )
            ),
            (int, float),
        )
        and math.isfinite(value)
    ]
    max_yaw_discrepancy = max(discrepancies, default=math.inf)
    max_integrated_yaw_error = max(
        (abs(value) for value in integrated), default=math.inf
    )
    vertical_gate_speeds = (
        relative_vertical_speeds if ground_relative_motion else vertical_speeds
    )
    relative_coverage_passed = not ground_relative_motion or min(
        relative_vertical_coverage.values(), default=0.0
    ) >= minimum_coverage
    metrics.update(
        {
            "vertical_motion_reference": (
                "adjacent_ground_relative_height_over_actual_timestamp"
                if ground_relative_motion
                else "legacy_absolute_world_vertical_speed"
            ),
            "maximum_ground_relative_vertical_speed_mps": relative_vertical_speeds,
            "ground_relative_vertical_sample_coverage": relative_vertical_coverage,
            "maximum_vertical_speed_mps": vertical_speeds,
            "maximum_ground_relative_height_deviation_m": height_deviations,
            "ground_sample_coverage": ground_ratios,
            "route_progress_m": progresses,
            "ego_route_progress_m": progresses["ego"],
            "collision_events": len(collision_events),
            "maximum_yaw_rate_discrepancy_rps": max_yaw_discrepancy,
            "maximum_integrated_yaw_error_rad": max_integrated_yaw_error,
        }
    )
    checks.update(
        {
            "active_actors": "PASS" if active else "FAIL",
            "finite_physics": "PASS" if finite else "FAIL",
            "vertical_motion": "PASS"
            if max(vertical_gate_speeds.values(), default=math.inf)
            <= maximum_vertical_speed_mps
            and relative_coverage_passed
            else "FAIL",
            "ground_relative_height": "PASS"
            if max(height_deviations.values(), default=math.inf)
            <= maximum_height_deviation_m
            else "FAIL",
            "ground_sample_coverage": "PASS"
            if min(ground_ratios.values(), default=0.0) >= minimum_coverage
            else "FAIL",
            "collision_free": "PASS" if not collision_events else "FAIL",
            "route_progress": "PASS"
            if min(progresses.values(), default=0.0) >= minimum_progress_m
            else "FAIL",
            "observation_coverage": "PASS"
            if frame_coverage >= minimum_coverage
            else "FAIL",
            "yaw_rate_consistency": "PASS"
            if max_yaw_discrepancy <= maximum_yaw_rate_discrepancy_rps
            and max_integrated_yaw_error <= maximum_integrated_yaw_error_rad
            else "FAIL",
        }
    )
    body_rows = [row.get("body_rectangles") for row in rows]
    if any(value is not None for value in body_rows):
        complete_body_rows = [
            body for body in body_rows
            if isinstance(body, dict) and body.get("ego") is not None and body.get("leader") is not None
        ]
        if len(complete_body_rows) != len(rows):
            metrics["body_clearance_sample_coverage"] = len(complete_body_rows) / max(1, len(rows))
            metrics["minimum_body_clearance_m"] = None
            checks["minimum_body_clearance"] = "FAIL"
        else:
            from leader_following.sim.pilot_metrics import signed_body_clearance

            clearances = [
                signed_body_clearance(body["ego"], body["leader"])
                for body in complete_body_rows
            ]
            minimum_clearance = min(clearances, default=math.inf)
            metrics["body_clearance_sample_coverage"] = len(complete_body_rows) / max(1, len(rows))
            metrics["minimum_body_clearance_m"] = minimum_clearance
            checks["minimum_body_clearance"] = (
                "PASS" if minimum_clearance >= minimum_body_clearance_m else "FAIL"
            )
    return {
        "status": "PASS"
        if all(value == "PASS" for value in checks.values())
        else "FAIL",
        "checks": checks,
        "metrics": metrics,
    }


def _safe_json(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if value is None or type(value) in (bool, int, str):
        return value
    raise TypeError("Unsupported JSON value: {}".format(type(value).__name__))


def _encode_rows(rows):
    payload = b"".join(
        json.dumps(
            _safe_json(row), allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        + b"\n"
        for row in rows
    )
    return gzip.compress(payload, mtime=0)


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def write_episode_archive(
    directory,
    *,
    episode,
    route,
    truth_rows,
    observation_rows,
    physics_rows,
    quality,
    provenance,
    duration_s,
    dt,
    collection_settings=None,
):
    if route.get("split") == "final_test":
        raise ValueError("final_test routes cannot be archived by the pilot collector")
    if route.get("split") not in ("development", "train", "validation"):
        raise ValueError("Unsupported route split")
    if quality.get("status") not in ("PASS", "FAIL"):
        raise ValueError("Episode quality must have an explicit PASS or FAIL status")
    if len(truth_rows) != len(observation_rows):
        raise ValueError("Truth and ego observation rows must be aligned")
    join_keys = (
        "episode",
        "frame",
        "timestamp_s",
        "epoch",
        "odometry_epoch",
        "target_id",
    )
    for truth, observation in zip(truth_rows, observation_rows, strict=True):
        if any(truth.get(key) != observation.get(key) for key in join_keys):
            raise ValueError("Truth/observation join keys do not match")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    streams = {
        "truth.jsonl.gz": _encode_rows(truth_rows),
        "observation.jsonl.gz": _encode_rows(observation_rows),
        "physics.jsonl.gz": _encode_rows(physics_rows),
    }
    for name, payload in streams.items():
        (directory / name).write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "kind": "physical_numeric_pilot_episode",
        "episode": episode,
        "status": quality["status"],
        "split": route["split"],
        "map": route["map"],
        "route_id": route["route_id"],
        "family_id": route["family_id"],
        "route_sha256": route["route_sha256"],
        "actual_status": route.get("actual_status", route.get("status")),
        "simulation_seed": route["seed"],
        "capture_id": (collection_settings or {}).get("capture_id"),
        "source_id": _sha256(
            json.dumps(
                _safe_json(truth_rows),
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
        "collection_settings": _safe_json(collection_settings or {}),
        "duration_s": duration_s,
        "fixed_delta_seconds": dt,
        "frames": len(truth_rows),
        "source_trajectory_sha256": _sha256(
            json.dumps(
                _safe_json(truth_rows),
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
        "quality": quality,
        "provenance": dict(provenance),
        "files": {
            name: {"sha256": _sha256(payload)} for name, payload in streams.items()
        },
    }
    manifest = _safe_json(manifest)
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def generate_noise_variants(
    source,
    config_path,
    output_root,
    *,
    route,
    quality,
    count,
    profile_name="nominal",
):
    if route.get("split") == "final_test":
        raise ValueError("final_test routes cannot generate noise variants")
    if route.get("split") == "development":
        return ()
    if route.get("split") not in ("train", "validation"):
        raise ValueError("Only train/validation routes can generate variants")
    if quality.get("status") != "PASS":
        return ()
    if type(count) is not int or count < 0:
        raise ValueError("Noise variant count must be a nonnegative integer")
    from leader_following.evaluation.object_dataset import generate_object_dataset

    output_root = Path(output_root)
    source_manifest_path = Path(source).parent / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("status") != "PASS":
        return ()
    generated = []
    for index in range(count):
        seed = int(route["seed"]) + index
        destination = output_root / "{}-seed{}".format(profile_name, seed)
        manifest_path = generate_object_dataset(
            Path(source),
            Path(config_path),
            destination,
            profile_name=profile_name,
            seed=seed,
            route_group=route["family_id"],
            split=route["split"],
        )
        dataset_manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        source_geometry_sha256 = source_manifest["files"]["truth.jsonl.gz"]["sha256"]
        if (
            dataset_manifest.get("source_sha256", {}).get("geometry")
            != source_geometry_sha256
        ):
            raise ValueError(
                "Generated variant geometry hash does not match its physical source"
            )
        dataset_manifest.update(
            {
                "physical_source_manifest": str(source_manifest_path.resolve()),
                "physical_source_manifest_sha256": _sha256(
                    source_manifest_path.read_bytes()
                ),
                "physical_source_geometry_sha256": source_geometry_sha256,
                "physical_source_trajectory_sha256": source_manifest[
                    "source_trajectory_sha256"
                ],
                "physical_source_quality_status": source_manifest["status"],
                "physical_source_physics_receipt_sha256": source_manifest["provenance"][
                    "physics_receipt_sha256"
                ],
                "physical_source_route_sha256": route["route_sha256"],
                "physical_source_family_id": route["family_id"],
                "physical_source_map": route["map"],
                "physical_source_split": route["split"],
            }
        )
        Path(manifest_path).write_text(
            json.dumps(dataset_manifest, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        generated.append(manifest_path)
    return tuple(generated)


def _route_stations(points, *, initial_gap_m=INITIAL_PATH_GAP_M):
    coordinates = np.asarray(points, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] < 3
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Reserved route geometry must contain finite XYZ coordinates")
    stations = np.r_[
        0.0, np.cumsum(np.linalg.norm(np.diff(coordinates[:, :2], axis=0), axis=1))
    ]
    if len(coordinates) < 2 or np.any(np.diff(stations) <= 0):
        raise ValueError("Reserved route geometry must be finite and non-degenerate")
    if stations[-1] < initial_gap_m + 30.0:
        raise ValueError("Reserved route is too short for the pilot horizon")
    return coordinates, stations


def initial_route_station(route, config, *, initial_gap_m=None, collection_settings=None):
    """Start train routes before a reserved curve; keep validation starts fixed."""
    collection = config["numeric_collection"]
    gap = float(
        collection["initial_path_gap_m"] if initial_gap_m is None else initial_gap_m
    )
    points, stations = _route_stations(route["xyz"], initial_gap_m=gap)
    if route["split"] != "train":
        return 0.0
    formal = collection_settings
    if formal is None and route.get("collection"):
        formal = collection_settings_for_route(
            route, collection, vehicle_cfg=config.get("vehicle", {})
        )
    latest_start = None
    if formal is not None:
        latest_start = (
            stations[-1] - gap - formal["maximum_speed_mps"] * formal["duration_s"]
            - float(collection.get("route_end_margin_m", 5.0)) - 1e-6
        )
        if latest_start < 0:
            raise ValueError("Route is too short for the complete collection horizon")
        reserved_start = formal.get("initial_station_m")
        if reserved_start is not None:
            if not math.isfinite(reserved_start) or not 0 <= reserved_start <= latest_start:
                raise ValueError("Reserved start must preserve the complete collection horizon")
            return float(reserved_start)
        if route.get("curvature_class") == "straight":
            return 0.0
    headings = np.arctan2(np.diff(points[:, 1]), np.diff(points[:, 0]))
    changes = np.abs(np.arctan2(np.sin(np.diff(headings)), np.cos(np.diff(headings))))
    threshold = float(collection["curvature_heading_step_rad"])
    curve_index = next(
        (index + 1 for index, change in enumerate(changes) if change >= threshold), None
    )
    if curve_index is None:
        raise ValueError(
            "Train reservation has no route bend above the configured threshold"
        )
    curve_station = float(stations[curve_index])
    start_station = max(0.0, curve_station - float(collection["curve_approach_m"]))
    if latest_start is not None:
        start_station = min(start_station, latest_start)
    required_end = (
        start_station
        + gap
        + float(collection["minimum_progress_m"])
    )
    if stations[-1] < required_end:
        raise ValueError(
            "Train curve reservation is too short after its approach start"
        )
    return start_station


def _current_station(points, stations, position, index):
    start, stop = max(0, index), min(len(points), index + 31)
    local = points[start:stop, :2]
    nearest = start + int(np.argmin(np.linalg.norm(local - position, axis=1)))
    return float(stations[nearest])


def _station_index(stations, station):
    return int(
        np.clip(
            np.searchsorted(stations, station, side="right") - 1, 0, len(stations) - 1
        )
    )


def _route_curvature_peak(points, stations, start_station, end_station):
    headings = np.arctan2(np.diff(points[:, 1]), np.diff(points[:, 0]))
    changes = np.abs(np.arctan2(np.sin(np.diff(headings)), np.cos(np.diff(headings))))
    distances = np.diff(stations)[1:]
    mask = (stations[1:-1] >= start_station) & (stations[1:-1] <= end_station)
    return float(np.max(changes[mask] / distances[mask])) if np.any(mask) else 0.0


def _pose_at_station(points, stations, station, carla, spawn_clearance_m):
    station = float(np.clip(station, 0.0, stations[-1]))
    index = min(
        len(points) - 2,
        max(0, int(np.searchsorted(stations, station, side="right") - 1)),
    )
    fraction = (station - stations[index]) / (stations[index + 1] - stations[index])
    point = points[index] + fraction * (points[index + 1] - points[index])
    dx, dy = points[index + 1, :2] - points[index, :2]
    yaw = math.degrees(math.atan2(dy, dx))
    return carla.Transform(
        carla.Location(
            x=float(point[0]), y=float(point[1]), z=float(point[2] + spawn_clearance_m)
        ),
        carla.Rotation(yaw=yaw),
    )


def _spawn_clearance(carla_map, points, carla):
    starts = carla_map.get_spawn_points()
    if not starts:
        raise RuntimeError("CARLA map has no recommended spawn points")
    start = points[0]
    nearest = sorted(
        starts,
        key=lambda transform: (
            (transform.location.x - start[0]) ** 2
            + (transform.location.y - start[1]) ** 2,
        ),
    )
    for transform in nearest[:20]:
        waypoint = carla_map.get_waypoint(
            transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if waypoint is not None:
            return float(transform.location.z - waypoint.transform.location.z)
    raise RuntimeError("Could not derive map-recommended road spawn clearance")


def _speed(state):
    return planar_speed_mps(state)


def _world_pose(state):
    transform = state.get_transform()
    location, rotation = transform.location, transform.rotation
    return (
        transform,
        [float(location.x), float(location.y), float(location.z)],
        math.radians(rotation.yaw),
    )


def _role_physics(geometry, role):
    """Select one actual actor record from observer_geometry's physical map."""
    return geometry["physical"][role]


def _capture_steering_radians(normalized_steering, full_scale_steering_rad):
    return -float(normalized_steering) * float(full_scale_steering_rad)


def _settling_sample(session, world, ego, leader, config):
    frame = session.tick()
    snapshot = world.get_snapshot()
    physical = observer_geometry(
        world,
        ego,
        leader,
        snapshot,
        config["physics_qualification"]["road_layer_tolerance_m"],
    )
    return {
        "phase": "settling",
        "frame": int(frame),
        "timestamp_s": float(snapshot.timestamp.elapsed_seconds),
        **physical,
    }


def collect_episode(
    session,
    route,
    config,
    *,
    episode,
    output_directory,
    provenance,
    duration_s=None,
    initial_station_m=0.0,
    collection_overrides=None,
    weather_preset=None,
):
    """Collect one bounded physical two-vehicle episode; never uses RGB or pose resets."""
    import carla

    if route.get("split") == "final_test":
        raise ValueError("final_test routes cannot be collected")
    world_dt = float(config["simulator"]["fixed_delta_seconds"])
    dt = float(config["controller"]["period_s"])
    stride = control_stride(world_dt, dt)
    physics_cfg = config["physics_qualification"]
    collection_cfg = config["numeric_collection"]
    clearance_threshold = float(
        config.get("straight_qualification", {}).get("minimum_physical_clearance_m", 1.0)
    )
    overrides = dict(collection_overrides or {})
    if duration_s is not None:
        overrides["duration_s"] = duration_s
    collection_settings = collection_settings_for_route(
        route,
        collection_cfg,
        overrides=overrides,
        vehicle_cfg=config.get("vehicle", {}),
        minimum_body_clearance_m=clearance_threshold,
    )
    weather_preset = validate_collection_weather_preset(
        collection_settings.get("weather_preset", "ClearNoon")
        if weather_preset is None else weather_preset
    )
    collection_settings["weather_preset"] = weather_preset
    provenance = dict(provenance)
    duration_s = collection_settings["duration_s"]
    initial_gap = collection_settings["initial_gap_m"]
    target_speed = collection_settings["maximum_speed_mps"]
    speed_schedule = collection_settings["leader_speed_schedule_mps"]
    frames = max(1, round(duration_s / dt))
    points, stations = _route_stations(
        route["xyz"], initial_gap_m=initial_gap
    )
    initial_station_m = float(initial_station_m)
    if (
        not math.isfinite(initial_station_m)
        or not 0 <= initial_station_m
        or initial_station_m + initial_gap >= stations[-1]
    ):
        raise ValueError("Initial ego and leader stations must fit on the reserved route")
    route_margin = float(collection_cfg.get("route_end_margin_m", 5.0))
    required_route_end = (
        initial_station_m + initial_gap
        + target_speed * duration_s + route_margin
    )
    if stations[-1] < required_route_end:
        raise ValueError(
            "Reserved route is too short for requested duration and leader speed"
        )
    truth_rows, observation_rows, physics_rows, collisions = [], [], [], []
    scoring_positions, scoring_route_indices = [], []
    ego = leader = world = None
    settle_passed = False
    failure = None
    try:
        world = _prepare_collection_world(
            session, weather_preset, carla.WeatherParameters, provenance
        )
        settings = world.get_settings()
        validate_timestep(
            {
                name: getattr(settings, name)
                for name in (
                    "synchronous_mode",
                    "fixed_delta_seconds",
                    "substepping",
                    "max_substep_delta_time",
                    "max_substeps",
                )
            }
        )
        carla_map = world.get_map()
        spawn_clearance = _spawn_clearance(carla_map, points, carla)
        blueprint_library = world.get_blueprint_library()
        ego_blueprint = blueprint_library.find(config["vehicle"]["blueprint"])
        ego_blueprint.set_attribute("role_name", "hero")
        ego = session.own_actor(
            world.spawn_actor(
                ego_blueprint,
                _pose_at_station(
                    points, stations, initial_station_m, carla, spawn_clearance
                ),
            )
        )
        for _ in range(10):
            session.tick()
            if ego.is_active:
                break
        if not ego.is_active:
            raise RuntimeError("Ego was inactive after bounded activation ticks")
        leader_blueprint = blueprint_library.find(config["vehicle"]["leader_blueprint"])
        leader_blueprint.set_attribute("role_name", "leader")
        leader = session.own_actor(
            world.spawn_actor(
                leader_blueprint,
                _pose_at_station(
                    points,
                    stations,
                    initial_station_m + initial_gap,
                    carla,
                    spawn_clearance,
                ),
            )
        )
        if not leader.is_active:
            session.tick()
        if not leader.is_active:
            raise RuntimeError("Leader was inactive after spawn")
        for actor, role in ((ego, "ego"), (leader, "leader")):
            sensor = session.own_actor(
                world.spawn_actor(
                    blueprint_library.find("sensor.other.collision"),
                    carla.Transform(),
                    attach_to=actor,
                ),
                sensor=True,
            )
            sensor.listen(
                lambda event, role=role: collisions.append(
                    {
                        "role": role,
                        "frame": int(event.frame),
                        "other_actor_id": int(event.other_actor.id),
                    }
                )
            )
            actor.set_simulate_physics(True)
            actor.set_enable_gravity(True)
        apply_vehicle_controls(
            session.client,
            [(actor, carla.VehicleControl(brake=1.0)) for actor in (ego, leader)],
        )

        settling_rows = []
        window = max(2, round(float(physics_cfg["settle_window_s"]) / world_dt))
        for _ in range(round(float(physics_cfg["settle_timeout_s"]) / world_dt)):
            sample = _settling_sample(session, world, ego, leader, config)
            physics_rows.append(sample)
            settling_rows.append(sample)
            if all(
                settled(
                    [row["physical"][role] for row in settling_rows],
                    window,
                    float(physics_cfg["settle_vertical_speed_mps"]),
                    float(physics_cfg["settle_vertical_drift_m"]),
                    float(physics_cfg["attitude_limit_deg"]),
                )
                for role in ("ego", "leader")
            ):
                settle_passed = True
                break
        if not settle_passed:
            raise RuntimeError(
                "Both vehicles did not settle within the configured timeout"
            )

        ground_baseline = {}
        for role in ("ego", "leader"):
            heights = [
                row["physical"][role]["origin_above_road_m"]
                for row in settling_rows
                if row["physical"][role]["origin_above_road_m"] is not None
            ]
            ground_baseline[role] = median(heights) if heights else None
        ego_driver = ScenarioDriver(
            points,
            config["vehicle"]["wheelbase_m"],
            config["limits"]["full_scale_steering_rad"],
            maximum_throttle=config.get("scenario_driver", {}).get("ego_maximum_throttle", .65),
        )
        leader_driver = ScenarioDriver(
            points,
            config["vehicle"]["leader_wheelbase_m"],
            config["limits"]["full_scale_steering_rad"],
            maximum_throttle=config.get("scenario_driver", {}).get("leader_maximum_throttle", .65),
        )
        ego_driver.index = _station_index(stations, initial_station_m)
        leader_driver.index = _station_index(stations, initial_station_m + initial_gap)
        previous_yaw = None
        cumulative_yaw_error = 0.0
        cumulative_absolute_yaw_error = 0.0
        previous_speed = None
        motion_start_time = None
        for index in range(frames):
            elapsed = index * dt
            before = world.get_snapshot()
            ego_state, leader_state = before.find(ego.id), before.find(leader.id)
            ego_transform, _, _ = _world_pose(ego_state)
            leader_transform, _, _ = _world_pose(leader_state)
            ego_position = (ego_transform.location.x, ego_transform.location.y)
            leader_position = (leader_transform.location.x, leader_transform.location.y)
            if not scoring_positions:
                scoring_positions.append([*leader_position, leader_transform.location.z])
                scoring_route_indices.append(leader_driver.index)
            leader_target = leader_target_speed(
                elapsed, target_speed, schedule_mps=speed_schedule
            )
            ego_station_before = _current_station(
                points,
                stations,
                ego_position,
                ego_driver.index,
            )
            leader_station_before = _current_station(
                points,
                stations,
                leader_position,
                leader_driver.index,
            )
            ego_gap = leader_station_before - ego_station_before
            leader_actual_speed = _speed(leader_state)
            leader_speed_reference_frame = int(before.frame)
            leader_speed_reference_timestamp = float(before.timestamp.elapsed_seconds)
            ego_target = follower_target_speed(
                leader_actual_speed_mps=leader_actual_speed,
                gap_m=ego_gap,
                desired_gap_m=initial_gap,
                maximum_speed_mps=max(3.0, target_speed),
            )
            ego_control = ego_driver.command(
                ego_position,
                ego_transform.rotation.yaw,
                _speed(ego_state),
                ego_target,
                dt_s=dt,
            )
            lead_control = leader_driver.command(
                leader_position,
                leader_transform.rotation.yaw,
                _speed(leader_state),
                leader_target,
                dt_s=dt,
            )
            ego_gap = float(
                _current_station(points, stations, leader_position, leader_driver.index)
                - _current_station(points, stations, ego_position, ego_driver.index)
            )
            apply_vehicle_controls(
                session.client,
                [
                    (ego, carla.VehicleControl(**ego_control)),
                    (leader, carla.VehicleControl(**lead_control)),
                ],
            )
            frame, snapshot, averaged_yaw_rate, gyro_samples = tick_control_interval(
                session, stride, ego_id=ego.id
            )
            if motion_start_time is None:
                motion_start_time = float(snapshot.timestamp.elapsed_seconds)
            timestamp = float(snapshot.timestamp.elapsed_seconds)
            ego_state, leader_state = snapshot.find(ego.id), snapshot.find(leader.id)
            physical = observer_geometry(
                world,
                ego,
                leader,
                snapshot,
                float(physics_cfg["road_layer_tolerance_m"]),
            )
            for role in ("ego", "leader"):
                _role_physics(physical, role)[
                    "yaw_rate_left_positive_rps"
                ] = -math.radians(
                    _role_physics(physical, role)["angular_velocity_degps"][2]
                )
            _, ego_xyz, ego_carla_yaw = _world_pose(ego_state)
            _, leader_xyz, leader_carla_yaw = _world_pose(leader_state)
            ego_position = (ego_xyz[0], ego_xyz[1])
            leader_position = (leader_xyz[0], leader_xyz[1])
            scoring_positions.append(leader_xyz)
            scoring_route_indices.append(leader_driver.index)
            raw_yaw_rate = averaged_yaw_rate
            pose_yaw = -ego_carla_yaw
            if previous_yaw is None:
                pose_yaw_diag = {
                    "raw_angular_rate_rps": raw_yaw_rate,
                    "pose_delta_yaw_rate_rps": None,
                    "signed_discrepancy_rps": None,
                    "absolute_discrepancy_rps": None,
                    "cumulative_integral_error_rad": 0.0,
                    "cumulative_absolute_error_rad": 0.0,
                }
            else:
                pose_yaw_diag = yaw_rate_consistency(
                    previous_pose_yaw_rad=previous_yaw,
                    pose_yaw_rad=pose_yaw,
                    raw_angular_rate_rps=raw_yaw_rate,
                    dt=dt,
                    cumulative_error_rad=cumulative_yaw_error,
                    cumulative_absolute_error_rad=cumulative_absolute_yaw_error,
                )
            previous_yaw = pose_yaw
            cumulative_yaw_error = pose_yaw_diag["cumulative_integral_error_rad"]
            cumulative_absolute_yaw_error = pose_yaw_diag[
                "cumulative_absolute_error_rad"
            ]
            ego_speed = _speed(ego_state)
            ego_control_applied = ego.get_control()
            ego_yaw_rate = raw_yaw_rate
            observation = EgoTelemetry(
                frame=int(frame),
                timestamp=timestamp,
                follower_speed_mps=ego_speed,
                follower_yaw_rate_rps=ego_yaw_rate,
                steering=front_wheel_angle_sample(ego, world, frame)["steering"],
                follower_acceleration_mps2=0.0
                if previous_speed is None
                else (ego_speed - previous_speed) / dt,
                throttle=float(ego_control_applied.throttle),
                brake=float(ego_control_applied.brake),
                yaw_rate_interval_s=dt,
                steering_is_actual=True,
            )
            previous_speed = ego_speed
            target_id = int(leader.id)
            join = {
                "episode": episode,
                "frame": int(frame),
                "timestamp_s": timestamp,
                "epoch": 0,
                "odometry_epoch": 0,
                "target_id": target_id,
            }
            truth_rows.append(
                {
                    **join,
                    "ego_actor_origin_xyz_m": ego_xyz,
                    "leader_actor_origin_xyz_m": leader_xyz,
                    "ego_carla_yaw_rad": ego_carla_yaw,
                    "leader_carla_yaw_rad": leader_carla_yaw,
                }
            )
            observation_rows.append(
                {
                    **join,
                    "yaw_rate_interval_s": observation.yaw_rate_interval_s,
                    "follower_speed_mps": observation.follower_speed_mps,
                    "follower_yaw_rate_rps": observation.follower_yaw_rate_rps,
                    "steering": observation.steering,
                    "steering_is_actual": observation.steering_is_actual,
                    "follower_acceleration_mps2": observation.follower_acceleration_mps2,
                    "throttle": observation.throttle,
                    "brake": observation.brake,
                }
            )
            physics_rows.append(
                {
                    "phase": "motion",
                    **join,
                    "elapsed_s": timestamp - motion_start_time,
                    "leader_target_speed_mps": leader_target,
                    "leader_speed_reference_mps": leader_actual_speed,
                    "leader_speed_reference_frame": leader_speed_reference_frame,
                    "leader_speed_reference_timestamp_s": leader_speed_reference_timestamp,
                    "follower_target_speed_mps": ego_target,
                    "ego_station_m": _current_station(
                        points, stations, ego_position, ego_driver.index
                    ),
                    "leader_station_m": _current_station(
                        points, stations, leader_position, leader_driver.index
                    ),
                    "route_curvature_peak_rad_per_m": _route_curvature_peak(
                        points,
                        stations,
                        initial_station_m,
                        max(
                            _current_station(
                                points, stations, ego_position, ego_driver.index
                            ),
                            _current_station(
                                points, stations, leader_position, leader_driver.index
                            ),
                        ),
                    ),
                    "path_gap_m": ego_gap,
                    "ground_baseline_m": ground_baseline,
                    "ego_yaw_rate_discrepancy_rps": pose_yaw_diag[
                        "absolute_discrepancy_rps"
                    ],
                    "ego_integrated_yaw_error_rad": pose_yaw_diag[
                        "cumulative_integral_error_rad"
                    ],
                    "ego_gyro_interval_samples_rps": gyro_samples,
                    "ego_cumulative_absolute_yaw_error_rad": cumulative_absolute_yaw_error,
                    "ego_pose_delta_yaw_rate_rps": pose_yaw_diag[
                        "pose_delta_yaw_rate_rps"
                    ],
                    "ego": physical["physical"]["ego"],
                    "leader": physical["physical"]["leader"],
                    "commanded_controls": {"ego": ego_control, "leader": lead_control},
                    "physical": physical["physical"],
                    "body_rectangles": physical["body_rectangles"],
                    "collision_event_count": len(collisions),
                }
            )
            if min(ego_driver.index, leader_driver.index) >= len(points) - 3:
                break
        if ego is not None and leader is not None:
            apply_vehicle_controls(
                session.client,
                [
                    (ego, carla.VehicleControl(brake=1.0)),
                    (leader, carla.VehicleControl(brake=1.0)),
                ],
            )
            session.tick()
    except Exception as error:
        failure = "{}: {}".format(type(error).__name__, error)

    quality = evaluate_episode_quality(
        physics_rows,
        expected_frames=frames,
        settling_passed=settle_passed,
        collision_events=collisions,
        maximum_vertical_speed_mps=float(physics_cfg["motion_vertical_speed_mps"]),
        maximum_height_deviation_m=float(physics_cfg["motion_height_deviation_m"]),
        minimum_progress_m=float(collection_cfg["minimum_progress_m"]),
        minimum_coverage=float(collection_cfg["minimum_coverage"]),
        maximum_yaw_rate_discrepancy_rps=float(
            collection_cfg["max_yaw_rate_discrepancy_rps"]
        ),
        maximum_integrated_yaw_error_rad=float(
            collection_cfg["max_integrated_yaw_error_rad"]
        ),
        minimum_body_clearance_m=clearance_threshold,
    )
    scoring_geometry = capture_geometry_receipt(
        points.tolist(), scoring_positions, {**route, **collection_settings},
        route_index_hints=scoring_route_indices,
    )
    quality["scoring_geometry"] = scoring_geometry
    if scoring_geometry["status"] != "PASS":
        quality["status"] = "FAIL"
    if failure is not None:
        quality["status"] = "FAIL"
        quality["failure_reason"] = failure
    manifest = write_episode_archive(
        output_directory,
        episode=episode,
        route=route,
        truth_rows=truth_rows,
        observation_rows=observation_rows,
        physics_rows=physics_rows,
        quality=quality,
        provenance=provenance,
        duration_s=duration_s,
        dt=world_dt,
        collection_settings=collection_settings,
    )
    manifest["ego_telemetry_contract"] = TELEMETRY_CONTRACT
    manifest["scripted_follower_speed_reference"] = (
        "current snapshot leader planar speed plus existing route-gap feedback; "
        "privileged scenario generation only, never a Method A/B runtime input"
    )
    manifest["capture_seed"] = collection_settings["seed"]
    manifest["source_id"] = manifest["source_trajectory_sha256"]
    manifest["initial_route_station_m"] = initial_station_m
    manifest["sample_period_s"] = dt
    manifest["capture_frame_stride"] = stride
    manifest["ego_yaw_rate_source"] = (
        "mean of ego angular velocity across physics ticks; no pose-derived correction"
    )
    manifest["route_curvature_peak_rad_per_m"] = max(
        (
            row.get("route_curvature_peak_rad_per_m", 0.0)
            for row in physics_rows
            if row.get("phase") == "motion"
        ),
        default=0.0,
    )
    manifest = _safe_json(manifest)
    (Path(output_directory) / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest
