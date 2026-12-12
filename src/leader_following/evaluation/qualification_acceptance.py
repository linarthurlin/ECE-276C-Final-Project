"""Offline acceptance checks for archived straight-road qualification runs."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from leader_following.config import load_benchmark
from leader_following.sim.pilot_metrics import pilot_metrics


def _result(passed, observed, required, reason=None):
    return {
        "status": "PASS" if passed else "FAIL",
        "observed": observed,
        "required": required,
        "reason": reason or ("criterion met" if passed else "criterion not met"),
    }


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _stationary_height_reference(settling, pre_roll_rows, config):
    dt = config["simulator"]["fixed_delta_seconds"]
    window = max(1, round(config["physics_qualification"]["settle_window_s"] / dt))
    if len(settling) < window or len(pre_roll_rows) < window:
        return None, "stationary settle or pre-roll reference window is incomplete"
    reference = {}
    for actor_name in ("ego", "leader"):
        settle_z = [
            row.get(actor_name, {}).get("z_m")
            for row in settling[-window:]
            if row.get(actor_name, {}).get("active") is True
        ]
        road = [
            row.get("observer", {})
            .get("physical", {})
            .get(actor_name, {})
            .get("ground", {})
            .get("height_m")
            for row in pre_roll_rows[:window]
        ]
        road = [value for value in road if _finite(value)]
        if len(settle_z) != window or not all(_finite(value) for value in settle_z):
            return None, f"{actor_name} stationary settle heights are unknown"
        if len(road) != window:
            return None, f"{actor_name} stationary ground reference is unknown"
        reference[actor_name] = float(np.median(settle_z) - np.median(road))
    return reference, None


def _qualification_checks(manifest, metrics, rows, settling, pre_roll_rows, config):
    """Evaluate fixed, predeclared checks; missing evidence always fails."""
    required = {
        **config["straight_qualification"],
        **manifest.get("acceptance_criteria", {}),
    }
    scoring_frames = int(manifest.get("scoring_frames", 0))
    expected_frames = int(manifest.get("expected_scoring_frames", 0))
    handoff = manifest.get("acquisition") or {}
    handoff_finite = (
        handoff.get("outcome") == "ready"
        and _finite(handoff.get("handoff_frame"))
        and _finite(handoff.get("handoff_timestamp"))
    )
    checks = {
        "finite_handoff": _result(
            handoff_finite,
            handoff,
            "ready with finite frame and timestamp at the fixed handoff",
            None if handoff_finite else "handoff missing, failed, or non-finite",
        )
    }
    horizon_ok = (
        bool(metrics.get("fixed_horizon_completed"))
        and manifest.get("outcome") == "horizon_reached"
        and scoring_frames == expected_frames
        and _finite(metrics.get("scoring_duration_s"))
        and abs(metrics["scoring_duration_s"] - required["scoring_duration_s"]) <= 1e-9
    )
    checks["fixed_horizon"] = _result(
        horizon_ok,
        {
            "outcome": manifest.get("outcome"),
            "scoring_frames": scoring_frames,
            "expected_scoring_frames": expected_frames,
            "scoring_duration_s": metrics.get("scoring_duration_s"),
        },
        {"duration_s": required["scoring_duration_s"], "frames": expected_frames},
        None if horizon_ok else "scoring horizon was incomplete or ended early",
    )
    progress = metrics.get("route_progress_m")
    checks["minimum_progress"] = _result(
        _finite(progress) and progress >= required["minimum_scoring_progress_m"],
        progress,
        f">={required['minimum_scoring_progress_m']} m during scoring",
        None if _finite(progress) else "scoring progress is unknown",
    )

    collisions = manifest.get("collisions")
    collision_known = manifest.get("collision_sensor_enabled") is True and isinstance(
        collisions, list
    )
    checks["zero_collision"] = _result(
        collision_known and len(collisions) == 0,
        collisions if collision_known else None,
        "native collision sensor enabled and zero events",
        None
        if collision_known and not collisions
        else "collision evidence is unknown or contains an event",
    )

    physical_rows = [row.get("observer", {}).get("physical") for row in rows]
    active_values = [
        physical.get(actor, {}).get("active")
        for physical in physical_rows
        if physical
        for actor in ("ego", "leader")
    ]
    active_ok = (
        bool(rows)
        and len(active_values) == 2 * len(rows)
        and all(value is True for value in active_values)
    )
    checks["all_actors_active"] = _result(
        active_ok,
        {
            "active_samples": sum(value is True for value in active_values),
            "expected": 2 * len(rows),
        },
        "both actors active on every scoring frame",
        None if active_ok else "actor activation evidence is missing or false",
    )

    ground_heights = [
        physical.get(actor, {}).get("ground", {}).get("height_m")
        for physical in physical_rows
        if physical
        for actor in ("ego", "leader")
    ]
    ground_ok = (
        bool(rows)
        and len(ground_heights) == 2 * len(rows)
        and all(_finite(value) for value in ground_heights)
    )
    checks["all_ground_known"] = _result(
        ground_ok,
        {
            "known_actor_samples": sum(_finite(value) for value in ground_heights),
            "expected": 2 * len(rows),
        },
        "valid road-layer sample for both actors on every scoring frame",
        None if ground_ok else "one or more road-ground samples are unknown",
    )

    reference, reference_error = _stationary_height_reference(
        settling, pre_roll_rows, config
    )
    height_deviations = []
    if reference:
        for physical in physical_rows:
            if not physical:
                continue
            for actor in ("ego", "leader"):
                height = physical.get(actor, {}).get("origin_above_road_m")
                if _finite(height):
                    height_deviations.append(abs(float(height) - reference[actor]))
    expected_height_values = 2 * len(rows)
    max_height_deviation = max(height_deviations, default=None)
    height_ok = (
        bool(rows)
        and ground_ok
        and reference is not None
        and len(height_deviations) == expected_height_values
        and max_height_deviation is not None
        and max_height_deviation <= required["maximum_ground_height_deviation_m"]
    )
    checks["ground_relative_height"] = _result(
        height_ok,
        {
            "stationary_origin_above_road_m": reference,
            "maximum_absolute_deviation_m": max_height_deviation,
            "samples": len(height_deviations),
        },
        f"all scoring samples within {required['maximum_ground_height_deviation_m']} m of stationary settle reference",
        None
        if height_ok
        else reference_error or "height deviation exceeded the fixed threshold",
    )

    clearance = metrics.get("minimum_physical_clearance_m")
    clearance_valid = metrics.get("physical_clearance_valid_frames") == len(
        rows
    ) and bool(rows)
    clearance_ok = (
        clearance_valid
        and _finite(clearance)
        and clearance >= required["minimum_physical_clearance_m"]
    )
    checks["minimum_physical_clearance"] = _result(
        clearance_ok,
        clearance,
        f">={required['minimum_physical_clearance_m']} m with complete body evidence",
        None
        if clearance_ok
        else "physical clearance is unknown/incomplete or below threshold",
    )

    fallback_frames = metrics.get("fallback_frames")
    fallback_fraction = (
        float(fallback_frames) / len(rows)
        if rows and _finite(fallback_frames)
        else None
    )
    checks["fallback_fraction"] = _result(
        fallback_fraction is not None
        and fallback_fraction <= required["maximum_fallback_fraction"],
        fallback_fraction,
        f"<={required['maximum_fallback_fraction']}",
        None if fallback_fraction is not None else "fallback count is unknown",
    )

    steering_limit = config["limits"]["steering_max_rad"]
    steering = [row.get("controller", {}).get("steering_request_rad") for row in rows]
    steering_known = (
        bool(rows)
        and len(steering) == len(rows)
        and all(_finite(value) for value in steering)
    )
    saturation_fraction = (
        sum(abs(float(value)) >= steering_limit - 1e-6 for value in steering)
        / len(rows)
        if steering_known
        else None
    )
    checks["steering_saturation_fraction"] = _result(
        saturation_fraction is not None
        and saturation_fraction <= required["maximum_steering_saturation_fraction"],
        saturation_fraction,
        f"<={required['maximum_steering_saturation_fraction']}",
        None
        if saturation_fraction is not None
        else "scoring steering requests are unknown",
    )
    latency = metrics.get("computation_latency_p95_ms")
    deadline_ms = config["controller"]["deadline_seconds"] * 1000
    checks["controller_deadline_p95"] = _result(
        _finite(latency) and latency <= deadline_ms,
        latency,
        f"full frontend/history/controller p95 <= {deadline_ms} ms",
        None if _finite(latency) else "full control latency is unknown",
    )
    if manifest.get("method") in ("rtsnet_history", "rtsnet_ltv_mpc"):
        predictors = [
            (row.get("controller", {}).get("history_diagnostics") or {}).get(
                "predictor"
            )
            for row in rows
        ]
        neural_fraction = (
            sum(bool(item) and item.get("status") == "rtsnet" for item in predictors)
            / len(rows)
            if rows
            else None
        )
        checks["neural_history_coverage"] = _result(
            neural_fraction is not None
            and neural_fraction >= 1 - required["maximum_fallback_fraction"],
            neural_fraction,
            f"qualified neural history on at least {100 * (1 - required['maximum_fallback_fraction']):g}% of scoring frames",
            None
            if neural_fraction is not None
            else "predictor source evidence missing",
        )
    return checks


def _preroll_stream_hash(rows):
    """Hash pre-roll measurements and physical streams, excluding IDs/time origin."""

    def actor_stream(physical, actor_name):
        actor = (physical or {}).get(actor_name)
        if not actor:
            return None
        ground = actor.get("ground") or {}
        return {
            key: actor.get(key)
            for key in (
                "active",
                "position_xyz_m",
                "z_m",
                "yaw_deg",
                "pitch_deg",
                "roll_deg",
                "velocity_xyz_mps",
                "speed_mps",
                "angular_velocity_degps",
                "applied_control",
                "body_bottom_z_m",
                "origin_above_road_m",
            )
        } | {
            "ground": {
                key: ground.get(key)
                for key in ("height_m", "waypoint_z_m", "road_id", "lane_id")
            }
        }

    stream = []
    for row in rows:
        if row.get("phase", row.get("observation", {}).get("phase")) != "pre_roll":
            continue
        observation = row.get("observation", {})
        measurement = row.get("measurement", {})
        observer = row.get("observer", {})
        stream.append(
            {
                "ego": {
                    key: observation.get(key)
                    for key in (
                        "follower_speed_mps",
                        "follower_yaw_rate_rps",
                        "steering",
                        "follower_acceleration_mps2",
                        "throttle",
                        "brake",
                    )
                }
                | (
                    {"yaw_rate_interval_s": observation["yaw_rate_interval_s"]}
                    if observation.get("yaw_rate_interval_s", 0.0) != 0.0
                    else {}
                )
                | (
                    {"steering_is_actual": True}
                    if observation.get("steering_is_actual", False)
                    else {}
                ),
                "measurement": {
                    key: measurement.get(key)
                    for key in (
                        "track_id",
                        "relative_position_xy",
                        "valid",
                        "frame_id",
                        "reference_point",
                        "reason",
                    )
                },
                "observer": {
                    key: observer.get(key)
                    for key in (
                        "follower_position",
                        "leader_position",
                        "follower_heading_rad",
                        "leader_heading_rad",
                        "leader_speed_mps",
                        "body_rectangles",
                    )
                },
                "physical": {
                    actor: actor_stream(observer.get("physical"), actor)
                    for actor in ("ego", "leader")
                },
            }
        )
    if not stream:
        return None
    try:
        encoded = json.dumps(
            stream, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError):
        return None
    return sha256(encoded.encode("utf-8")).hexdigest()


def evaluate_episode(episode: Path) -> dict:
    episode = Path(episode)
    config = load_benchmark(episode / "config.toml")
    manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
    snapshots_path = episode / "snapshots.jsonl"
    rows = [
        json.loads(line)["snapshot"]
        for line in snapshots_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scoring_rows = [row for row in rows if row.get("phase", "scoring") == "scoring"]
    pre_roll_rows = [row for row in rows if row.get("phase") == "pre_roll"]
    settling_path = episode / "settling.json"
    settling = (
        json.loads(settling_path.read_text(encoding="utf-8"))
        if settling_path.is_file()
        else []
    )
    metric_error = None
    try:
        metrics = pilot_metrics(episode)
    except (KeyError, ValueError, OSError, TypeError) as error:
        metrics = {}
        metric_error = f"pilot_metrics failed: {error}"
    checks = _qualification_checks(
        manifest, metrics, scoring_rows, settling, pre_roll_rows, config
    )
    scenario_hash = manifest.get("parity_hash")
    preroll_hash = _preroll_stream_hash(rows)
    scenario_hash_valid = isinstance(scenario_hash, str) and bool(
        re.fullmatch(r"[0-9a-f]{64}", scenario_hash)
    )
    checks["scenario_hash"] = _result(
        scenario_hash_valid,
        scenario_hash,
        "64-character method-independent parity hash",
        None if scenario_hash_valid else "scenario parity hash missing or malformed",
    )
    checks["pre_roll_stream_hash"] = _result(
        preroll_hash is not None,
        preroll_hash,
        "hashable common pre-roll measurement and physical stream",
        None if preroll_hash else "pre-roll evidence missing or non-finite",
    )
    if metric_error:
        checks["archive_metrics"] = _result(
            False, metric_error, "pilot metrics available"
        )
    return {
        "episode": str(episode),
        "method": manifest.get("method"),
        "profile": manifest.get("profile"),
        "scenario_hash": scenario_hash,
        "configuration_hash": manifest.get("configuration_hash"),
        "route_sha256": manifest.get("route_sha256"),
        "pre_roll_stream_hash": preroll_hash,
        "metrics": metrics,
        "checks": checks,
        "status": "PASS"
        if all(c["status"] == "PASS" for c in checks.values())
        else "FAIL",
    }


def build_report(
    episodes: list[Path], *, allow_cross_round_policy_delta: bool = False
) -> dict:
    runs = [evaluate_episode(path) for path in episodes]
    scenario_hashes = [run["scenario_hash"] for run in runs]
    preroll_hashes = [run["pre_roll_stream_hash"] for run in runs]
    config_hashes = [run["configuration_hash"] for run in runs]
    route_hashes = [run["route_sha256"] for run in runs]
    paired = len(runs) >= 2
    scenario_match = paired and all(scenario_hashes) and len(set(scenario_hashes)) == 1
    preroll_match = paired and all(preroll_hashes) and len(set(preroll_hashes)) == 1
    config_match = paired and all(config_hashes) and len(set(config_hashes)) == 1
    route_match = paired and all(route_hashes) and len(set(route_hashes)) == 1
    cross_round_bridged = (
        not scenario_match
        and allow_cross_round_policy_delta
        and paired
        and all(scenario_hashes)
        and config_match
        and route_match
        and preroll_match
    )
    cross_arm = {
        "scenario_hash_match": _result(
            bool(scenario_match or cross_round_bridged),
            scenario_hashes,
            "same method-independent scenario hash across at least two arms",
            (
                "cross-round policy delta allowed; configuration_hash, route_sha256, and pre_roll_stream_hash match"
                if cross_round_bridged
                else (None if scenario_match else "missing or mismatched scenario hash/arms")
            ),
        ),
        "pre_roll_stream_match": _result(
            bool(preroll_match),
            preroll_hashes,
            "same physical and measurement pre-roll stream across at least two arms",
            None if preroll_match else "missing or mismatched pre-roll stream/arms",
        ),
    }
    if cross_round_bridged:
        cross_arm["cross_round_fairness"] = _result(
            True,
            {
                "configuration_hash": config_hashes[0],
                "route_sha256": route_hashes[0],
                "pre_roll_stream_hash": preroll_hashes[0],
            },
            "configuration_hash, route_sha256, and pre_roll_stream_hash match across rounds",
        )
    if not paired:
        for check in cross_arm.values():
            check.update(status="NOT APPLICABLE", reason="single-arm qualification")
    return {
        "schema_version": 1,
        "runs": runs,
        "cross_arm": cross_arm,
        "status": "PASS"
        if runs
        and all(run["status"] == "PASS" for run in runs)
        and all(
            check["status"] in ("PASS", "NOT APPLICABLE")
            for check in cross_arm.values()
        )
        else "FAIL",
    }


def render_report_plot(episodes: list[Path], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for episode in episodes:
        episode = Path(episode)
        manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
        config = load_benchmark(episode / "config.toml")
        rows = [
            json.loads(line)["snapshot"]
            for line in (episode / "snapshots.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        scored = [row for row in rows if row.get("phase") == "scoring"]
        if not scored:
            axes[0].text(
                0.02,
                0.96 - 0.08 * len(axes[0].texts),
                f"{manifest.get('method')}: no scoring frames ({manifest.get('outcome')})",
                transform=axes[0].transAxes,
                va="top",
            )
            continue
        times = np.arange(len(scored)) * config["controller"]["period_s"]
        label = str(manifest.get("method", episode.name))
        axes[0].plot(
            times,
            [row["observation"]["follower_speed_mps"] for row in scored],
            label=f"{label} ego",
        )
        axes[0].plot(
            times,
            [row["observer"]["leader_speed_mps"] for row in scored],
            linestyle="--",
            label=f"{label} leader",
        )
        axes[1].plot(
            times,
            [row["controller"].get("acceleration_request_mps2") for row in scored],
            label=f"{label} accel request",
        )
        axes[1].plot(
            times,
            [row["controller"].get("steering_request_rad") for row in scored],
            label=f"{label} steering request",
        )
        settling_path = episode / "settling.json"
        settling = (
            json.loads(settling_path.read_text(encoding="utf-8"))
            if settling_path.is_file()
            else []
        )
        pre_roll_rows = [row for row in rows if row.get("phase") == "pre_roll"]
        reference, _ = _stationary_height_reference(settling, pre_roll_rows, config)
        for actor in ("ego", "leader"):
            deviations = []
            for row in scored:
                physical = row.get("observer", {}).get("physical", {}).get(actor, {})
                height = physical.get("origin_above_road_m")
                baseline = None if reference is None else reference[actor]
                deviations.append(
                    None if height is None or baseline is None else height - baseline
                )
            axes[2].plot(times, deviations, label=f"{label} {actor}")
    limits = load_benchmark(Path(episodes[0]) / "config.toml")["straight_qualification"]
    axes[2].axhline(
        limits["maximum_ground_height_deviation_m"],
        color="black",
        linestyle=":",
        label="height limit",
    )
    axes[2].axhline(
        -limits["maximum_ground_height_deviation_m"], color="black", linestyle=":"
    )
    axes[0].set_ylabel("Speed (m/s)")
    axes[1].set_ylabel("Control request")
    axes[2].set_ylabel("Road-relative z deviation (m)")
    axes[2].set_xlabel("Scoring time (s)")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        if axis.lines or axis.texts:
            axis.legend(loc="best")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def write_report(
    episodes: list[Path],
    output_dir: Path,
    *,
    allow_cross_round_policy_delta: bool = False,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(
        episodes, allow_cross_round_policy_delta=allow_cross_round_policy_delta
    )
    report["plot"] = "qualification-traces.png"
    (output_dir / "qualification-report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    render_report_plot(episodes, output_dir / report["plot"])
    return report
