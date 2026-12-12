"""Assemble immutable qualified physical archives into an offline formal dataset.

No simulator or accelerator is started. Re-running requires a distinct output
directory and label; physical archives are read only.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from leader_following.config import file_digest, load_benchmark, sensor_profile
from leader_following.evaluation.object_dataset import load_object_dataset
from leader_following.sim.route_roster import group_route_families
from leader_following.sim.trajectory_collection import generate_noise_variants


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_alignment(truth, observations):
    keys = ("episode", "frame", "timestamp_s")
    if len(truth) < 2 or len(truth) != len(observations):
        raise ValueError("Physical streams must have equal nontrivial full lengths")
    if any(
        tuple(a[k] for k in keys) != tuple(b[k] for k in keys)
        for a, b in zip(truth, observations, strict=True)
    ):
        raise ValueError("Physical truth/observation frame alignment mismatch")
    times = np.asarray([row["timestamp_s"] for row in truth], dtype=float)
    if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("Physical timestamps must be finite and strictly increasing")
    return times


def check_geometry_split(rows):
    grouped = group_route_families(rows)
    splits = {}
    for row in grouped:
        previous = splits.setdefault(row["family_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("Geometric corridor crosses splits: " + row["route_id"])
    return [
        {
            "route_id": r["route_id"],
            "split": r["split"],
            "geometric_family_id": r["family_id"],
        }
        for r in grouped
    ]


def missing_captures(reservations, manifests):
    def key(row, capture):
        return (row["map"], row["split"], row["route_id"], capture)

    expected = {
        key(r, r.get("collection", {}).get("capture_id"))
        for r in reservations
        if r.get("collection", {}).get("capture_id") is not None
    }
    actual = {key(m, m.get("capture_id")) for m in manifests}
    return [
        dict(zip(("map", "split", "route_id", "capture_id"), row))
        for row in sorted(expected - actual)
    ]


def _extent(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite physical or measurement value")
    return [float(values.min()), float(values.max())] if values.size else None


def physical_metrics(truth, observations, times):
    xy = np.asarray([r["leader_actor_origin_xyz_m"][:2] for r in truth], dtype=float)
    ego_xy = np.asarray([r["ego_actor_origin_xyz_m"][:2] for r in truth], dtype=float)
    gaps = np.linalg.norm(xy - ego_xy, axis=1)
    heading = np.unwrap([r["leader_carla_yaw_rad"] for r in truth])
    dt = np.diff(times)
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    speed = distance / dt
    acceleration = np.diff(speed) / ((dt[1:] + dt[:-1]) / 2)
    derivative_valid = (distance > 0.01) & (speed >= 0.2)
    curvature = np.diff(heading)[derivative_valid] / distance[derivative_valid]
    turns = np.rad2deg(np.diff(heading)[derivative_valid])
    return {
        "recorded_span_s": float(times[-1] - times[0]),
        "frames": len(times),
        "leader_speed_mps": _extent(speed),
        "actual_initial_center_gap_m": float(gaps[0]),
        "actual_center_gap_m": _extent(gaps),
        "leader_acceleration_mps2": _extent(acceleration),
        "ego_speed_mps": _extent([r["follower_speed_mps"] for r in observations]),
        "leader_heading_span_rad": float(np.ptp(heading)),
        "leader_net_rotation_rad": float(heading[-1] - heading[0]),
        "left_turn_deg": float(-turns[turns < 0].sum()),
        "right_turn_deg": float(turns[turns > 0].sum()),
        "curvature_frame": "CARLA world y-right, positive yaw clockwise; runtime uses y-left",
        "leader_curvature_rad_per_m": _extent(curvature),
        "curvature_eligible_intervals": int(derivative_valid.sum()),
        "curvature_excluded_degenerate_intervals": int((~derivative_valid).sum()),
        "curved_intervals_abs_curvature_ge_0_01_per_m": int(
            (np.abs(curvature) >= 0.01).sum()
        ),
        "curvature_definition": "Heading delta / distance; speed >= 0.2 m/s and distance > 0.01 m",
        "leader_stationary_intervals": int((speed < 0.1).sum()),
        "leader_moving_intervals": int((speed >= 0.1).sum()),
        "recorded_thirds_rows": [len(x) for x in np.array_split(times, 3)],
    }


def archived_clearance(physics):
    """Recheck the shared clearance on every archived physical motion frame."""
    from leader_following.sim.pilot_metrics import signed_body_clearance

    motion = [r for r in physics if r.get("phase") == "motion"]
    if not motion or any(
        not isinstance(r.get("body_rectangles"), dict)
        or any(r["body_rectangles"].get(role) is None for role in ("ego", "leader"))
        for r in motion
    ):
        raise ValueError("Archived motion frames require complete body geometry")
    clearance = [
        signed_body_clearance(
            r["body_rectangles"]["ego"], r["body_rectangles"]["leader"]
        )
        for r in motion
    ]
    if not np.isfinite(clearance).all() or min(clearance) < 1.0:
        raise ValueError(
            "Archived physical body clearance is below the shared 1 m bound"
        )
    return {
        "minimum_archived_body_clearance_m": float(min(clearance)),
        "archived_body_clearance_frames": len(clearance),
    }


def coverage_checks(sources, variants_per_source):
    """Gate actual independent motion, separately from stochastic replication."""
    train = [s for s in sources if s["manifest"]["split"] == "train"]
    validation = [s for s in sources if s["manifest"]["split"] == "validation"]
    metrics = [s["metrics"] for s in train]
    gaps = [
        (s["manifest"].get("collection_settings") or {}).get("initial_gap_m", 13.0)
        for s in train
    ]
    conditions = {
        "independent_training_sources": 15 <= len(train) <= 30,
        "independent_validation_sources": 4 <= len(validation) <= 8,
        "training_maps": len({s["manifest"]["map"] for s in train}) >= 3,
        "independent_training_driving_time": 480
        <= sum(s["manifest"]["duration_s"] for s in train)
        <= 1800,
        "noise_streams_per_source": 3 <= variants_per_source <= 5,
        "actual_alternating_turns_training": any(
            min(m["left_turn_deg"], m["right_turn_deg"]) >= 30 for m in metrics
        ),
        "actual_continuous_rotation_training": any(
            abs(m["leader_net_rotation_rad"]) >= np.deg2rad(355.0) for m in metrics
        ),
        "actual_stationary_and_moving_training": any(
            m["leader_stationary_intervals"] >= 20
            and m["leader_moving_intervals"] >= 100
            for m in metrics
        ),
        "actual_sharp_turn_training": any(
            m["leader_curvature_rad_per_m"] is not None
            and max(abs(v) for v in m["leader_curvature_rad_per_m"]) >= 0.08
            and m["leader_heading_span_rad"] >= np.deg2rad(30.0)
            for m in metrics
        ),
        "near_nominal_far_safe_start_gaps": min(gaps, default=13.0) <= 9.5
        and max(gaps, default=13.0) >= 16.0,
    }
    return {key: "PASS" if passed else "FAIL" for key, passed in conditions.items()}


def discover_sources(roots, routes, retained_root, *, exclude_failed=False):
    sources, excluded, seen, paths = [], [], set(), set()
    for root in roots:
        root = Path(root).resolve()
        if not root.is_dir():
            raise ValueError("Missing physical root: " + str(root))
        manifests = sorted(root.rglob("manifest.json"))
        physical_found = False
        for path in manifests:
            manifest = read_json(path)
            if manifest.get("kind") != "physical_numeric_pilot_episode":
                continue
            physical_found = True
            if path in paths:
                raise ValueError("Physical source supplied through overlapping roots")
            paths.add(path)
            if (
                manifest.get("status") != "PASS"
                or manifest.get("quality", {}).get("status") != "PASS"
            ):
                if exclude_failed:
                    excluded.append(
                        {
                            "manifest": str(path),
                            "reason": "physical qualification FAIL",
                            "quality": manifest.get("quality"),
                        }
                    )
                    continue
                raise ValueError("Unqualified physical source: " + str(path))
            route = routes.get(manifest.get("route_id"))
            if route is None:
                raise ValueError(
                    "Source route absent from geometry reservations: " + str(path)
                )
            for field in ("map", "split", "family_id", "route_sha256"):
                if manifest.get(field) != route.get(field):
                    raise ValueError(
                        "Source/roster " + field + " mismatch: " + str(path)
                    )
            if manifest["split"] not in ("train", "validation"):
                raise ValueError("Development/final source forbidden")
            retained = root == retained_root
            if manifest["map"] not in ("Town02", "Town03", "Town04", "Town11"):
                raise ValueError(
                    "Formal physical source map is outside reserved train/validation maps"
                )
            checks = manifest["quality"].get("checks", {})
            if not checks or any(v != "PASS" for v in checks.values()):
                raise ValueError("Physical quality checks do not all pass")
            if not retained and (
                checks.get("minimum_body_clearance") != "PASS"
                or manifest["quality"]
                .get("metrics", {})
                .get("minimum_body_clearance_m", -1)
                < 1
            ):
                raise ValueError(
                    "New physical source lacks archived 1 m body-clearance qualification"
                )
            for name in ("truth.jsonl.gz", "observation.jsonl.gz", "physics.jsonl.gz"):
                if file_digest(path.parent / name) != manifest["files"][name]["sha256"]:
                    raise ValueError(
                        "Physical stream SHA mismatch: " + str(path.parent / name)
                    )
            identity = manifest["source_trajectory_sha256"]
            if identity in seen:
                raise ValueError("Duplicate physical source trajectory")
            seen.add(identity)
            truth = read_rows(path.parent / "truth.jsonl.gz")
            clearance_metrics = archived_clearance(
                read_rows(path.parent / "physics.jsonl.gz")
            )
            observations = read_rows(path.parent / "observation.jsonl.gz")
            times = check_alignment(truth, observations)
            if len(truth) != manifest["frames"]:
                raise ValueError("Physical frame count differs from archive manifest")
            # Recompute the canonical trajectory identity, independently of file hash.
            import hashlib

            identity_actual = hashlib.sha256(
                json.dumps(
                    truth, sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode()
            ).hexdigest()
            if identity_actual != identity:
                raise ValueError("Canonical source trajectory SHA mismatch")
            sources.append(
                {
                    "path": path,
                    "manifest": manifest,
                    "route": route,
                    "retained": retained,
                    "truth": truth,
                    "metrics": {
                        **physical_metrics(truth, observations, times),
                        **clearance_metrics,
                    },
                }
            )
        if not physical_found:
            raise ValueError("No physical manifests in root: " + str(root))
    if not sources:
        raise ValueError("No qualified sources")
    return sources, excluded


def variant_metrics(episode):
    observations = episode.observations
    valid = [r.measurement for r in observations if r.measurement.valid]
    xy = np.asarray([r.relative_position_xy for r in valid], dtype=float).reshape(-1, 2)
    times = np.asarray([r.ego.timestamp for r in observations])
    runs, start = [], None
    for i, row in enumerate(observations):
        if not row.measurement.valid and start is None:
            start = i
        if row.measurement.valid and start is not None:
            runs.append(float(times[i] - times[start]))
            start = None
    if start is not None:
        runs.append(float(times[-1] - times[start] + np.median(np.diff(times))))
    return {
        "episode": episode.metadata["episode"],
        "split": episode.metadata["split"],
        "source": episode.metadata["source_trajectory_sha256"],
        "rows": len(observations),
        "valid_rows": len(valid),
        "valid_fraction": len(valid) / len(observations),
        "valid_thirds_rows": [
            sum(r.measurement.valid for r in chunk)
            for chunk in np.array_split(np.asarray(observations, dtype=object), 3)
        ],
        "invalid_reasons": dict(
            Counter(
                r.measurement.reason for r in observations if not r.measurement.valid
            )
        ),
        "dropout_duration_s": _extent(runs),
        "range_m": _extent(np.linalg.norm(xy, axis=1)),
        "bearing_rad": _extent(np.arctan2(xy[:, 1], xy[:, 0])),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-root", type=Path, action="append", required=True)
    p.add_argument(
        "--retained-root",
        type=Path,
        help="Legacy four-source root; defaults to first physical root",
    )
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--variants-per-source", type=int, default=3)
    p.add_argument("--exclude-failed", action="store_true")
    p.add_argument(
        "--allow-shortage",
        action="store_true",
        help="Explicitly accept and report absent reserved captures",
    )
    a = p.parse_args(argv)
    if (
        Path(a.label).name != a.label
        or a.label in (".", "..")
        or a.variants_per_source < 1
    ):
        raise ValueError("Label must be one directory name and variant count positive")
    config = load_benchmark(a.config)
    if float(sensor_profile(config, "nominal").fov_degrees) != 90:
        raise ValueError("Formal dataset requires 90 degree nominal FOV")
    roster = read_json(a.roster)
    rows = roster.get("geometry_reservations", roster["reservations"])
    routes = {r["route_id"]: r for r in rows}
    if len(routes) != len(rows):
        raise ValueError("Geometry reservations contain duplicate route IDs")
    retained_root = (a.retained_root or a.physical_root[0]).resolve()
    sources, excluded = discover_sources(
        a.physical_root, routes, retained_root, exclude_failed=a.exclude_failed
    )
    missing = missing_captures(roster["reservations"], [s["manifest"] for s in sources])
    if missing and not a.allow_shortage:
        raise ValueError("Missing reserved physical captures: " + json.dumps(missing))
    if sum(s["retained"] for s in sources) != 4:
        raise ValueError(
            "Formal assembly requires all four retained qualified physical sources"
        )
    grouping_input = [dict(r) for r in rows]
    for i, source in enumerate(sources):
        m = source["manifest"]
        for role in ("ego", "leader"):
            grouping_input.append(
                {
                    "route_id": f"physical-{i}-{role}",
                    "map": m["map"],
                    "split": m["split"],
                    "xyz": [r[role + "_actor_origin_xyz_m"] for r in source["truth"]],
                }
            )
    grouping = check_geometry_split(grouping_input)
    motion_coverage = coverage_checks(sources, a.variants_per_source)
    if any(value != "PASS" for value in motion_coverage.values()):
        raise ValueError(
            "Formal motion coverage gate failed: "
            + ", ".join(
                key for key, value in motion_coverage.items() if value != "PASS"
            )
        )
    a.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "status": "PASS",
        "final_test_capture_started": False,
        "qualified_sources": [],
        "episodes": [],
    }
    variants = []
    for i, source in enumerate(sources):
        m, path = source["manifest"], source["path"]
        qualified = {
            key: m[key]
            for key in (
                "source_trajectory_sha256",
                "status",
                "map",
                "split",
                "family_id",
                "route_sha256",
            )
        }
        qualified.update(
            source_geometry_sha256=m["files"]["truth.jsonl.gz"]["sha256"],
            physics_receipt_sha256=m["provenance"]["physics_receipt_sha256"],
        )
        summary["qualified_sources"].append(qualified)
        summary["episodes"].append(
            {**qualified, "output": str(path.parent), "episode": m["episode"]}
        )
        # Immutable manifest family remains authoritative; aliases are receipt-only.
        route = dict(source["route"], seed=m.get("capture_seed", m["simulation_seed"]))
        for generated in generate_noise_variants(
            path.parent / "truth.jsonl.gz",
            a.config,
            a.output_dir / a.label / f"source-{i:03d}",
            route=route,
            quality=m["quality"],
            count=a.variants_per_source,
            profile_name="nominal",
        ):
            variants.append(
                {
                    "manifest": str(generated.resolve()),
                    "split": m["split"],
                    "profile": "nominal",
                    "source": m["source_trajectory_sha256"],
                }
            )
    episodes = load_object_dataset(
        [Path(v["manifest"]) for v in variants], config_path=a.config
    )
    by_source = {s["manifest"]["source_trajectory_sha256"]: s for s in sources}
    for ep in episodes:
        if float(ep.metadata["sensor_profile"]["fov_degrees"]) != 90:
            raise ValueError("Formal dataset requires 90 degree FOV")
        original = by_source[ep.metadata["source_trajectory_sha256"]]["truth"]
        if len(ep.observations) != len(original) or any(
            observation.ego.timestamp != row["timestamp_s"]
            for observation, row in zip(ep.observations, original, strict=True)
        ):
            raise ValueError(
                "Generated dataset truncated or misaligned physical source"
            )
    quality = [variant_metrics(ep) for ep in episodes]
    physical = [
        {
            **s["metrics"],
            "manifest": str(s["path"]),
            "manifest_sha256": file_digest(s["path"]),
            "retained": s["retained"],
            **{
                k: s["manifest"].get(k)
                for k in (
                    "map",
                    "split",
                    "route_id",
                    "family_id",
                    "duration_s",
                    "capture_id",
                    "collection_settings",
                    "source_trajectory_sha256",
                )
            },
        }
        for s in sources
    ]
    report = {
        "status": "PASS",
        "config_sha256": file_digest(a.config),
        "roster_sha256": file_digest(a.roster),
        "physical_counts": dict(Counter(s["manifest"]["split"] for s in sources)),
        "retained_count": sum(s["retained"] for s in sources),
        "new_count": sum(not s["retained"] for s in sources),
        "physical_duration_s": sum(s["manifest"]["duration_s"] for s in sources),
        "missing_reserved_captures": missing,
        "excluded": excluded,
        "physical_sources": physical,
        "variants": quality,
        "geometry_split_check": grouping,
        "noise_variants_count_as_physical_episodes": False,
        "motion_coverage_basis": "Recorded physical speed, acceleration, heading and curvature; route class is not motion evidence",
        "motion_coverage_checks": motion_coverage,
    }
    write_json(
        a.output_dir / "variants.json",
        {"config_sha256": file_digest(a.config), "variants": variants},
    )
    write_json(a.output_dir / "quality.json", report)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
        ax.bar(range(len(quality)), [q["valid_fraction"] for q in quality])
        ax.set(
            xlabel="Offline observation stream",
            ylabel="Valid observation fraction",
            ylim=(0, 1),
            title="Formal 90 degree dataset availability",
        )
        fig.savefig(a.output_dir / "availability.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    # Publish the trainer-acceptable PASS summary only after all QA succeeds.
    write_json(a.output_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                "output": str(a.output_dir),
                "physical_counts": report["physical_counts"],
                "streams": len(variants),
                "excluded": len(excluded),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
