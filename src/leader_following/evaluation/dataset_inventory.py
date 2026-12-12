"""Evidence-bound physical-source and noisy-stream inventory, offline only."""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from math import hypot, isclose, isfinite
from pathlib import Path

import numpy as np

from leader_following.config import file_digest
from leader_following.evaluation.object_dataset import load_object_dataset
from leader_following.sim.pilot_metrics import signed_body_clearance
from leader_following.sim.route_roster import validate_scoring_geometry


SPLITS = ("train", "validation", "test")
SPEED_BINS = ((0, 4), (4, 10), (10, 20), (20, 30))
DISTANCE_BINS = ((0, 5), (5, 10), (10, 20), (20, 40), (40, 150))
DEFINITIONS = {
    "physical_source": "One unique source_trajectory_sha256, never a sensor-noise variant.",
    "percentages": "Split physical_pct uses all selected physical sources; augmented_pct uses all final noisy rows. Category source_pct uses selected physical sources in its split. Frame percentages use the named frame denominator.",
    "duration": "Exposure support duration = last timestamp - first timestamp + sample period; compared with manifest duration. No settling frames.",
    "geometry": "Manifest scoring_geometry.class is checked against actual scoring-window leader XY with the shared validator at 1cm resolution. Full planned corridor/support remains the archived qualification's responsibility. Left/right overlap, from left-positive unwrapped leader yaw sampled after >=1m motion, with >=1 degree cumulative signed change. Straight sources get neither direction tag.",
    "speed": "Actual horizontal speed = hypot(native vx, native vy) at archived motion snapshots, not 3D speed, target or distance derivative. Target rows use archived per-frame commands. Schedule JSON and SHA identify declared schedules. Bins [low, high), final includes upper bound; outside separately.",
    "behavior": "Declared schedule profile and piecewise-linear schedule SHA are source identity. Actual frames partition into stopped (v<=0.3m/s), accelerating (dv/dt>0.2m/s²), decelerating (<-0.2), cruise (remaining), first moving sample unknown. Stop-go overlaps: stopped and moving frames with a transition. Starting acceleration may overlap a declared cruise source.",
    "distance": "Declared initial gap is route station gap, not body clearance. Actual center gap is horizontal actor-origin distance. Body clearance is signed oriented footprint separation. Initial actual distances use first motion snapshot. Definitions are never substituted.",
    "attempts": "All origin episodes and explicit selections/rejections, deduplicated by output. Batch FAIL remains FAIL when an individually PASS source is selected. Selection never rewrites original status.",
    "observations": "Every row of every final noisy stream. Valid, dropout, out_of_fov, out_of_range and other_invalid are exclusive. Zero means measured zero over validated streams; missing streams use null. Test zero means no collected test sources, never fabricated Town05.",
    "physics": "100Hz evidence is fixed_delta_seconds=.01 and five finite interval gyro subsamples per 20Hz snapshot, with stride=5. The archive stores paused 20Hz snapshots, not full 100Hz physics telemetry. Timestamp/frame joins, gyro interval/mean, actual steering, hashes and coordinate contract are checked.",
    "qa_scope": "Offline archive consistency only. PASS does not release training or replace coverage, geometric-family corridor qualification, vehicle qualification or formal freeze review.",
}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path):
    return [
        json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()
    ]


def _identity(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _path(root, value):
    path = Path(str(value).replace("\\", "/"))
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Evidence path escapes explicit root: {value}")
    return path


def _stats(values):
    keys = ("min_mps", "mean_mps", "p50_mps", "p95_mps", "max_mps")
    if not values:
        return dict.fromkeys(keys)
    if not all(isfinite(x) for x in values):
        raise ValueError("Nonfinite speed evidence")
    return {
        k: float(v)
        for k, v in zip(
            keys,
            (
                min(values),
                np.mean(values),
                np.percentile(values, 50),
                np.percentile(values, 95),
                max(values),
            ),
            strict=True,
        )
    }


def _bins(values, bins, prefix, unit):
    counts = {f"{prefix}_{lo}_to_{hi}_{unit}": None for lo, hi in bins}
    counts[f"{prefix}_outside_bins"] = None
    if values is not None:
        counts = {
            f"{prefix}_{lo}_to_{hi}_{unit}": sum(
                lo <= x < hi or (i == len(bins) - 1 and x == hi) for x in values
            )
            for i, (lo, hi) in enumerate(bins)
        }
        counts[f"{prefix}_outside_bins"] = len(values) - sum(counts.values())
    return counts


def _pct(n, denominator):
    return 100 * n / denominator if denominator else 0.0


def build_inventory(
    summary_path: Path,
    dataset: Path,
    config_path: Path,
    *,
    root: Path,
    scope="development",
    geometry_release: Path | None = None,
) -> dict:
    """Read explicit source selection/origins and final manifests; retain QA failures."""
    root = root.resolve()
    summary_path, dataset = _path(root, summary_path), _path(root, dataset)
    summary = _json(summary_path)
    failures, checks, evidence = [], [], []

    def check(ok, name, message, source=None):
        item = {"check": name, "source": source, "message": message}
        (checks if ok else failures).append(item)

    def archive(path):
        evidence.append(
            {
                "path": str(path.relative_to(root))
                if path.is_relative_to(root)
                else str(path),
                "sha256": file_digest(path),
            }
        )

    archive(summary_path)
    archive(config_path.resolve())
    check(scope in ("development", "formal"), "scope", f"Report scope {scope}")
    check(
        summary.get("status") == "PASS", "selection", "Selection summary must be PASS"
    )
    check(
        isinstance(summary.get("qualified_sources"), list),
        "selection",
        "Explicit qualified_sources required",
    )
    selected_entries = summary.get("episodes", [])
    selected = {
        x.get("source_trajectory_sha256") for x in summary.get("qualified_sources", [])
    }
    check(
        None not in selected
        and len(selected) == len(summary.get("qualified_sources", [])),
        "duplicates",
        "Unique qualified physical source identities required",
    )
    check(
        selected
        == {
            x.get("source_trajectory_sha256")
            for x in selected_entries
            if x.get("status") == "PASS"
        },
        "selection",
        "Episodes must match individually PASS qualified_sources",
    )
    attempts = {}
    for origin in summary.get("origins", []):
        try:
            path = _path(root, origin["path"])
            doc = _json(path)
            archive(path)
            check(
                file_digest(path) == origin.get("sha256"),
                "origin_hash",
                f"Origin SHA256 {path}",
            )
            check(
                doc.get("status") == origin.get("original_status"),
                "origin_status",
                f"Preserved origin batch status {path}",
            )
            for entry in doc.get("episodes", []):
                attempts[str(_path(root, entry["output"]))] = (
                    entry,
                    doc.get("status"),
                    str(path.relative_to(root)),
                )
        except (OSError, ValueError, KeyError) as exc:
            check(False, "origin", str(exc))
    for entry in [*summary.get("rejected_sources", []), *selected_entries]:
        try:
            location = str(_path(root, entry["output"]))
            attempts.setdefault(
                location,
                (entry, summary.get("status"), str(summary_path.relative_to(root))),
            )
        except (ValueError, KeyError) as exc:
            check(False, "attempt", str(exc))

    sources, attempts_table = [], []
    seen, family_splits, geometry_splits = set(), {}, {}
    for location, (entry, batch_status, origin_path) in attempts.items():
        folder = Path(location)
        sid = entry.get("source_trajectory_sha256")
        accepted = sid in selected
        manifest, reasons = {}, []
        try:
            path = folder / "manifest.json"
            manifest = _json(path)
            archive(path)
            quality = manifest.get("quality", {})
            reasons.extend(
                f"{k}={v}" for k, v in quality.get("checks", {}).items() if v != "PASS"
            )
            geometry = quality.get("scoring_geometry", {})
            if geometry.get("status") != "PASS":
                reasons.append(
                    geometry.get("reason", "scoring_geometry unknown/failed")
                )
            if accepted:
                check(
                    manifest.get("status") == entry.get("status") == "PASS"
                    and quality.get("status") == "PASS",
                    "physical_quality",
                    "Selected source and manifest quality PASS",
                    sid,
                )
        except (OSError, ValueError) as exc:
            check(False, "attempt_manifest", str(exc), sid)
            reasons.append("missing/invalid manifest")
        if entry.get("reason"):
            reasons.append(str(entry["reason"]))
        if not accepted and not reasons:
            reasons.append("not selected; no explicit rejection reason recorded")
        attempts_table.append(
            {
                "source": sid,
                "capture_id": entry.get("capture_id", manifest.get("capture_id")),
                "map": entry.get("map", manifest.get("map")),
                "split": entry.get("split", manifest.get("split")),
                "origin_summary": origin_path,
                "origin_batch_status": batch_status,
                "source_status": entry.get("status"),
                "accepted": accepted,
                "reasons": "; ".join(reasons)
                if reasons
                else "individual PASS selected",
                "output": str(folder.relative_to(root)),
            }
        )
        if not accepted:
            continue
        duplicate = sid in seen
        check(not duplicate, "duplicates", "No duplicate selected physical source", sid)
        if duplicate:
            continue
        seen.add(sid)
        if not manifest:
            sources.append(
                {
                    "source": sid,
                    "split": entry.get("split"),
                    "family": entry.get("family_id"),
                    "map": entry.get("map"),
                    "raw_frames": None,
                    "duration_s": None,
                }
            )
            continue
        family, split = manifest.get("family_id"), manifest.get("split")
        check(
            family is not None and family_splits.setdefault(family, split) == split,
            "family_split",
            "No physical family split leak",
            sid,
        )
        check(
            manifest.get("source_trajectory_sha256") == sid
            and family == entry.get("family_id")
            and split == entry.get("split"),
            "binding",
            "Selection source/family/split raw manifest binding",
            sid,
        )
        check(
            manifest.get("schema_version") == 1,
            "raw_schema",
            "Physical schema version 1",
            sid,
        )
        geometry_hash = (
            manifest.get("files", {}).get("truth.jsonl.gz", {}).get("sha256")
        )
        check(
            geometry_hash is not None
            and geometry_splits.setdefault(geometry_hash, split) == split,
            "geometry_split",
            "No raw geometry SHA split leak",
            sid,
        )
        raw = {}
        for name in ("truth", "observation", "physics"):
            try:
                path = folder / f"{name}.jsonl.gz"
                digest = file_digest(path)
                check(
                    digest == manifest["files"][path.name]["sha256"],
                    "raw_hash",
                    f"{name} file SHA256",
                    sid,
                )
                raw[name] = _rows(path)
                archive(path)
            except (OSError, ValueError, KeyError) as exc:
                check(False, "raw_evidence", f"{name}: {exc}", sid)
        truth, telemetry = raw.get("truth", []), raw.get("observation", [])
        if truth:
            try:
                check(
                    _identity(truth) == sid,
                    "source_identity",
                    "Canonical decompressed truth rows match physical source identity",
                    sid,
                )
            except (ValueError, TypeError) as exc:
                check(False, "source_identity", str(exc), sid)
        motion = [r for r in raw.get("physics", []) if r.get("phase") == "motion"]
        quality = manifest.get("quality", {})
        geometry = quality.get("scoring_geometry", {})
        source = {
            "source": sid,
            "split": split,
            "map": manifest.get("map"),
            "family": family,
            "manifest": str((folder / "manifest.json").relative_to(root)),
            "manifest_sha256": file_digest(folder / "manifest.json"),
            "geometry_sha256": geometry_hash,
            "route_sha256": manifest.get("route_sha256"),
            "telemetry_sha256": manifest.get("files", {})
            .get("observation.jsonl.gz", {})
            .get("sha256"),
            "raw_frames": len(truth) if truth else None,
            "duration_s": None,
            "geometry": geometry.get("class"),
            "directions": [],
            "settings": manifest.get("collection_settings", {}),
            "speed": {},
            "targets": {},
            "distance": {},
            "behavior": {},
        }
        settings = source["settings"]
        schedule = settings.get("leader_speed_schedule_mps")
        try:
            schedule_ok = (
                isinstance(schedule, list)
                and bool(schedule)
                and all(
                    len(point) == 2
                    and all(type(v) in (int, float) and isfinite(v) for v in point)
                    for point in schedule
                )
                and schedule[0][0] == 0
                and all(b[0] > a[0] for a, b in zip(schedule, schedule[1:]))
                and isinstance(settings.get("leader_speed_profile"), str)
            )
        except (TypeError, ValueError):
            schedule_ok = False
        check(
            schedule_ok,
            "schedule",
            "Finite ordered explicit leader speed schedule/profile required",
            sid,
        )
        if not schedule_ok:
            source["settings"] = {**settings, "leader_speed_schedule_mps": None}
        try:
            period = manifest["sample_period_s"]
            if not isfinite(period) or period <= 0:
                raise ValueError("Nonfinite/nonpositive sample period")
            check(
                isclose(period, 0.05)
                and isclose(manifest["fixed_delta_seconds"], 0.01)
                and manifest["capture_frame_stride"] == 5,
                "timing",
                "100Hz physics configuration / 20Hz sample stride",
                sid,
            )
            check(
                len(truth) == len(telemetry) == len(motion) == manifest["frames"]
                and bool(truth),
                "coverage",
                "Full equal-length truth/telemetry/motion streams",
                sid,
            )
            times = [float(r["timestamp_s"]) for r in truth]
            if not times or not all(isfinite(t) for t in times):
                raise ValueError("Missing/nonfinite exposure timestamps")
            check(
                all(isfinite(t) for t in times)
                and all(
                    isclose(b - a, 0.05, abs_tol=1e-6) for a, b in zip(times, times[1:])
                ),
                "timestamps",
                "Strict finite 20Hz exposure timestamps",
                sid,
            )
            source["duration_s"] = times[-1] - times[0] + period
            check(
                isclose(source["duration_s"], manifest["duration_s"], abs_tol=1e-5),
                "duration",
                "Actual exposure duration equals manifest",
                sid,
            )
            for t, obs, p in zip(truth, telemetry, motion, strict=True):
                if not (
                    t["frame"] == obs["frame"] == p["frame"]
                    and isclose(t["timestamp_s"], obs["timestamp_s"], abs_tol=1e-8)
                    and isclose(t["timestamp_s"], p["timestamp_s"], abs_tol=1e-8)
                ):
                    raise ValueError("Mismatched truth/ego/physics frame or timestamp")
                interval = obs["yaw_rate_interval_s"]
                gyro = p["ego_gyro_interval_samples_rps"]
                if not (
                    obs.get("steering_is_actual") is True
                    and all(
                        isfinite(obs[k])
                        for k in (
                            "steering",
                            "follower_speed_mps",
                            "follower_yaw_rate_rps",
                            "yaw_rate_interval_s",
                        )
                    )
                    and isclose(interval, period, abs_tol=1e-6)
                    and len(gyro) == 5
                    and all(isfinite(g) for g in gyro)
                    and isclose(
                        float(np.mean(gyro)), obs["follower_yaw_rate_rps"], abs_tol=1e-7
                    )
                ):
                    raise ValueError(
                        "Invalid actual steering / finite causal preceding gyro interval mean"
                    )
            check(
                True,
                "coordinate_telemetry",
                "Frame joins, actual steering, gyro interval and five-substep mean",
                sid,
            )
            check(
                all(b["frame"] - a["frame"] == 5 for a, b in zip(truth, truth[1:])),
                "frame_stride",
                "Capture frame stride five",
                sid,
            )
            retained, previous = [], None
            for row in truth:
                xy = row["leader_actor_origin_xyz_m"][:2]
                if (
                    previous is None
                    or hypot(xy[0] - previous[0], xy[1] - previous[1]) >= 1.0
                ):
                    retained.append(-row["leader_carla_yaw_rad"])
                    previous = xy
            changes = np.diff(np.unwrap(retained))
            if source["geometry"] != "straight":
                source["directions"] = [
                    name
                    for name, total in (
                        ("left", np.sum(changes[changes > 0])),
                        ("right", -np.sum(changes[changes < 0])),
                    )
                    if total >= np.deg2rad(1)
                ]
            check(
                geometry.get("status") == "PASS" and source["geometry"] is not None,
                "geometry",
                "Qualified scoring geometry available",
                sid,
            )
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            check(False, "physical_contract", str(exc), sid)
        try:
            points = []
            for row in truth:
                xyz = row["leader_actor_origin_xyz_m"]
                point = (xyz[0], -xyz[1])
                if (
                    not points
                    or hypot(point[0] - points[-1][0], point[1] - points[-1][1]) >= 0.01
                ):
                    points.append(point)
            recomputed = validate_scoring_geometry(points, source["geometry"])
            source["recomputed_geometry"] = recomputed
            check(
                True,
                "geometry_recomputed",
                "Actual scoring leader XY matches declared geometry at 1cm resolution",
                sid,
            )
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            check(False, "geometry_recomputed", str(exc), sid)
        if motion:
            try:
                for actor in ("leader", "ego"):
                    speeds = [
                        hypot(*r["physical"][actor]["velocity_xyz_mps"][:2])
                        for r in motion
                    ]
                    if not all(isfinite(v) for v in speeds):
                        raise ValueError("Nonfinite horizontal native speed")
                    source["speed"][actor] = speeds
                    key = (
                        "leader_target_speed_mps"
                        if actor == "leader"
                        else "follower_target_speed_mps"
                    )
                    targets = [r[key] for r in motion]
                    if not all(isfinite(v) for v in targets):
                        raise ValueError("Nonfinite commanded target speed")
                    source["targets"][actor] = targets
                    counts = Counter()
                    for i, speed in enumerate(speeds):
                        if speed <= 0.3:
                            counts["stopped"] += 1
                        elif i == 0:
                            counts["unknown"] += 1
                        else:
                            dt = motion[i]["timestamp_s"] - motion[i - 1]["timestamp_s"]
                            acc = (speed - speeds[i - 1]) / dt
                            counts[
                                "accelerating"
                                if acc > 0.2
                                else "decelerating"
                                if acc < -0.2
                                else "cruise"
                            ] += 1
                    source["behavior"][actor] = {
                        k: counts[k]
                        for k in (
                            "stopped",
                            "accelerating",
                            "decelerating",
                            "cruise",
                            "unknown",
                        )
                    }
                body = [
                    signed_body_clearance(
                        r["body_rectangles"]["ego"], r["body_rectangles"]["leader"]
                    )
                    for r in motion
                ]
                center = [
                    hypot(
                        r["leader_actor_origin_xyz_m"][0]
                        - r["ego_actor_origin_xyz_m"][0],
                        r["leader_actor_origin_xyz_m"][1]
                        - r["ego_actor_origin_xyz_m"][1],
                    )
                    for r in truth
                ]
                if not all(isfinite(x) for x in body + center):
                    raise ValueError("Nonfinite geometry distance")
                source["distance"] = {"body": body, "center": center}
                check(
                    min(body)
                    >= manifest["collection_settings"]["minimum_body_clearance_m"],
                    "clearance",
                    "Signed body clearance meets declared minimum",
                    sid,
                )
                check(
                    all(r["collision_event_count"] == 0 for r in motion),
                    "collision",
                    "Zero recorded collision events",
                    sid,
                )
            except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
                check(False, "physical_metrics", str(exc), sid)
        sources.append(source)
    check(
        seen == selected, "selection", "Every selected physical source is represented"
    )

    manifests = sorted(dataset.rglob("manifest.json"))
    variants, variant_keys, observation_counts = [], set(), defaultdict(Counter)
    valid_stream_splits = set()
    check(bool(manifests), "noisy_streams", "Final dataset manifests must exist")
    try:
        episodes = load_object_dataset(manifests, config_path=config_path)
        check(
            True,
            "dataset_loader",
            "Validated final schema, hashes, coordinate, timestamps and split-family isolation",
        )
    except (OSError, ValueError, KeyError) as exc:
        episodes = ()
        check(False, "dataset_loader", str(exc))
    source_by_id = {s["source"]: s for s in sources}
    for path, episode in zip(manifests, episodes, strict=False):
        m = episode.metadata
        archive(path)
        sid, split = m["source_trajectory_sha256"], m["split"]
        source = source_by_id.get(sid)
        check(
            source is not None,
            "noise_binding",
            "Noisy stream belongs to selected physical source",
            sid,
        )
        if source is not None:
            try:
                physical_path = _path(root, m["physical_source_manifest"])
                check(
                    physical_path == root / source["manifest"]
                    and file_digest(physical_path)
                    == m.get("physical_source_manifest_sha256")
                    == source["manifest_sha256"],
                    "noise_binding",
                    "Noisy physical-source manifest/hash binding",
                    sid,
                )
                check(
                    m.get("physical_source_quality_status") == "PASS"
                    and m.get("physical_source_family_id")
                    == source["family"]
                    == m["trajectory_family"]
                    and m.get("physical_source_split") == split == source["split"]
                    and m.get("physical_source_map") == source["map"],
                    "noise_binding",
                    "Noisy map/family/split/quality binding",
                    sid,
                )
                check(
                    m["source_sha256"]["geometry"] == source["geometry_sha256"]
                    and m["source_sha256"]["ego_telemetry"]
                    == source["telemetry_sha256"],
                    "noise_binding",
                    "Exact selected geometry and ego bytes",
                    sid,
                )
                check(
                    len(episode.observations) == source["raw_frames"],
                    "noise_coverage",
                    "Full physical-source noisy stream",
                    sid,
                )
            except (KeyError, OSError, ValueError) as exc:
                check(False, "noise_binding", str(exc), sid)
        key = (sid, m["sensor_profile_sha256"], m["sensor_seed"])
        check(
            key not in variant_keys,
            "duplicates",
            "No duplicate source/profile/seed noisy variant",
            sid,
        )
        variant_keys.add(key)
        count = observation_counts[split]
        for obs in episode.observations:
            measurement = obs.measurement
            count["frames"] += 1
            count[
                "valid"
                if measurement.valid
                else measurement.reason or "unknown_invalid"
            ] += 1
        valid_stream_splits.add(split)
        variants.append(
            {
                "source": sid,
                "split": split,
                "manifest": str(path.relative_to(root)),
                "sensor_seed": m["sensor_seed"],
                "profile": m["sensor_profile_name"],
                "frames": len(episode.observations),
            }
        )
    check(
        {v["source"] for v in variants} == selected,
        "noise_coverage",
        "Every selected source has final noisy streams",
    )
    tables = _tables(
        sources,
        variants,
        attempts_table,
        observation_counts,
        valid_stream_splits,
        bool(episodes),
    )
    report = {
        "schema_version": 1,
        "scope": scope,
        "summary": str(summary_path.relative_to(root)),
        "dataset": str(dataset.relative_to(root)),
        "config_sha256": file_digest(config_path),
        "definitions": DEFINITIONS,
        "qa": {
            "status": "FAIL" if failures else "PASS",
            "passed_checks": len(checks),
            "failures": failures,
            "checks": checks,
        },
        "tables": tables,
        "sources": sources,
        "variants": variants,
        "evidence": evidence,
        "final_test_capture_started": summary.get("final_test_capture_started"),
    }
    add_requested_summaries(report, root=root, geometry_release=geometry_release)
    return report


def _tables(
    sources, variants, attempts, observation_counts, valid_stream_splits, loaded
):
    tables = {
        name: []
        for name in (
            "01_split_overview",
            "02_geometry_scenarios",
            "03_speed_distribution",
            "04_speed_behavior",
            "05_map_family_split",
            "06_distance_distribution",
            "07_attempted_sources",
            "08_observation_quality",
        )
    }
    tables["07_attempted_sources"] = attempts
    total_frames = sum(v["frames"] for v in variants)
    for split in SPLITS:
        ss = [s for s in sources if s["split"] == split]
        vv = [v for v in variants if v["split"] == split]

        def known_sum(key):
            return (
                sum(s[key] for s in ss)
                if all(s.get(key) is not None for s in ss)
                else None
            )

        tables["01_split_overview"].append(
            {
                "split": split,
                "maps": ",".join(sorted({str(s["map"]) for s in ss})),
                "route_families": len({s["family"] for s in ss}),
                "physical_sources": len(ss),
                "physical_duration_s": known_sum("duration_s"),
                "raw_frames": known_sum("raw_frames"),
                "noise_variants_per_source": json.dumps(
                    dict(Counter(Counter(v["source"] for v in vv).values())),
                    sort_keys=True,
                ),
                "temporal_streams": len(vv) if loaded else (0 if not ss else None),
                "augmented_frames": sum(v["frames"] for v in vv)
                if loaded
                else (0 if not ss else None),
                "physical_pct": _pct(len(ss), len(sources)),
                "physical_pct_denominator": len(sources),
                "augmented_pct": _pct(sum(v["frames"] for v in vv), total_frames)
                if loaded
                else None,
                "augmented_pct_denominator": total_frames if loaded else None,
            }
        )
        tags = Counter(
            tag
            for s in ss
            for tag in [s.get("geometry") or "unknown", *s.get("directions", [])]
        )
        for tag, n in sorted(tags.items()):
            tables["02_geometry_scenarios"].append(
                {
                    "split": split,
                    "tag": tag,
                    "physical_sources": n,
                    "source_pct": _pct(n, len(ss)),
                    "source_pct_denominator": len(ss),
                    "overlapping_direction_tag": tag in ("left", "right"),
                }
            )
        for map_id in sorted({s["map"] for s in ss}):
            for family in sorted({s["family"] for s in ss if s["map"] == map_id}):
                family_sources = [
                    s for s in ss if s["map"] == map_id and s["family"] == family
                ]
                tables["05_map_family_split"].append(
                    {
                        "split": split,
                        "map": map_id,
                        "family": family,
                        "physical_sources": len(family_sources),
                        "raw_frames": sum(s["raw_frames"] for s in family_sources)
                        if all(s["raw_frames"] is not None for s in family_sources)
                        else None,
                        "sources": ",".join(s["source"] for s in family_sources),
                    }
                )
        count = observation_counts[split]
        available = split in valid_stream_splits or not ss
        obs_row = {
            "split": split,
            "temporal_streams": len(vv) if available else None,
            "frame_denominator": count["frames"] if available else None,
        }
        for key in ("valid", "dropout", "out_of_fov", "out_of_range"):
            obs_row[key] = count[key] if available else None
            obs_row[key + "_pct"] = (
                _pct(count[key], count["frames"]) if available else None
            )
        obs_row["other_invalid"] = (
            sum(
                v
                for k, v in count.items()
                if k not in ("frames", "valid", "dropout", "out_of_fov", "out_of_range")
            )
            if available
            else None
        )
        tables["08_observation_quality"].append(obs_row)
    for s in sources:
        base = {
            "source": s["source"],
            "split": s["split"],
            "map": s["map"],
            "family": s["family"],
        }
        settings = s.get("settings", {})
        schedule = settings.get("leader_speed_schedule_mps")
        for actor in ("leader", "ego"):
            for kind, values in (
                ("actual_horizontal", s.get("speed", {}).get(actor)),
                ("target_command", s.get("targets", {}).get(actor)),
            ):
                tables["03_speed_distribution"].append(
                    {
                        **base,
                        "actor": actor,
                        "kind": kind,
                        "frame_denominator": len(values)
                        if values is not None
                        else None,
                        **_stats(values),
                        **_bins(values, SPEED_BINS, "frames", "mps"),
                        "schedule_sha256": _identity(schedule)
                        if schedule is not None
                        else None,
                    }
                )
            behavior = s.get("behavior", {}).get(actor)
            n = sum(behavior.values()) if behavior else None
            tables["04_speed_behavior"].append(
                {
                    **base,
                    "actor": actor,
                    "declared_profile": settings.get("leader_speed_profile")
                    if actor == "leader"
                    else "route-gap scripted follower",
                    "leader_schedule_json": json.dumps(schedule),
                    "leader_schedule_sha256": _identity(schedule)
                    if schedule is not None
                    else None,
                    "frame_denominator": n,
                    **{
                        k + "_frames": behavior[k] if behavior else None
                        for k in (
                            "stopped",
                            "accelerating",
                            "decelerating",
                            "cruise",
                            "unknown",
                        )
                    },
                    "actual_stop_go_tag": bool(
                        behavior["stopped"] and behavior["stopped"] < n
                    )
                    if behavior
                    else None,
                }
            )
        distance = s.get("distance", {})
        row = {**base, "declared_initial_route_gap_m": settings.get("initial_gap_m")}
        for key, name in (("body", "body_clearance"), ("center", "center_gap")):
            values = distance.get(key)
            row.update(
                {
                    f"actual_{name}_frame_denominator": len(values) if values else None,
                    f"initial_actual_{name}_m": values[0] if values else None,
                    f"actual_{name}_min_m": min(values) if values else None,
                    f"actual_{name}_mean_m": float(np.mean(values)) if values else None,
                    f"actual_{name}_max_m": max(values) if values else None,
                    **_bins(values, DISTANCE_BINS, name + "_frames", "m"),
                }
            )
        tables["06_distance_distribution"].append(row)
    return tables


def _schedule_tags(targets):
    """Classify executed target commands; an initial standstill is not stop-go."""
    if not targets:
        return ["Unknown"]
    states = []
    for value in targets:
        state = value > 0.3
        if not states or states[-1] != state:
            states.append(state)
    if any(states[i : i + 3] == [True, False, True] for i in range(len(states) - 2)):
        return ["Stopgo"]
    changes = np.diff(targets)
    up, down = bool(np.any(changes > 1e-6)), bool(np.any(changes < -1e-6))
    return (["Acceleration"] if up else []) + (["Deceleration"] if down else []) or [
        "Constant"
    ]


def _range_groups(values, bins):
    for i, (lo, hi) in enumerate(bins):
        yield (
            f"[{lo},{hi}{']' if i == len(bins) - 1 else ')'}",
            [v for v in values if lo <= v < hi or (i == len(bins) - 1 and v == hi)],
        )
    yield "outside", [v for v in values if v < bins[0][0] or v > bins[-1][1]]
    yield "Total", values


def add_requested_summaries(
    report: dict, *, root: Path | None = None, geometry_release: Path | None = None
) -> dict:
    """Append eight requested aggregate tables using retained actual arrays.

    Existing detailed tables stay unchanged. Only small source manifests and an
    optional geometry release are reread when enriching an older inventory JSON.
    """
    sources, variants = report["sources"], report["variants"]
    failures, components, strata = [], {}, {}
    basis = "persistent family ID proxy; no geometric component release supplied"
    if geometry_release is not None:
        if root is None:
            raise ValueError("Explicit root required with geometry release")
        root = root.resolve()
        release_path = _path(root, geometry_release)
        release = _json(release_path)
        basis = "release.json geometric_components matched by route_sha256"
        report["geometry_release"] = {
            "path": str(release_path.relative_to(root)),
            "sha256": file_digest(release_path),
        }
        for row in release.get("geometric_components", []):
            route, family = row.get("route_sha256"), row.get("family_id")
            if (
                not route
                or not family
                or components.setdefault(route, family) != family
            ):
                failures.append(
                    "Invalid or conflicting geometric component route identity"
                )
        for key in ("roster", "alternatives"):
            descriptor = release.get(key)
            if not descriptor:
                continue
            path = _path(root, descriptor["path"])
            if file_digest(path) != descriptor.get("sha256"):
                failures.append(f"Geometry release {key} SHA256 mismatch")
                continue
            doc = _json(path)
            for rows in doc.values() if isinstance(doc, dict) else [doc]:
                if isinstance(rows, list):
                    for row in rows:
                        if isinstance(row, dict):
                            scenario = row.get(
                                "campaign_primary_stratum", row.get("primary_stratum")
                            )
                            if scenario:
                                strata[row.get("route_sha256", row.get("route_id"))] = (
                                    scenario
                                )
                                strata[row.get("route_id")] = scenario

    # Old reports retain source manifest locations but not route hashes.
    metadata = {}
    if root is not None:
        root = root.resolve()
        for attempt in report["tables"]["07_attempted_sources"]:
            try:
                manifest_path = _path(root, attempt["output"]) / "manifest.json"
                metadata[attempt["output"]] = _json(manifest_path)
            except (OSError, ValueError, KeyError) as exc:
                failures.append(f"Attempt metadata unavailable: {exc}")
    source_components = {}
    component_splits = {}
    for source in sources:
        if (
            source.get("route_sha256") is None
            and root is not None
            and source.get("manifest")
        ):
            m = _json(_path(root, source["manifest"]))
            source["route_sha256"] = m.get("route_sha256")
        family = (
            components.get(source.get("route_sha256"))
            if geometry_release is not None
            else source.get("family")
        )
        source_components[source["source"]] = family
        if family is None:
            failures.append(
                f"Missing geometric component for selected source {source['source']}"
            )
        elif component_splits.setdefault(family, source["split"]) != source["split"]:
            failures.append(f"Geometric component crosses splits: {family}")

    def family_count(rows):
        ids = [source_components[s["source"]] for s in rows]
        return len(set(ids)) if all(x is not None for x in ids) else None

    def sum_known(rows, key):
        return (
            sum(r[key] for r in rows)
            if all(r.get(key) is not None for r in rows)
            else None
        )

    def support_fields(rows, denominator_rows):
        frames = sum_known(rows, "raw_frames")
        denominator = sum_known(denominator_rows, "raw_frames")
        return {
            "duration_s": sum_known(rows, "duration_s"),
            "raw_frames": frames,
            "frame_pct": _pct(frames, denominator)
            if frames is not None and denominator is not None
            else None,
            "frame_pct_denominator": denominator,
        }

    def frame_duration(source, count, sample_count):
        duration = source.get("duration_s")
        if not count:
            return 0.0
        return (
            duration * count / sample_count
            if duration is not None and sample_count
            else None
        )

    def selected(split):
        return (
            sources if split == "Total" else [s for s in sources if s["split"] == split]
        )

    result = {
        name: []
        for name in (
            "01_overview",
            "02_scenario_distribution",
            "03_speed_ranges",
            "04_schedule_behavior",
            "05_map_distribution",
            "06_distance_ranges",
            "07_scenario_rejection",
            "08_sensor_quality",
        )
    }
    all_aug = sum(v["frames"] for v in variants)
    for split in (*SPLITS, "Total"):
        ss = selected(split)
        vv = [v for v in variants if split == "Total" or v["split"] == split]
        noisy_known = not ss or {v["source"] for v in vv} == {s["source"] for s in ss}
        result["01_overview"].append(
            {
                "split": split,
                "maps": ", ".join(sorted({str(s["map"]) for s in ss})),
                "map_count": len({s["map"] for s in ss}),
                "route_families": family_count(ss),
                "persistent_family_ids": len({s["family"] for s in ss}),
                "family_count_basis": basis,
                "physical_sources": len(ss),
                "physical_duration_s": sum_known(ss, "duration_s"),
                "raw_frames": sum_known(ss, "raw_frames"),
                "noise_variants_per_source_histogram": json.dumps(
                    dict(Counter(Counter(v["source"] for v in vv).values())),
                    sort_keys=True,
                )
                if noisy_known
                else None,
                "temporal_streams": len(vv) if noisy_known else None,
                "augmented_frames": sum(v["frames"] for v in vv)
                if noisy_known
                else None,
                "physical_pct": _pct(len(ss), len(sources)),
                "physical_pct_denominator": len(sources),
                "augmented_pct": _pct(sum(v["frames"] for v in vv), all_aug)
                if noisy_known
                else None,
                "augmented_pct_denominator": all_aug if noisy_known else None,
            }
        )
        for category in (
            "straight",
            "gentle_curve",
            "sharp_turn",
            "s_curve",
            "roundabout_uturn",
            "Unknown",
            "left",
            "right",
        ):
            category_sources = (
                [s for s in ss if (s.get("geometry") or "Unknown") == category]
                if category not in ("left", "right")
                else [s for s in ss if category in s.get("directions", [])]
            )
            count = len(category_sources)
            result["02_scenario_distribution"].append(
                {
                    "split": split,
                    "category": category,
                    "classification": "overlapping direction tag"
                    if category in ("left", "right")
                    else "exclusive scoring geometry",
                    "physical_sources": count,
                    "source_pct": _pct(count, len(ss)),
                    "source_pct_denominator": len(ss),
                    **support_fields(category_sources, ss),
                }
            )
        behavior_counts = Counter(
            tag
            for s in ss
            for tag in _schedule_tags(s.get("targets", {}).get("leader"))
        )
        for behavior in (
            "Constant",
            "Acceleration",
            "Deceleration",
            "Stopgo",
            "Unknown",
        ):
            behavior_sources = [
                s
                for s in ss
                if behavior in _schedule_tags(s.get("targets", {}).get("leader"))
            ]
            result["04_schedule_behavior"].append(
                {
                    "split": split,
                    "behavior": behavior,
                    "physical_sources": behavior_counts[behavior],
                    "source_pct": _pct(behavior_counts[behavior], len(ss)),
                    "source_pct_denominator": len(ss),
                    **support_fields(behavior_sources, ss),
                    "overlap_rule": "Stopgo exclusive priority; non-stop mixed ramps overlap Acceleration/Deceleration",
                }
            )
        for actor in ("leader", "ego"):
            for field, kind in (
                ("speed", "actual_horizontal"),
                ("targets", "target_command"),
            ):
                complete = all(s.get(field, {}).get(actor) is not None for s in ss)
                values = [v for s in ss for v in s.get(field, {}).get(actor, [])]
                for label, bucket in _range_groups(values, SPEED_BINS):
                    members = set(bucket)
                    source_count = sum(
                        any(v in members for v in s.get(field, {}).get(actor, []))
                        for s in ss
                    )
                    durations, executed_targets = [], []
                    targets_complete = complete
                    for s in ss:
                        samples = s.get(field, {}).get(actor) or []
                        targets = s.get("targets", {}).get(actor)
                        indices = [
                            i for i, value in enumerate(samples) if value in members
                        ]
                        durations.append(frame_duration(s, len(indices), len(samples)))
                        if targets is None or len(targets) != len(samples):
                            targets_complete = False
                        else:
                            executed_targets.extend(targets[i] for i in indices)
                    result["03_speed_ranges"].append(
                        {
                            "split": split,
                            "actor": actor,
                            "kind": kind,
                            "range_mps": label,
                            "physical_sources_with_frames": source_count
                            if complete
                            else None,
                            "frame_count": len(bucket) if complete else None,
                            "duration_s": sum(durations)
                            if complete and all(d is not None for d in durations)
                            else None,
                            "frame_pct": _pct(len(bucket), len(values))
                            if complete
                            else None,
                            "frame_pct_denominator": len(values) if complete else None,
                            **_stats(bucket if complete else None),
                            "executed_target_frame_count": len(executed_targets)
                            if targets_complete
                            else None,
                            **{
                                "executed_target_" + key: value
                                for key, value in _stats(
                                    executed_targets if targets_complete else None
                                ).items()
                            },
                        }
                    )
        for map_id in sorted({s["map"] for s in ss}):
            ms = [s for s in ss if s["map"] == map_id]
            result["05_map_distribution"].append(
                {
                    "split": split,
                    "map": map_id,
                    "physical_sources": len(ms),
                    "route_families": family_count(ms),
                    "persistent_family_ids": len({s["family"] for s in ms}),
                    "family_count_basis": basis,
                    "physical_duration_s": sum_known(ms, "duration_s"),
                    "raw_frames": sum_known(ms, "raw_frames"),
                    "source_pct": _pct(len(ms), len(ss)),
                    "source_pct_denominator": len(ss),
                }
            )
        for kind in (
            "declared_initial_route_gap",
            "initial_actual_center_gap",
            "actual_center_frames",
        ):
            arrays = []
            for s in ss:
                if kind == "declared_initial_route_gap":
                    value = s.get("settings", {}).get("initial_gap_m")
                    arrays.append([value] if value is not None else None)
                else:
                    value = s.get("distance", {}).get("center")
                    arrays.append(
                        value
                        if kind == "actual_center_frames"
                        else value[:1]
                        if value
                        else None
                    )
            complete = all(a is not None for a in arrays)
            values = [v for a in arrays if a is not None for v in a]
            for label, bucket in _range_groups(values, DISTANCE_BINS):
                members = set(bucket)
                count = sum(
                    any(v in members for v in a) for a in arrays if a is not None
                )
                range_sources = [
                    s
                    for s, a in zip(ss, arrays, strict=True)
                    if a is not None and any(v in members for v in a)
                ]
                if kind == "actual_center_frames":
                    durations = [
                        frame_duration(s, sum(v in members for v in a), len(a))
                        for s, a in zip(ss, arrays, strict=True)
                        if a is not None
                    ]
                    duration = (
                        sum(durations)
                        if complete and all(d is not None for d in durations)
                        else None
                    )
                    raw_frames = len(bucket) if complete else None
                else:
                    duration = (
                        sum_known(range_sources, "duration_s") if complete else None
                    )
                    raw_frames = (
                        sum_known(range_sources, "raw_frames") if complete else None
                    )
                result["06_distance_ranges"].append(
                    {
                        "split": split,
                        "kind": kind,
                        "range_m": label,
                        "physical_sources": count if complete else None,
                        "duration_s": duration,
                        "raw_frames": raw_frames,
                        "frame_count": len(bucket)
                        if kind == "actual_center_frames" and complete
                        else None,
                        "percentage": _pct(len(bucket), len(values))
                        if complete
                        else None,
                        "percentage_denominator": len(values) if complete else None,
                        "percentage_unit": "actual center-gap frames"
                        if kind == "actual_center_frames"
                        else "physical sources",
                    }
                )
    grouped = defaultdict(list)
    for attempt in report["tables"]["07_attempted_sources"]:
        m = metadata.get(attempt["output"], {})
        route = m.get("route_sha256")
        scenario = strata.get(
            route,
            strata.get(
                m.get("route_id"),
                attempt.get(
                    "planned_scenario",
                    m.get("quality", {})
                    .get("scoring_geometry", {})
                    .get("expected_class", "Unknown"),
                ),
            ),
        )
        grouped[scenario].append(attempt)
    for scenario, attempts in [
        *sorted(grouped.items()),
        ("Total", report["tables"]["07_attempted_sources"]),
    ]:
        rejected = [a for a in attempts if not a["accepted"]]
        reasons = Counter(
            reason.strip()
            for a in rejected
            for reason in a["reasons"].split(";")
            if reason.strip()
        )
        result["07_scenario_rejection"].append(
            {
                "planned_scenario": scenario,
                "attempted": len(attempts),
                "accepted": len(attempts) - len(rejected),
                "rejected": len(rejected),
                "rejection_rate_pct": _pct(len(rejected), len(attempts)),
                "acceptance_rate_pct": 100.0 - _pct(len(rejected), len(attempts))
                if attempts
                else None,
                "rejection_rate_denominator": len(attempts),
                "origin_FAIL_attempts": sum(
                    a["origin_batch_status"] == "FAIL" for a in attempts
                ),
                "rejection_reasons": json.dumps(dict(reasons), sort_keys=True),
            }
        )
    original = report["tables"]["08_observation_quality"]
    for split in (*SPLITS, "Total"):
        rows = (
            original
            if split == "Total"
            else [r for r in original if r["split"] == split]
        )
        total = sum_known(rows, "frame_denominator")
        row = {
            "split": split,
            "temporal_streams": sum_known(rows, "temporal_streams"),
            "frame_denominator": total,
        }
        for key in ("valid", "dropout", "out_of_fov", "out_of_range", "other_invalid"):
            count = sum_known(rows, key)
            row[key] = count
            row[key + "_pct"] = (
                _pct(count, total) if count is not None and total is not None else None
            )
        result["08_sensor_quality"].append(row)
    report["requested_summary_tables"] = result
    report["scenario_distribution_wide"] = []
    for category in dict.fromkeys(
        r["category"] for r in result["02_scenario_distribution"]
    ):
        row = {"category": category}
        for split, prefix in (
            ("train", "Train"),
            ("validation", "Val"),
            ("test", "Test"),
            ("Total", "Total"),
        ):
            source = next(
                r
                for r in result["02_scenario_distribution"]
                if r["split"] == split and r["category"] == category
            )
            row.update(
                {
                    "classification": source["classification"],
                    prefix + "Sources": source["physical_sources"],
                    prefix + "DurationS": source["duration_s"],
                    prefix + "RawFrames": source["raw_frames"],
                    prefix + "FramePct": source["frame_pct"],
                }
            )
        report["scenario_distribution_wide"].append(row)
    report["requested_summary_qa"] = {
        "status": "FAIL" if failures else "PASS",
        "failures": failures,
    }
    report["requested_summary_definitions"] = {
        "families": basis
        + "; persistent family IDs remain unchanged. Total family counts use union, not sum across maps/splits.",
        "speed": "Per-frame horizontal actual and executed target arrays are pooled before statistics, never averages of per-source percentiles. Speed bins use m/s; final interval includes upper endpoint. Missing arrays produce unknown, sealed empty test produces zero counts and unknown speed statistics.",
        "behavior": "Classified from actually executed leader target commands. Constant has no change >1e-6m/s. Stopgo requires moving (>0.3m/s) -> stopped (<=0.3) -> moving and has exclusive priority. Startup standstill alone is not Stopgo. Non-stop schedules with both upward/downward changes overlap Acceleration/Deceleration; source percentages may sum above 100%. Instantaneous physical acceleration remains in the original detailed table.",
        "distance": "Initial route-gap and initial actual center-gap percentages count physical sources. Actual center-gap range percentages count all actual raw frames, independent of noisy variants. Signed body clearance remains in detailed table 6.",
        "scenario": "Five actual scoring geometry classes are exclusive. Left/right are explicitly overlapping direction tags. Rejection groups use released campaign primary stratum when available, otherwise archived expected geometry; unknown remains explicit.",
        "total": "Overview and sensor tables include Total. Map rows at split=Total aggregate maps. Speed and distance range=Total pool that split; split=Total pools the complete selected dataset. All percentages carry explicit denominators.",
        "duration_and_frames": "Scenario/behavior duration and raw frames sum included physical sources; overlapping tags may overlap duration and frame percentages. Initial-gap ranges sum whole included sources. Speed and actual-center frame bins allocate each source's recorded exposure-support duration in proportion to matching frames, consistent with validated uniform 20Hz sampling; settling and noise replicas are excluded. Speed executed_target_* statistics pool target commands at exactly the same frame indices as that row's actual/target range, never all targets or averages of percentiles.",
    }
    return report


def write_inventory(report: dict, output: Path) -> None:
    """Create eight CSVs, eight standalone plots, Markdown and exact JSON."""
    import matplotlib

    matplotlib.use("Agg")

    output.mkdir(parents=True, exist_ok=False)
    (output / "inventory.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    md = [
        f"# Dataset inventory ({report['scope']})",
        "",
        f"Archive QA: {report['qa']['status']}. This report does not authorize formal training.",
        "",
    ]
    for key, value in report["definitions"].items():
        md.append(f"- {key}: {value}")
    md.extend(["", f"QA failures: {len(report['qa']['failures'])}", ""])
    for failure in report["qa"]["failures"]:
        md.append(f"- {failure['check']}: {failure['source']}: {failure['message']}")
    for name, rows in report["tables"].items():
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output / (name + ".csv")).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                {k: "unknown" if v is None else v for k, v in row.items()}
                for row in rows
            )
        md.extend(
            [
                "",
                "## " + name.replace("_", " "),
                "",
                f"Exact values: [{name}.csv]({name}.csv).",
                "",
            ]
        )
        if rows:

            def cell(value):
                return (
                    ("unknown" if value is None else str(value))
                    .replace("|", "\\|")
                    .replace("\n", " ")
                )

            md.extend(
                [
                    "| " + " | ".join(fields) + " |",
                    "| " + " | ".join("---" for _ in fields) + " |",
                ]
            )
            md.extend(
                "| " + " | ".join(cell(row.get(k)) for k in fields) + " |"
                for row in rows
            )
        _plot(report, name, rows, output)
        md.extend(["", f"![{name}]({name}.png)"])
    (output / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    _write_requested(report, output)


def _write_requested(report, output):
    import matplotlib.pyplot as plt

    md = [
        f"# Dataset inventory summary ({report['scope']})",
        "",
        f"Archive QA: {report['qa']['status']}. Summary QA: {report['requested_summary_qa']['status']}. This report does not authorize formal training.",
        "",
    ]
    if report.get("derived_from"):
        source = report["derived_from"]
        md.extend(
            [
                f"Derived from frozen inventory `{source['path']}`, SHA256 `{source['sha256']}`. The source file is unchanged.",
                "",
            ]
        )
    wide = report["scenario_distribution_wide"]
    wide_name = "summary-02_scenario_distribution-wide.csv"
    with (output / wide_name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(wide[0]))
        writer.writeheader()
        writer.writerows(
            {k: "unknown" if v is None else v for k, v in row.items()} for row in wide
        )
    md.extend(
        [f"Merged train/validation/test scenario view: [{wide_name}]({wide_name}).", ""]
    )
    md.extend(
        f"- {key}: {value}"
        for key, value in report["requested_summary_definitions"].items()
    )
    md.extend(
        f"- Summary QA failure: {message}"
        for message in report["requested_summary_qa"]["failures"]
    )
    for name, rows in report["requested_summary_tables"].items():
        filename = "summary-" + name
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output / (filename + ".csv")).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                {k: "unknown" if v is None else v for k, v in row.items()}
                for row in rows
            )
        md.extend(
            [
                "",
                "## " + name.replace("_", " "),
                "",
                f"[{filename}.csv]({filename}.csv)",
                "",
            ]
        )
        if rows:
            md.extend(
                [
                    "| " + " | ".join(fields) + " |",
                    "| " + " | ".join("---" for _ in fields) + " |",
                ]
            )
            for row in rows:
                values = [
                    ("unknown" if row.get(k) is None else str(row[k]))
                    .replace("|", "\\|")
                    .replace("\n", " ")
                    for k in fields
                ]
                md.append("| " + " | ".join(values) + " |")
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        if name.startswith("01"):
            view = [r for r in rows if r["split"] != "Total"]
            labels, values = (
                [r["split"] for r in view],
                [r["physical_sources"] for r in view],
            )
            ylabel = "Independent physical sources"
        elif name.startswith("02"):
            view = [r for r in rows if r["split"] == "Total"]
            labels, values = (
                [r["category"] for r in view],
                [r["physical_sources"] for r in view],
            )
            ylabel = "Physical sources (left/right tags overlap)"
        elif name.startswith("03"):
            view = [
                r
                for r in rows
                if r["split"] == "Total"
                and r["actor"] == "leader"
                and r["range_mps"] != "Total"
            ]
            actual = [r for r in view if r["kind"] == "actual_horizontal"]
            target = [r for r in view if r["kind"] == "target_command"]
            labels = [r["range_mps"] for r in actual]
            positions = np.arange(len(labels))
            ax.bar(
                positions - 0.2,
                [r["frame_count"] or 0 for r in actual],
                width=0.4,
                label="actual horizontal",
            )
            ax.bar(
                positions + 0.2,
                [r["frame_count"] or 0 for r in target],
                width=0.4,
                label="executed target",
            )
            ax.set_xticks(positions, labels)
            ax.legend()
            values, ylabel = [], "Leader physical frames by speed range (m/s)"
        elif name.startswith("04"):
            view = [r for r in rows if r["split"] == "Total"]
            labels, values = (
                [r["behavior"] for r in view],
                [r["physical_sources"] for r in view],
            )
            ylabel = "Executed target schedule sources (mixed ramps overlap)"
        elif name.startswith("05"):
            view = [r for r in rows if r["split"] == "Total"]
            labels, values = (
                [r["map"] for r in view],
                [r["physical_sources"] for r in view],
            )
            ylabel = "Physical sources by map"
        elif name.startswith("06"):
            view = [
                r
                for r in rows
                if r["split"] == "Total"
                and r["kind"] == "actual_center_frames"
                and r["range_m"] != "Total"
            ]
            labels, values = (
                [r["range_m"] for r in view],
                [r["percentage"] for r in view],
            )
            ylabel = "Actual center-gap raw frames (%)"
        elif name.startswith("07"):
            view = [r for r in rows if r["planned_scenario"] != "Total"]
            labels = [r["planned_scenario"] for r in view]
            ax.bar(labels, [r["accepted"] for r in view], label="accepted")
            ax.bar(
                labels,
                [r["rejected"] for r in view],
                bottom=[r["accepted"] for r in view],
                label="rejected",
            )
            ax.legend()
            values, ylabel = [], "Physical attempts by planned scenario"
        else:
            view = [r for r in rows if r["split"] != "Total"]
            labels = [r["split"] for r in view]
            bottom = np.zeros(len(view))
            for key in (
                "valid",
                "dropout",
                "out_of_fov",
                "out_of_range",
                "other_invalid",
            ):
                vals = np.array([r[key] or 0 for r in view])
                ax.bar(labels, vals, bottom=bottom, label=key)
                bottom = bottom + vals
            ax.legend()
            values, ylabel = [], "Final noisy observation rows"
        if values:
            known = [
                (label, value)
                for label, value in zip(labels, values, strict=True)
                if value is not None
            ]
            ax.bar([x[0] for x in known], [x[1] for x in known])
        ax.set_title(name.replace("_", " ") + f" [{report['scope']}]")
        ax.set_ylabel(
            ylabel + "; missing evidence omitted"
            if any(v is None for v in values)
            else ylabel
        )
        ax.tick_params(axis="x", labelrotation=30)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(output / (filename + ".png"), dpi=180)
        plt.close(fig)
        md.extend(["", f"![{name}]({filename}.png)"])
    (output / "dataset-inventory-report.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )


def _plot(report, name, rows, output):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    if name.startswith("01"):
        labels, values = (
            [r["split"] for r in rows],
            [r["physical_sources"] for r in rows],
        )
        ylabel = "Independent physical sources"
    elif name.startswith("02"):
        labels, values = (
            [r["split"] + ":" + r["tag"] for r in rows],
            [r["physical_sources"] for r in rows],
        )
        ylabel = "Physical sources (direction tags overlap)"
    elif name.startswith("03"):
        filtered = [r for r in rows if r["kind"] == "actual_horizontal"]
        labels, values = (
            [r["source"][:7] + ":" + r["actor"] for r in filtered],
            [r["mean_mps"] for r in filtered],
        )
        ylabel = "Mean actual horizontal speed (m/s)"
    elif name.startswith("04"):
        labels = [r["source"][:7] + ":" + r["actor"] for r in rows]
        bottom = np.zeros(len(rows))
        for behavior in (
            "stopped",
            "accelerating",
            "decelerating",
            "cruise",
            "unknown",
        ):
            vals = np.array(
                [
                    r[behavior + "_frames"]
                    if r[behavior + "_frames"] is not None
                    else 0
                    for r in rows
                ]
            )
            ax.bar(labels, vals, bottom=bottom, label=behavior)
            bottom += vals
        ax.legend()
        values, ylabel = [], "Actual frames (unknown evidence omitted)"
    elif name.startswith("05"):
        labels, values = (
            [r["split"] + ":" + r["family"][-6:] for r in rows],
            [r["physical_sources"] for r in rows],
        )
        ylabel = "Physical sources by map/family/split"
    elif name.startswith("06"):
        labels, values = (
            [r["source"][:7] for r in rows],
            [r["actual_body_clearance_min_m"] for r in rows],
        )
        ylabel = "Minimum signed body clearance (m)"
    elif name.startswith("07"):
        counts = Counter((r["origin_batch_status"], r["accepted"]) for r in rows)
        labels, values = (
            [f"batch {k[0]} / {'selected' if k[1] else 'rejected'}" for k in counts],
            list(counts.values()),
        )
        ylabel = "Attempted physical sources"
    else:
        labels = [r["split"] for r in rows]
        bottom = np.zeros(len(rows))
        for category in (
            "valid",
            "dropout",
            "out_of_fov",
            "out_of_range",
            "other_invalid",
        ):
            vals = np.array(
                [r[category] if r[category] is not None else 0 for r in rows]
            )
            ax.bar(labels, vals, bottom=bottom, label=category)
            bottom += vals
        ax.legend()
        values, ylabel = [], "Final noisy rows (unknown evidence omitted)"
    if values:
        known = [
            (label, value)
            for label, value in zip(labels, values, strict=True)
            if value is not None
        ]
        ax.bar([x[0] for x in known], [x[1] for x in known])
    ax.set_ylabel(ylabel)
    ax.set_title(
        name.replace("_", " ") + f" [{report['scope']}; QA {report['qa']['status']}]"
    )
    ax.tick_params(axis="x", labelrotation=35)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / (name + ".png"), dpi=180)
    plt.close(fig)
