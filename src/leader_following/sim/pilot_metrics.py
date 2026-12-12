"""Derive pilot diagnostics from an archived RGB following episode."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from leader_following.config import file_digest, load_benchmark
from leader_following.sim.route_projection import RouteProjection


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def _bumper_gaps(rows, config, manifest):
    if not rows:
        return []
    truth = [row["observer"] for row in rows]
    ego = np.asarray([row["follower_position"][:2] for row in truth])
    lead = np.asarray([row["leader_position"][:2] for row in truth])
    yaw = np.asarray([row["follower_heading_rad"] for row in truth])
    lead_yaw = np.asarray([row["leader_heading_rad"] for row in truth])
    forward = np.column_stack([np.cos(lead_yaw), np.sin(lead_yaw)])
    vehicle = config["vehicle"]
    bbox_half_length = (
        vehicle["ego_front_offset_m"]
        if "ego_front_offset_m" in vehicle
        else vehicle["lead_box_extents_xyz_m"][0]
    )
    leader_rear_offset = manifest.get(
        "leader_rear_offset_m", vehicle.get("leader_rear_offset_m", bbox_half_length)
    )
    return (
        np.sum((lead - ego) * forward, axis=1)
        - leader_rear_offset
        - bbox_half_length * np.cos(lead_yaw - yaw)
    ).tolist()


def _scoring_rows(rows):
    """Phase-less legacy archives remain fully scored."""
    return [row for row in rows if row.get("phase", "scoring") == "scoring"]


def _route_metrics(route, ego, *, pre_roll_ego=()):
    projection = RouteProjection(route)
    offsets, stations = [], []
    previous_position = None
    for position in pre_roll_ego:
        advance = 5.0 if previous_position is None else float(np.linalg.norm(position - previous_position)) + 2.0
        projection.distance(position, maximum_advance_m=advance)
        previous_position = position
    for position in ego:
        advance = None if previous_position is None else float(np.linalg.norm(position - previous_position)) + 2.0
        offsets.append(projection.distance(position, maximum_advance_m=advance))
        stations.append(projection.previous)
        previous_position = position
    progress = stations[-1] - stations[0] if stations else 0.0
    travel = float(np.linalg.norm(np.diff(ego, axis=0), axis=1).sum()) if len(ego) > 1 else 0.0
    return offsets, progress, travel


def signed_body_clearance(first, second):
    """Signed planar separation between archived (x, y, yaw, half-x, half-y) bodies."""

    def rectangle(box):
        x, y, yaw, half_x, half_y = box
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        side = np.array([-fwd[1], fwd[0]])
        offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        vertices = np.array([x, y]) + offsets @ np.array([fwd * half_x, side * half_y])
        return vertices, np.array([fwd, side])

    a, axes_a = rectangle(first)
    b, axes_b = rectangle(second)
    axes = np.vstack((axes_a, axes_b))
    pa, pb = a @ axes.T, b @ axes.T
    separation = np.maximum(
        pb.min(axis=0) - pa.max(axis=0), pa.min(axis=0) - pb.max(axis=0)
    )
    if separation.max() <= 1e-10:
        return min(0.0, float(separation.max()))

    def vertex_edge_distance(vertices, polygon):
        edges = np.roll(polygon, -1, axis=0) - polygon
        offsets = vertices[:, None] - polygon
        fraction = np.clip(
            np.sum(offsets * edges, axis=2) / np.sum(edges**2, axis=1), 0, 1
        )
        return np.linalg.norm(offsets - fraction[..., None] * edges, axis=2).min()

    return float(min(vertex_edge_distance(a, b), vertex_edge_distance(b, a)))


def _true_path_errors(ego, lead):
    """Match only to leader path already travelled, in forward progress order."""
    travel = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(lead, axis=0), axis=1))]
    intervals = np.flatnonzero(np.diff(travel) > 0.02)
    if not len(intervals):
        return []
    first = intervals[0]
    direction = lead[first + 1] - lead[first]
    progress = 0.0
    errors = []
    for i, point in enumerate(ego):
        if (point - lead[first]) @ direction < 0 and progress == 0.0:
            continue
        available = intervals[(intervals < i) & (travel[intervals + 1] >= progress)]
        if not len(available):
            continue
        plausible = available[travel[available] <= progress + 8.0]
        if not len(plausible):
            continue
        delta = lead[plausible + 1] - lead[plausible]
        normalized = delta / np.linalg.norm(delta, axis=1)[:, None]
        length = travel[plausible + 1] - travel[plausible]
        along = np.sum((point - lead[plausible]) * normalized, axis=1)
        along = np.clip(along, np.maximum(progress - travel[plausible], 0.0), length)
        error = np.linalg.norm(
            point - (lead[plausible] + normalized * along[:, None]), axis=1
        )
        best = int(np.argmin(error))
        progress = max(progress, travel[plausible[best]] + along[best])
        errors.append(float(error[best]))
    return errors


def pilot_metrics(episode: Path) -> dict:
    config = load_benchmark(episode / "config.toml")
    traces = episode / "snapshots.jsonl"
    manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
    with traces.open(encoding="utf-8") as file:
        archive_rows = [json.loads(line)["snapshot"] for line in file if line.strip()]
    scoring_rows = _scoring_rows(archive_rows)
    expected_scoring_frames = int(
        manifest.get(
            "expected_scoring_frames", manifest.get("scoring_frames", len(scoring_rows))
        )
    )
    scoring_duration = float(expected_scoring_frames * config["controller"]["period_s"])
    if not scoring_rows:
        return {
            "frames": 0,
            "total_archive_frames": len(archive_rows),
            "scoring_frames": 0,
            "scoring_duration_s": 0.0,
            "expected_scoring_duration_s": scoring_duration,
            "scoring_coverage": 0.0,
            "fixed_horizon_completed": False,
            "route_progress_m": 0.0,
            "bumper_gap_m": _bumper_gaps(archive_rows, config, manifest),
            "outcome": manifest["outcome"],
            "snapshots_sha256": file_digest(traces),
        }
    rows = scoring_rows
    all_rows = archive_rows
    observations = [row["observation"] for row in rows]
    truth = [row["observer"] for row in rows]
    times = np.asarray([row["timestamp"] for row in observations])
    archive_times = np.asarray([row["observation"]["timestamp"] for row in all_rows])
    archive_frames = np.asarray([row["observation"]["frame"] for row in all_rows])
    if np.any(np.diff(archive_times) <= 0.0) or np.any(
        np.diff(archive_frames) != manifest.get("capture_frame_stride", 1)
    ):
        raise ValueError("Pilot archive has a time reversal or frame gap")
    ego = np.asarray([row["follower_position"][:2] for row in truth])
    lead = np.asarray([row["leader_position"][:2] for row in truth])
    speed = np.asarray([row["follower_speed_mps"] for row in observations])
    lead_speed = np.asarray([row["leader_speed_mps"] for row in truth])
    yaw = np.asarray([row["follower_heading_rad"] for row in truth])
    lead_yaw = np.asarray([row["leader_heading_rad"] for row in truth])
    gap = np.asarray(_bumper_gaps(rows, config, manifest))
    spacing = config["spacing"]
    nominal = np.maximum(
        lead_speed * spacing["headway_seconds"], spacing["minimum_bumper_gap_m"]
    )
    local = lead - ego
    truth_ego = np.column_stack(
        [
            np.cos(yaw) * local[:, 0] + np.sin(yaw) * local[:, 1],
            np.sin(yaw) * local[:, 0] - np.cos(yaw) * local[:, 1],
        ]
    )
    pose_idx = [i for i, row in enumerate(rows) if row.get("lead_pose") is not None]
    estimates = np.asarray([rows[i]["lead_pose"][:2] for i in pose_idx])
    pose_errors = (
        np.linalg.norm(estimates - truth_ego[pose_idx], axis=1) if pose_idx else []
    )
    path_errors = _true_path_errors(ego, lead)
    warmup_ego = np.asarray([
        row["observer"]["follower_position"][:2]
        for row in archive_rows if row.get("phase") == "pre_roll"
    ])
    road_offset, route_progress, travelled_distance = _route_metrics(
        rows[0]["bev"]["route"], ego, pre_roll_ego=warmup_ego
    )
    controller = [row["controller"] for row in rows]
    diagnostics = [row.get("diagnostics", {}) for row in controller]
    bodies = [row.get("body_rectangles") for row in truth]
    physical_clearance = [
        signed_body_clearance(body["ego"], body["leader"]) if body else None
        for body in bodies
    ]
    valid_clearance = [value for value in physical_clearance if value is not None]
    physical = [row.get("physical") for row in truth]
    ground_samples = [
        actor.get("ground", {}).get("height_m")
        for frame in physical
        if frame
        for actor in (frame.get("ego"), frame.get("leader"))
        if actor
    ]
    body_bottom_clearance = [
        actor["body_bottom_z_m"] - actor["ground"]["height_m"]
        for frame in physical
        if frame
        for actor in (frame.get("ego"), frame.get("leader"))
        if actor
        and actor.get("body_bottom_z_m") is not None
        and actor.get("ground", {}).get("height_m") is not None
    ]
    aligned = (np.cos(lead_yaw - yaw) >= np.cos(np.pi / 6)) & (gap >= 0)

    def diagnostic_values(name):
        return [row[name] for row in diagnostics if row.get(name) is not None]

    steering = np.asarray([row["steering_request_rad"] for row in controller])
    acceleration = np.asarray(
        [row["follower_acceleration_mps2"] for row in observations]
    )
    latency = [row["controller"]["total_seconds"] * 1000 for row in rows]
    return {
        "scope": manifest.get("scope", "provisional qualification pilot"),
        "outcome": manifest["outcome"],
        "collisions": manifest["collisions"],
        "frames": len(rows),
        "total_archive_frames": len(all_rows),
        "scoring_frames": len(rows),
        "scoring_duration_s": len(rows) * config["controller"]["period_s"],
        "duration_s": len(rows) * config["controller"]["period_s"],
        "expected_scoring_duration_s": scoring_duration,
        "scoring_coverage": len(rows) / expected_scoring_frames
        if expected_scoring_frames
        else 0.0,
        "fixed_horizon_completed": len(rows) == expected_scoring_frames
        and manifest["outcome"] == "horizon_reached",
        "route_progress_m": route_progress,
        "route_progress_metric": "nondecreasing projected route station from first scoring sample",
        "travelled_distance_m": travelled_distance,
        "snapshots_sha256": file_digest(traces),
        "controller_status_histogram": dict(
            Counter(row["controller"]["status"] for row in rows)
        ),
        "pose_valid_frames": len(pose_idx),
        "pose_position_rmse_m": _rms(pose_errors),
        "true_path_matched_frames": len(path_errors),
        "true_leader_path_rmse_m": _rms(path_errors),
        "route_offset_rmse_m": _rms(
            [distance for distance in road_offset if distance is not None]
        ),
        "fallback_frames": sum(
            row.get("used_fallback", row["status"] not in ("baseline", "solved"))
            for row in controller
        ),
        "minimum_nominal_bumper_gap_m": min(
            diagnostic_values("nominal_bumper_gap_m"), default=None
        ),
        "minimum_controller_predicted_clearance_m": min(
            diagnostic_values("predicted_minimum_clearance_m"), default=None
        ),
        "maximum_controller_clearance_slack_m": max(
            diagnostic_values("maximum_clearance_slack_m"), default=None
        ),
        "lead_estimate_confidence_mean": (
            float(np.mean(confidence))
            if (confidence := diagnostic_values("lead_estimate_confidence"))
            else None
        ),
        "projected_gap_rmse_m": _rms(gap - nominal),
        "minimum_projected_gap_m": float(gap.min()),
        "projected_gap_aligned_frames": int(np.count_nonzero(aligned)),
        "minimum_aligned_projected_gap_m": float(gap[aligned].min())
        if aligned.any()
        else None,
        "physical_clearance_valid_frames": len(valid_clearance),
        "ground_valid_actor_samples": sum(v is not None for v in ground_samples),
        "ground_total_actor_samples": len(ground_samples),
        "minimum_body_bottom_above_road_m": min(body_bottom_clearance, default=None),
        "maximum_body_bottom_above_road_m": max(body_bottom_clearance, default=None),
        "minimum_physical_clearance_m": (
            min(valid_clearance) if len(valid_clearance) == len(rows) else None
        ),
        "relative_speed_rmse_mps": _rms(lead_speed - speed),
        "measured_jerk_rms_mps3": _rms(np.diff(acceleration) / np.diff(times)),
        "steering_rate_rms_radps": _rms(np.diff(steering) / np.diff(times)),
        "computation_latency_p95_ms": float(np.percentile(latency, 95)),
        "bumper_gap_m": _bumper_gaps(all_rows, config, manifest),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    metrics = pilot_metrics(args.episode)
    (args.episode / "evaluation.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in metrics.items() if k != "bumper_gap_m"}, indent=2)
    )


if __name__ == "__main__":
    main()
