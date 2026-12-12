"""Two-pass streaming offline data loader for recorded experiment datasets.

Pass 1 scans ``snapshots.jsonl`` line-by-line to extract lightweight scalar
telemetry, trajectories, and byte offsets while discarding raw base64 RGB
payloads. Pass 2 seeks by byte offset (or reads ``third_person/<frame>.jpg``)
on demand so multi-episode rendering runs in O(1) image memory.
"""

from __future__ import annotations

import base64
from itertools import combinations
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import tomli
from typing import Any

import cv2
import numpy as np

from leader_following.sim.route_projection import RouteProjection
from leader_following.sim.pilot_metrics import signed_body_clearance
from leader_following.visualization.methods import (
    ALL_METHODS,
    is_round3_group,
    is_round5_group,
    method_label_for_manifest,
)
from leader_following.visualization.transforms import world_to_ego_planar
from leader_following.visualization.camera_clipping import front_bumper_x
from leader_following.visualization.trajectory_ribbon import recorded_control_geometry
from leader_following.visualization.path_evaluation import LeaderHistoryProjection


METHOD_SUBTITLES = {
    "baseline": "Nestlinger history with virtual object measurements",
    "classical_rts": "Model-based fixed-lag classical RTS historical refinement",
    "rtsnet_history": "Online fixed-lag RTSNet historical refinement",
    "raw_ltv_mpc": "Raw compensated history with unified LTV-MPC",
    "classical_rts_ltv_mpc": "Model-based fixed-lag classical RTS with unified LTV-MPC",
    "rtsnet_ltv_mpc": "Online fixed-lag RTSNet history with unified LTV-MPC",
    "proposed_method": "Intention-aware trajectory prediction + MPC",
}


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fov_degrees: float
    camera_height_m: float
    camera_forward_m: float


@dataclass(frozen=True)
class FrameRecord:
    index: int
    frame: int
    timestamp: float
    elapsed_s: float
    byte_offset: int
    byte_length: int
    third_person_path: Path | None

    # Ground truth observer
    ego_xy: tuple[float, float]
    ego_yaw_cw_rad: float
    lead_xy: tuple[float, float]
    lead_yaw_cw_rad: float
    ego_speed_mps: float
    lead_speed_mps: float
    center_distance_m: float
    bumper_gap_m: float | None
    cross_track_error_m: float | None

    # Controller & estimator outputs
    controller_status: str
    controller_mode: str | None
    used_fallback: bool
    deadline_missed: bool
    solve_ms: float
    total_ms: float
    accel_cmd_mps2: float
    steer_cmd_rad: float
    accel_meas_mps2: float | None
    accel_is_derived: bool
    lead_pose_ego: tuple[float, float, float | None] | None
    lead_pos_error_m: float | None
    lead_confidence: float | None
    lane_confidence: float | None
    diagnostics: dict[str, float]

    # Method-specific geometric layers
    breadcrumb_ego_xy: tuple[tuple[float, float], ...]
    lookahead_ego_xy: tuple[float, float] | None
    roi_box_xyxy: tuple[float, float, float, float] | None
    predicted_lane_world: tuple[tuple[float, float], ...]
    lead_forecast_ego: tuple[tuple[float, float, float, float], ...]
    lead_uncertainty_ego: tuple[tuple[float, float], ...]
    predicted_horizon_ego_xy: tuple[tuple[float, float], ...]

    # World tracks (for BEV history)
    ego_track_world: tuple[tuple[float, float], ...]
    lead_track_world: tuple[tuple[float, float], ...]
    route_world: tuple[tuple[float, float], ...]
    road_left_world: tuple[tuple[float, float], ...]
    road_right_world: tuple[tuple[float, float], ...]
    tracker_confidence: float | None = None
    nominal_bumper_gap_m: float | None = None
    predicted_minimum_clearance_m: float | None = None
    maximum_clearance_slack_m: float | None = None
    planned_commands: tuple[tuple[float, float], ...] = ()
    detection_box_xyxy: tuple[float, float, float, float] | None = None
    history_source: str | None = None
    nominal_history_lag_s: float | None = None
    effective_history_lag_s: float | None = None
    observed_body_clearance_m: float | None = None
    vehicle_width_m: float | None = None
    vehicle_length_m: float | None = None
    lead_vehicle_width_m: float | None = None
    lead_vehicle_length_m: float | None = None
    raw_observations_ego_xy: tuple[tuple[float,float], ...] = ()
    has_observer_geometry: bool = False
    source_phase: str | None = None
    round1_bindings: bool = False
    association_ego_xy: tuple[float, float] | None = None
    committed_history_ego_xy: tuple[tuple[float, float], ...] = ()
    mutable_history_ego_xy: tuple | None = None
    refined_history_ego_xy: tuple | None = None
    estimated_leader_speed_mps: float | None = None
    applied_steer: float | None = None
    applied_throttle: float | None = None
    applied_brake: float | None = None
    fallback_reason: str | None = None
    controller_neural_coverage: float | None = None
    object_fov_degrees: float | None = None
    object_sensor_xy: tuple[float, float] | None = None
    object_sensor_yaw_rad: float | None = None
    supported_reference_ego_xy: tuple[tuple[float, float], ...] = ()
    extrapolated_reference_ego_xy: tuple = ()
    controller_preview_lateral_error_m: float | None = None
    controller_following_gap_m: float | None = None
    leader_path_tracking_error_m: float | None = None
    sensor_visible: bool | None = None
    collision_count: int | None = None
    front_bumper_ego_x_m: float | None = None
    ego_plan_ego_xy: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class LoadedEpisode:
    method: str
    method_label: str
    method_subtitle: str
    group: str
    map_name: str
    weather: str
    illumination: str
    seed: int | None
    episode_dir: Path
    snapshots_path: Path
    intrinsics: CameraIntrinsics
    frames: tuple[FrameRecord, ...]
    evaluation: dict[str, Any]
    manifest: dict[str, Any]
    has_third_person: bool

    @property
    def duration_s(self) -> float:
        return self.frames[-1].elapsed_s if self.frames else 0.0


@dataclass(frozen=True)
class StaticMapGeometry:
    map_name: str
    road_polylines: tuple[tuple[tuple[float, float], ...], ...]
    lane_centerlines: tuple[tuple[tuple[float, float], ...], ...]
    lane_markings: tuple[tuple[tuple[float, float], ...], ...]
    junction_polygons: tuple[tuple[tuple[float, float], ...], ...]


def select_episode_phase(episode: LoadedEpisode, phase: str) -> LoadedEpisode:
    """Select a render view without changing the native archive or image joins."""
    if phase == "all":
        return episode
    if phase != "scoring":
        raise ValueError("Unknown render phase")
    bounds = episode.manifest.get("phase_frame_bounds", {}).get(phase, {})
    first, last = bounds.get("first_frame"), bounds.get("last_frame")
    if first is None or last is None:
        if episode.manifest.get("scoring_frames") == 0 and episode.frames:
            context = replace(episode.frames[-1], elapsed_s=0.0, controller_status="scoring_not_started",
                              predicted_horizon_ego_xy=(), ego_plan_ego_xy=(), breadcrumb_ego_xy=(), lookahead_ego_xy=None,
                              association_ego_xy=None, committed_history_ego_xy=())
            return replace(episode, frames=(context,), manifest={**episode.manifest, "render_phase": "scoring_not_started"})
        raise ValueError("Scoring phase bounds are unavailable")
    frames = tuple(frame for frame in episode.frames if first <= frame.frame <= last)
    if not frames:
        raise ValueError("Scoring phase has no archived frames")
    origin = frames[0].timestamp
    selected = tuple(
        replace(frame, index=i, elapsed_s=frame.timestamp - origin)
        for i, frame in enumerate(frames)
    )
    return replace(
        episode, frames=selected, manifest={**episode.manifest, "render_phase": phase}
    )


def _body_dimension(body: Any, index: int) -> float | None:
    """Recorded body rectangles store half-length/half-width, in metres."""
    if not isinstance(body, (list, tuple)) or len(body) != 5:
        return None
    half = body[index]
    if type(half) not in (int, float) or not math.isfinite(half) or half <= 0:
        return None
    return 2.0 * half


def _parse_xy_tuple(raw: Any) -> tuple[tuple[float, float], ...]:
    if not raw:
        return ()
    return tuple((float(p[0]), float(p[1])) for p in raw if len(p) >= 2)


def _parse_diagnostics(raw: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                out[str(k)] = float(v)
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                k, v = item
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    out[str(k)] = float(v)
    return out


def _load_intrinsics(episode_dir: Path) -> CameraIntrinsics:
    cfg_path = episode_dir / "config.toml"
    if not cfg_path.exists():
        return CameraIntrinsics(640, 360, 90.0, 1.6, 1.0)
    data = tomli.loads(cfg_path.read_text(encoding="utf-8"))
    if "camera" in data:
        camera = data["camera"]
        return CameraIntrinsics(
            width=int(camera["width"]),
            height=int(camera["height"]),
            fov_degrees=float(camera["fov_degrees"]),
            camera_height_m=float(camera["height_m"]),
            camera_forward_m=float(camera["forward_m"]),
        )
    cal = data.get("calibration", {})
    geom = cal.get("geometry", {})
    return CameraIntrinsics(
        width=int(cal.get("width", 640)),
        height=int(cal.get("height", 360)),
        fov_degrees=float(cal.get("fov_degrees", 90.0)),
        camera_height_m=float(cal.get("camera_height_m", 1.6)),
        camera_forward_m=float(geom.get("camera_forward_m", 1.0)),
    )


def _derive_central_diff_accel(
    speeds: list[float], timestamps: list[float]
) -> list[float | None]:
    n = len(speeds)
    if n < 2:
        return [None] * n
    out: list[float | None] = [None] * n
    for i in range(n):
        if i == 0:
            dt = timestamps[1] - timestamps[0]
            out[i] = (speeds[1] - speeds[0]) / dt if dt > 1e-6 else None
        elif i == n - 1:
            dt = timestamps[-1] - timestamps[-2]
            out[i] = (speeds[-1] - speeds[-2]) / dt if dt > 1e-6 else None
        else:
            dt = timestamps[i + 1] - timestamps[i - 1]
            out[i] = (speeds[i + 1] - speeds[i - 1]) / dt if dt > 1e-6 else None
    return out


def _snapshot_from_payload(
    payload: dict[str, Any],
    snapshots_path: Path,
    expected_schema_version: int | None = None,
) -> tuple[int, dict[str, Any]]:
    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version not in (1, 2):
        raise ValueError(f"Unsupported snapshot schema in {snapshots_path}")
    if (
        expected_schema_version is not None
        and schema_version != expected_schema_version
    ):
        raise ValueError(f"Incompatible snapshot schema metadata in {snapshots_path}")
    snapshot = payload.get("snapshot", payload)
    if not isinstance(snapshot, dict):
        raise ValueError(f"Invalid snapshot payload in {snapshots_path}")
    return schema_version, snapshot


def load_episode_streaming(
    episode_dir: Path, method: str, *, label_scheme: str = "auto"
) -> LoadedEpisode:
    """Load an episode directory using two-pass streaming over snapshots.jsonl."""
    snapshots_path = episode_dir / "snapshots.jsonl"
    if not snapshots_path.exists():
        raise FileNotFoundError(f"Missing snapshots.jsonl in {episode_dir}")

    manifest_path = episode_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    eval_path = episode_dir / "evaluation.json"
    evaluation = (
        json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    )
    intrinsics = _load_intrinsics(episode_dir)
    tp_dir = episode_dir / "third_person"

    raw_records: list[dict[str, Any]] = []
    offsets: list[tuple[int, int]] = []
    manifest_schema = manifest.get("schema_version")
    if manifest_schema is not None and (
        type(manifest_schema) is not int or manifest_schema not in (1, 2)
    ):
        raise ValueError(f"Unsupported snapshot schema metadata in {snapshots_path}")
    archive_schema = manifest_schema
    with snapshots_path.open("rb") as fh:
        while True:
            offset = fh.tell()
            line = fh.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            schema_version, snap = _snapshot_from_payload(
                payload, snapshots_path, archive_schema
            )
            if archive_schema is None:
                archive_schema = schema_version
            camera = snap.pop("camera")
            observation = snap["observation"]
            if (camera["frame"], camera["timestamp"]) != (
                observation["frame"],
                observation["timestamp"],
            ):
                raise ValueError(
                    f"Camera and ego frame/time disagree in {snapshots_path}"
                )
            if raw_records and (
                observation["frame"] <= raw_records[-1]["observation"]["frame"]
                or observation["timestamp"]
                <= raw_records[-1]["observation"]["timestamp"]
            ):
                raise ValueError(
                    f"Snapshot frame/time must increase in {snapshots_path}"
                )
            # Retain archive offsets in place of RGB and mask bytes.
            snap.pop("observer_image", None)
            if isinstance(snap.get("observation"), dict):
                snap["observation"].pop("rgb", None)
            if isinstance(snap.get("track"), dict):
                snap["track"].pop("mask", None)
            raw_records.append(snap)
            offsets.append((offset, len(line)))

    bumper_series = evaluation.get("bumper_gap_m")
    use_eval_bumper = isinstance(bumper_series, list) and len(bumper_series) == len(
        raw_records
    )

    timestamps = [
        float(s.get("observation", {}).get("timestamp", 0.0)) for s in raw_records
    ]
    speeds = [
        float(s.get("observation", {}).get("follower_speed_mps", 0.0))
        for s in raw_records
    ]
    derived_accels = _derive_central_diff_accel(speeds, timestamps)

    t0 = timestamps[0] if timestamps else 0.0
    frames: list[FrameRecord] = []
    has_third_person = False
    route_projection = None
    previous_route = ()
    leader_path_projection = LeaderHistoryProjection()
    raw_history = []
    committed_history = []
    history_segment = None
    last_raw_timestamp = None

    for idx, (snap, (offset, length)) in enumerate(zip(raw_records, offsets)):
        obs = snap.get("observation") or {}
        observer = snap.get("observer") or {}
        ctrl = snap.get("controller") or {}
        bev = snap.get("bev") or {}

        frame_id = int(obs.get("frame", idx))
        ts = float(obs.get("timestamp", 0.0))

        tp_file = tp_dir / f"{frame_id:06d}.jpg"
        tp_path = tp_file if tp_file.exists() else None
        if tp_path is not None:
            has_third_person = True

        ego_pos = observer.get("follower_position") or (0.0, 0.0, 0.0)
        lead_pos = observer.get("leader_position") or (0.0, 0.0, 0.0)
        ego_xy = (float(ego_pos[0]), float(ego_pos[1]))
        lead_xy = (float(lead_pos[0]), float(lead_pos[1]))
        route = _parse_xy_tuple(bev.get("route"))
        if route != previous_route:
            route_projection = RouteProjection(route) if len(route) > 1 else None
            previous_route = route
        route_error = (
            route_projection.distance(ego_xy)
            if route_projection is not None
            and observer.get("follower_position") is not None
            else None
        )
        ego_yaw = float(observer.get("follower_heading_rad", 0.0))
        lead_yaw = float(observer.get("leader_heading_rad", 0.0))
        recorded_ego_plan = _parse_xy_tuple(bev.get("ego_plan"))
        raw_diagnostics = ctrl.get("diagnostics") or {}
        ego_plan = (
            tuple(world_to_ego_planar(x, y, *ego_xy, ego_yaw) for x, y in recorded_ego_plan)
            if recorded_ego_plan else _parse_xy_tuple(
                raw_diagnostics.get("planned_trajectory_ego_xy")
                if isinstance(raw_diagnostics, dict) else None
            )
        )

        lead_pose_raw = snap.get("lead_pose")
        lead_pose_ego = (
            (float(lead_pose_raw[0]), float(lead_pose_raw[1]),
             None if archive_schema == 2 or lead_pose_raw[2] is None else float(lead_pose_raw[2]))
            if isinstance(lead_pose_raw, (list, tuple)) and len(lead_pose_raw) >= 3
            else None
        )
        lead_pos_error_m: float | None = None
        if lead_pose_ego is not None and observer.get('follower_position') is not None and observer.get('leader_position') is not None:
            gt_x, gt_y = world_to_ego_planar(
                lead_xy[0], lead_xy[1], ego_xy[0], ego_xy[1], ego_yaw
            )
            lead_pos_error_m = math.hypot(
                lead_pose_ego[0] - gt_x, lead_pose_ego[1] - gt_y
            )

        diag = _parse_diagnostics(ctrl.get("diagnostics"))
        nominal_bumper_gap = diag.get("nominal_bumper_gap_m")
        longitudinal = ctrl.get("baseline_longitudinal") or {}
        target_gap = longitudinal.get("target_gap_m")
        if (
            nominal_bumper_gap is None
            and type(target_gap) in (int, float)
            and math.isfinite(float(target_gap))
        ):
            nominal_bumper_gap = float(target_gap)
        lane_conf = snap.get("lane_confidence")
        if lane_conf is None and "lane_confidence" in diag:
            lane_conf = diag["lane_confidence"]

        raw_accel = snap.get("longitudinal_acceleration_mps2")
        accel_is_derived = raw_accel is None
        accel_meas = float(raw_accel) if raw_accel is not None else derived_accels[idx]

        roi_raw = snap.get("roi_box_xyxy")
        roi_box = (
            (
                float(roi_raw[0]),
                float(roi_raw[1]),
                float(roi_raw[2]),
                float(roi_raw[3]),
            )
            if isinstance(roi_raw, (list, tuple)) and len(roi_raw) == 4
            else None
        )
        la_raw = snap.get("lookahead_ego_xy")
        lookahead = (
            (float(la_raw[0]), float(la_raw[1]))
            if isinstance(la_raw, (list, tuple)) and len(la_raw) >= 2
            else None
        )

        forecast_raw = ctrl.get("lead_forecast") or ()
        lead_forecast = tuple(
            (float(p[0]), float(p[1]), float(p[2]), float(p[3]))
            for p in forecast_raw
            if len(p) >= 4
        )

        solve_s = float(ctrl.get("solve_seconds") or 0.0)
        history_diagnostics = ctrl.get("history_diagnostics") or {}
        predictor = history_diagnostics.get("predictor") or {}
        body_rectangles = (snap.get("observer") or {}).get("body_rectangles")
        ego_body = (body_rectangles or {}).get("ego")
        lead_body = (body_rectangles or {}).get("leader")
        history = _parse_xy_tuple(snap.get("breadcrumb_ego_xy"))
        if not history and archive_schema == 2:
            history = tuple(world_to_ego_planar(x, y, *ego_xy, ego_yaw)
                            for x, y in _parse_xy_tuple(bev.get("historical")))
        total_s = float(ctrl.get("total_seconds") or solve_s)
        track = snap.get("track") or {}
        box = track.get("box")
        detection_box = None
        if track.get("valid") and isinstance(box, dict):
            values = [box.get(key) for key in ("x_min", "y_min", "x_max", "y_max")]
            if all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in values
            ):
                detection_box = tuple(map(float, values))

        reference = snap.get("control_reference")
        geometry = recorded_control_geometry(
            reference, frame_id, ts,
            baseline_extensions=method == "baseline",
        )
        measurement = snap.get("measurement") or {}
        if reference:
            segment = tuple(reference.get("segment_key", ()))
            if segment != history_segment:
                raw_history.clear()
                committed_history.clear()
                last_raw_timestamp = None
                history_segment = segment
            raw_time = measurement.get("measurement_timestamp")
            raw_point = reference.get("raw_observation_xy_m")
            if (measurement.get("valid") is True and raw_point is not None
                    and raw_time is not None and raw_time != last_raw_timestamp):
                raw_history.append(tuple(raw_point))
                last_raw_timestamp = raw_time
            committed_history.extend(tuple(point["position_xy_m"])
                                     for point in reference.get("committed_this_update") or ())
            ox, oy, heading = reference["ego_pose"]
            c, s = math.cos(heading), math.sin(heading)

            def history_local(points):
                return tuple((c * (x - ox) + s * (y - oy),
                              -s * (x - ox) + c * (y - oy)) for x, y in points)

            geometry["raw_history"] = history_local(raw_history)
            geometry["committed_history"] = history_local(committed_history)
        leader_path_error = leader_path_projection.update(
            lead_xy if observer.get("leader_position") is not None else None,
            ego_xy if observer.get("follower_position") is not None else None,
        )
        collision_frames = manifest.get("collisions")
        applied = ctrl.get("applied") or {}
        frames.append(
            FrameRecord(
                source_phase=snap.get("phase", obs.get("phase")),
                supported_reference_ego_xy=geometry.get("supported", ()),
                extrapolated_reference_ego_xy=geometry.get("extensions", ()),
                controller_preview_lateral_error_m=geometry.get("preview_lateral_error"),
                controller_following_gap_m=longitudinal.get("along_path_gap_m"),
                leader_path_tracking_error_m=leader_path_error,
                sensor_visible=measurement.get("valid"),
                collision_count=(sum(frame <= frame_id for frame in collision_frames)
                                 if isinstance(collision_frames, list) else None),
                round1_bindings="control_reference" in snap or bool(applied),
                object_fov_degrees=manifest.get("sensor_profile", {}).get("fov_degrees"),
                object_sensor_xy=(tuple(manifest["sensor_profile"][k] for k in ("sensor_x_m", "sensor_y_m"))
                                  if all(k in manifest.get("sensor_profile", {}) for k in ("sensor_x_m", "sensor_y_m")) else None),
                object_sensor_yaw_rad=manifest.get("sensor_profile", {}).get("sensor_yaw_rad"),
                front_bumper_ego_x_m=front_bumper_x(observer),
                association_ego_xy=geometry.get("association"),
                committed_history_ego_xy=geometry.get("committed_history", geometry.get("committed", ())),
                estimated_leader_speed_mps=snap.get("estimated_leader_speed_mps"),
                applied_steer=applied.get("steer"),
                applied_throttle=applied.get("throttle"),
                applied_brake=applied.get("brake"),
                fallback_reason=predictor.get("reason") or history_diagnostics.get("invalid_reason"),
                index=idx,
                frame=frame_id,
                timestamp=ts,
                elapsed_s=ts - t0,
                byte_offset=offset,
                byte_length=length,
                third_person_path=tp_path,
                detection_box_xyxy=detection_box,
                history_source=(
                    "raw" if method in ("baseline", "raw_ltv_mpc") else
                    "classical_rts" if method in ("classical_rts", "classical_rts_ltv_mpc") else predictor.get("status")
                ),
                nominal_history_lag_s=(
                    0.0
                    if method == "baseline"
                    else history_diagnostics.get("nominal_lag_s")
                ),
                effective_history_lag_s=(
                    0.0
                    if method == "baseline"
                    else history_diagnostics.get("effective_lag_s")
                ),
                observed_body_clearance_m=(
                    signed_body_clearance(
                        body_rectangles["ego"], body_rectangles["leader"]
                    )
                    if body_rectangles
                    else None
                ),
                vehicle_width_m=_body_dimension(ego_body, 4),
                vehicle_length_m=_body_dimension(ego_body, 3),
                lead_vehicle_width_m=_body_dimension(lead_body, 4),
                lead_vehicle_length_m=_body_dimension(lead_body, 3),
                raw_observations_ego_xy=geometry.get('raw_history', geometry.get('raw', _parse_xy_tuple(bev.get('raw_observations_ego_xy')))),
                has_observer_geometry=observer.get('follower_position') is not None and observer.get('leader_position') is not None,
                ego_xy=ego_xy,
                ego_yaw_cw_rad=ego_yaw,
                lead_xy=lead_xy,
                lead_yaw_cw_rad=lead_yaw,
                ego_speed_mps=float(obs.get("follower_speed_mps", 0.0)),
                lead_speed_mps=float(observer.get("leader_speed_mps", 0.0)),
                center_distance_m=float(observer.get("center_distance_m", 0.0)),
                bumper_gap_m=(float(bumper_series[idx]) if use_eval_bumper else None),
                cross_track_error_m=(
                    float(snap["cross_track_error_m"])
                    if snap.get("cross_track_error_m") is not None
                    else route_error
                ),
                controller_status=str(ctrl.get("status", "unknown")),
                controller_mode=(
                    str(snap["controller_mode"])
                    if snap.get("controller_mode") is not None
                    else None
                ),
                used_fallback=bool(ctrl.get("used_fallback", False)),
                deadline_missed=bool(ctrl.get("deadline_missed", False)),
                solve_ms=solve_s * 1000.0,
                total_ms=total_s * 1000.0,
                accel_cmd_mps2=float(ctrl.get("acceleration_request_mps2", 0.0))
                if ctrl.get("acceleration_request_mps2", 0.0) is not None else math.nan,
                steer_cmd_rad=float(ctrl.get("steering_request_rad", 0.0))
                if ctrl.get("steering_request_rad", 0.0) is not None else math.nan,
                accel_meas_mps2=accel_meas,
                accel_is_derived=accel_is_derived,
                lead_pose_ego=lead_pose_ego,
                lead_pos_error_m=lead_pos_error_m,
                lead_confidence=diag.get("lead_estimate_confidence"),
                tracker_confidence=(snap.get("track") or {}).get("confidence"),
                nominal_bumper_gap_m=nominal_bumper_gap,
                predicted_minimum_clearance_m=diag.get("predicted_minimum_clearance_m"),
                maximum_clearance_slack_m=diag.get("maximum_clearance_slack_m"),
                planned_commands=tuple(
                    (
                        float(command["acceleration"] if "acceleration" in command else command["acceleration_mps2"]),
                        float(command["steering"] if "steering" in command else command["steering_rad"]),
                    )
                    for command in ctrl.get("planned_commands") or ()
                ),
                lane_confidence=float(lane_conf) if lane_conf is not None else None,
                diagnostics=diag,
                breadcrumb_ego_xy=geometry.get("reduced", history),
                lookahead_ego_xy=geometry.get("preview", lookahead),
                roi_box_xyxy=roi_box,
                predicted_lane_world=_parse_xy_tuple(bev.get("predicted_lane")),
                ego_plan_ego_xy=ego_plan,
                lead_forecast_ego=lead_forecast,
                lead_uncertainty_ego=_parse_xy_tuple(bev.get("lead_uncertainty_xy")),
                predicted_horizon_ego_xy=geometry.get("points", _parse_xy_tuple(
                    snap.get("predicted_horizon_ego_xy")
                )),
                ego_track_world=_parse_xy_tuple(bev.get("follower_track")),
                lead_track_world=_parse_xy_tuple(bev.get("leader_track")),
                route_world=route,
                road_left_world=_parse_xy_tuple(bev.get("road_left")),
                road_right_world=_parse_xy_tuple(bev.get("road_right")),
            )
        )

    meta = raw_records[0].get("metadata", {}) if raw_records else {}
    cfg_path = episode_dir / "config.toml"
    if cfg_path.exists() and manifest.get("scope") == "development":
        cfg = tomli.loads(cfg_path.read_text(encoding="utf-8"))
        groups = {
            group["id"]: group for group in cfg.get("experiment", {}).get("groups", [])
        }
        group = groups.get(manifest.get("group"), {})
        profile = cfg.get("qualification", {}).get(manifest.get("profile"), {})
        meta = {
            "map": group.get("map"),
            "weather": group.get("weather"),
            "seed": group.get("paired_seed"),
            "illumination": "dusk" if "sun_altitude_degrees" in profile else "day",
        } | meta
    m_key = method
    vsm = manifest.get("visual_servo_method")
    subtitle = str(vsm) if vsm else METHOD_SUBTITLES.get(m_key, m_key)
    if m_key == "baseline" and not manifest.get("sensor_model_version"):
        subtitle = "Historical monocular baseline archive"
    round3 = is_round3_group(episode_dir.parent)
    effective_scheme = label_scheme
    if effective_scheme == "auto" and is_round5_group(episode_dir.parent):
        effective_scheme = "round5"
    return LoadedEpisode(
        method=m_key,
        method_label=str(
            method_label_for_manifest(
                m_key, manifest, round3=round3, label_scheme=effective_scheme
            )
        ),
        method_subtitle=subtitle,
        group=str(
            manifest.get("group") or meta.get("group") or episode_dir.parent.name
        ),
        map_name=str(manifest.get("map") or meta.get("map") or "Town11"),
        weather=str(manifest.get("weather") or meta.get("weather") or "unknown"),
        illumination=str(
            manifest.get("illumination") or meta.get("illumination") or "day"
        ),
        seed=manifest.get("seed")
        if manifest.get("seed") is not None
        else manifest.get("sensor_seed", meta.get("seed")),
        episode_dir=episode_dir,
        snapshots_path=snapshots_path,
        intrinsics=intrinsics,
        frames=tuple(frames),
        evaluation=evaluation,
        manifest=manifest,
        has_third_person=has_third_person,
    )


def decode_camera_rgb(episode: LoadedEpisode, record: FrameRecord) -> np.ndarray | None:
    """Pass 2: seek to byte_offset and decode front camera RGB (H, W, 3) uint8."""
    with episode.snapshots_path.open("rb") as fh:
        fh.seek(record.byte_offset)
        line = fh.read(record.byte_length)
    payload = json.loads(line)
    _, snap = _snapshot_from_payload(
        payload, episode.snapshots_path, episode.manifest.get("schema_version")
    )
    cam = snap.get("camera") or {}
    rgb_obj = cam.get("rgb")
    w = int(cam.get("width", episode.intrinsics.width))
    h = int(cam.get("height", episode.intrinsics.height))
    if isinstance(rgb_obj, dict) and "rgb_base64" in rgb_obj:
        raw = base64.b64decode(rgb_obj["rgb_base64"])
        if len(raw) == w * h * 3:
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
            _draw_detection_overlay(rgb, snap)
            return rgb
    return None


_BOX_EDGES = tuple(
    (a, b) for a, b in combinations(range(8), 2) if (a ^ b).bit_count() == 1
)


def _draw_detection_overlay(rgb: np.ndarray, snapshot: dict[str, Any]) -> None:
    """Draw archived perception overlays in original camera pixels."""
    track = snapshot.get("track") or {}
    mask_data = track.get("mask")
    if isinstance(mask_data, dict) and "rgb_base64" in mask_data:
        mask = np.frombuffer(base64.b64decode(mask_data["rgb_base64"]), dtype=np.uint8)
        if mask.size == rgb.shape[0] * rgb.shape[1]:
            contours, _ = cv2.findContours(
                mask.reshape(rgb.shape[:2]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(rgb, contours, -1, (255, 189, 89), 1, cv2.LINE_AA)

    corners = np.asarray(snapshot.get("lead_box_pixels"), dtype=float)
    if corners.shape == (8, 2) and np.isfinite(corners).all():
        points = np.rint(np.clip(corners, -1e6, 1e6)).astype(np.int32)
        for a, b in _BOX_EDGES:
            cv2.line(
                rgb, tuple(points[a]), tuple(points[b]), (56, 189, 248), 1, cv2.LINE_AA
            )


def decode_third_person_rgb(
    episode: LoadedEpisode, record: FrameRecord
) -> np.ndarray | None:
    """Load third-person chase camera RGB (H, W, 3) uint8 from disk or JSONL."""
    if record.third_person_path is not None and record.third_person_path.exists():
        bgr = cv2.imread(str(record.third_person_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with episode.snapshots_path.open("rb") as fh:
        fh.seek(record.byte_offset)
        line = fh.read(record.byte_length)
    payload = json.loads(line)
    _, snap = _snapshot_from_payload(
        payload, episode.snapshots_path, episode.manifest.get("schema_version")
    )
    obs_img = snap.get("observer_image")
    if isinstance(obs_img, dict) and isinstance(obs_img.get("rgb"), dict):
        b64 = obs_img["rgb"].get("rgb_base64")
        if b64:
            w = int(obs_img["width"])
            h = int(obs_img["height"])
            raw = base64.b64decode(b64)
            if len(raw) == w * h * 3:
                return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
    return None


def load_static_map_cache(
    map_name: str, search_roots: list[Path]
) -> StaticMapGeometry | None:
    """Load pre-exported static map geometry JSON if available."""
    filename = f"{map_name}.json"
    candidates: list[Path] = []
    for root in search_roots:
        candidates.append(root / "map_cache" / filename)
        candidates.append(root / filename)
    candidates.append(
        Path(__file__).resolve().parents[3] / "configs" / "map_cache" / filename
    )
    for path in candidates:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return StaticMapGeometry(
                map_name=str(data.get("map_name", map_name)),
                road_polylines=tuple(
                    _parse_xy_tuple(p) for p in data.get("road_polylines", ())
                ),
                lane_centerlines=tuple(
                    _parse_xy_tuple(p) for p in data.get("lane_centerlines", ())
                ),
                lane_markings=tuple(
                    _parse_xy_tuple(p) for p in data.get("lane_markings", ())
                ),
                junction_polygons=tuple(
                    _parse_xy_tuple(p) for p in data.get("junction_polygons", ())
                ),
            )
    return None


def discover_group_episodes(
    group_dir: Path, *, label_scheme: str = "auto"
) -> dict[str, LoadedEpisode]:
    """Discover and load archived method episodes under a scenario group directory."""
    episodes: dict[str, LoadedEpisode] = {}
    for method in ALL_METHODS:
        ep_dir = group_dir / method
        if (ep_dir / "snapshots.jsonl").exists():
            episodes[method] = load_episode_streaming(
                ep_dir, method, label_scheme=label_scheme
            )
    return episodes
