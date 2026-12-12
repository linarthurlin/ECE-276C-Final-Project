"""Train-only offline diagnostics for classical CV Q/R calibration.

This module reads labels only through the validated offline ObjectEpisode API.
It does not alter benchmark configuration or runtime estimator behavior.
"""

from __future__ import annotations

import hashlib
import json
from math import cos, hypot, isfinite, sin
from pathlib import Path

import numpy as np

from leader_following.config import load_benchmark
from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.evaluation.object_dataset import (
    ObjectEpisode,
    load_object_dataset,
)


Q_FLOOR_M2_PER_S3 = 1e-8
R_EIGENVALUE_FLOOR_M2 = 1e-8
RANGE_BINS_M = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, float("inf")))
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "benchmark.toml"


def fit_cv_spectral_density(
    process_residuals: list[np.ndarray],
    intervals_s: list[float],
    *,
    floor: float = Q_FLOOR_M2_PER_S3,
) -> float:
    """Moment-fit scalar q for continuous white acceleration and actual dt."""

    if len(process_residuals) != len(intervals_s):
        raise ValueError("Residual and interval counts differ")
    if not process_residuals:
        return floor
    terms = []
    for residual, dt in zip(process_residuals, intervals_s, strict=True):
        vector = np.asarray(residual, dtype=float)
        if vector.shape != (4,) or not np.isfinite(vector).all():
            raise ValueError("CV process residual must be a finite 4-vector")
        if not isfinite(dt) or dt <= 0:
            raise ValueError("CV interval must be finite and positive")
        q2 = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        unit_q = np.kron(q2, np.eye(2))
        terms.append(float(vector @ np.linalg.solve(unit_q, vector)))
    return max(floor, float(np.mean(terms) / 4.0))


def _pose_xyyaw(label):
    ego = label.ego_actor_origin_xyyaw
    leader = label.leader_actor_origin_xyyaw
    return (
        np.asarray(ego[:2], dtype=float),
        float(ego[2]),
        np.asarray(leader[:2], dtype=float),
    )


def _local_truth_and_odometry(episode: ObjectEpisode, estimation_config: dict):
    estimator = ObjectStateEstimator(estimation_config)
    positions, odometry, odometry_yaw, raw_measurements, labels = (
        [],
        [],
        [],
        [],
        episode.labels,
    )
    source_label_frame = labels[0].frame_id
    if any(label.frame_id != source_label_frame for label in labels):
        raise ValueError("Label coordinate frame changes within episode")
    for observation in episode.observations:
        estimate = estimator.update(observation)
        odometry.append(estimate.ego_odometry[:2])
        odometry_yaw.append(estimate.ego_odometry[2])
        raw_measurements.append(estimate.raw.position_xy_m)
    odometry = np.asarray(odometry, dtype=float)

    if source_label_frame not in {
        "capture_estimated_ego_odometry_xy_left",
        "carla_world_xy_left",
    }:
        raise ValueError(f"Unsupported label coordinate frame: {source_label_frame}")
    positions = []
    for label, odo, odo_yaw in zip(labels, odometry, odometry_yaw, strict=True):
        ego_xy, ego_yaw, leader_xy = _pose_xyyaw(label)
        relative_world = leader_xy - ego_xy
        # Re-express the shared actor-origin relative geometry in the ego axes,
        # then use the estimator's capture-time local odometry anchor. This
        # rebases derived labels whose starting ego pose is not the KF origin.
        dx, dy = relative_world
        ego_c, ego_s = cos(ego_yaw), sin(ego_yaw)
        rel_ego = np.array([ego_c * dx + ego_s * dy, -ego_s * dx + ego_c * dy])
        odo_c, odo_s = cos(odo_yaw), sin(odo_yaw)
        positions.append(
            odo
            + np.array(
                [
                    odo_c * rel_ego[0] - odo_s * rel_ego[1],
                    odo_s * rel_ego[0] + odo_c * rel_ego[1],
                ]
            )
        )

    mismatch = None
    if source_label_frame == "carla_world_xy_left":
        ego0, yaw0, _ = _pose_xyyaw(labels[0])
        true_ego_local, true_yaw_local = [], []
        for label in labels:
            ego_xy, ego_yaw, _ = _pose_xyyaw(label)
            truth_delta = ego_xy - ego0
            c0, s0 = cos(yaw0), sin(yaw0)
            true_ego_local.append(
                [
                    c0 * truth_delta[0] + s0 * truth_delta[1],
                    -s0 * truth_delta[0] + c0 * truth_delta[1],
                ]
            )
            true_yaw_local.append(ego_yaw - yaw0)
        positions = np.asarray(positions, dtype=float)
        mismatch = {
            "translation_rmse_m": float(
                np.sqrt(np.mean(np.sum((odometry - true_ego_local) ** 2, axis=1)))
            ),
            "yaw_rmse_rad": float(
                np.sqrt(
                    np.mean((np.unwrap(odometry_yaw) - np.unwrap(true_yaw_local)) ** 2)
                )
            ),
            "description": "integrated allowed ego telemetry versus offline world-pose labels",
        }
    positions = np.asarray(positions, dtype=float)
    if (
        positions.shape != (len(episode.observations), 2)
        or not np.isfinite(positions).all()
    ):
        raise ValueError(
            "Labels must provide one finite actor-origin position per observation"
        )
    return positions, mismatch, source_label_frame, raw_measurements


def align_labels_to_estimator_odometry(
    episode: ObjectEpisode, estimation_config: dict
) -> tuple[np.ndarray, dict | None, str]:
    """Return canonical estimator-local XY, mismatch diagnostics, source frame.

    This is an evaluation-only helper for future offline diagnostics. It never
    adds labels to runtime observations or controller inputs. The returned
    frame string identifies the source label frame; returned positions are
    always re-expressed in ObjectStateEstimator's local odometry coordinates.
    """

    positions, mismatch, frame, _ = _local_truth_and_odometry(
        episode, estimation_config
    )
    return positions, mismatch, frame


def _cv_process_residuals(times: np.ndarray, positions: np.ndarray):
    if len(times) < 3:
        return [], []
    velocities = np.empty_like(positions)
    velocities[0] = (positions[1] - positions[0]) / (times[1] - times[0])
    velocities[-1] = (positions[-1] - positions[-2]) / (times[-1] - times[-2])
    for index in range(1, len(times) - 1):
        dt = times[index + 1] - times[index - 1]
        velocities[index] = (positions[index + 1] - positions[index - 1]) / dt
    residuals, dts = [], []
    for index in range(len(times) - 1):
        dt = float(times[index + 1] - times[index])
        residual = np.r_[
            positions[index + 1] - positions[index] - velocities[index] * dt,
            velocities[index + 1] - velocities[index],
        ]
        residuals.append(residual)
        dts.append(dt)
    return residuals, dts


def _stats(residuals: list[np.ndarray], *, floor: float = R_EIGENVALUE_FLOOR_M2):
    values = np.asarray(residuals, dtype=float).reshape((-1, 2))
    if not len(values):
        return {"count": 0}
    mean = values.mean(axis=0)
    centered = values - mean
    covariance = centered.T @ centered / max(1, len(values) - 1)
    second_moment = values.T @ values / len(values)
    eig, vec = np.linalg.eigh(second_moment)
    floored = (vec * np.maximum(eig, floor)) @ vec.T
    return {
        "count": int(len(values)),
        "mean_m": mean.tolist(),
        "covariance_centered_m2": covariance.tolist(),
        "second_moment_m2": second_moment.tolist(),
        "second_moment_eigenvalue_floored_m2": floored.tolist(),
    }


def calibrate_episodes(
    episodes: tuple[ObjectEpisode, ...] | list[ObjectEpisode],
    *,
    estimation_config: dict | None = None,
) -> dict:
    """Fit diagnostic q/R estimates from train split ObjectEpisode records."""

    if not episodes:
        raise ValueError("At least one training episode is required")
    if any(episode.metadata.get("split") != "train" for episode in episodes):
        raise ValueError("History calibration accepts the train split only")
    digests = [ep.metadata.get("source_trajectory_sha256") for ep in episodes]
    if len(set(digests)) != len(digests):
        raise ValueError(
            "duplicate underlying source variants cannot count as independent samples"
        )
    config = estimation_config or load_benchmark(DEFAULT_CONFIG)["estimation"]

    residual_rows, process_residuals, process_dts = [], [], []
    mismatch_rows = []
    label_frame = None
    dt_values = []
    for episode in episodes:
        if len(episode.labels) != len(episode.observations) or not episode.labels:
            raise ValueError("Calibration requires aligned labels and observations")
        if any(
            label.reference_point != "leader_actor_origin" for label in episode.labels
        ):
            raise ValueError("Calibration labels must use leader_actor_origin")
        truth_xy, mismatch, frame, raw_measurements = _local_truth_and_odometry(
            episode, config
        )
        if label_frame is not None and frame != label_frame:
            raise ValueError("Calibration cannot mix label coordinate frames")
        label_frame = frame
        if mismatch:
            mismatch_rows.append(mismatch)
        times = np.asarray(
            [obs.ego.timestamp for obs in episode.observations], dtype=float
        )
        if len(times) > 1:
            dts = np.diff(times)
            if not np.isfinite(dts).all() or (dts <= 0).any():
                raise ValueError("Calibration timestamps must increase")
            dt_values.extend(dts.tolist())
        state_residuals, state_dts = _cv_process_residuals(times, truth_xy)
        process_residuals.extend(state_residuals)
        process_dts.extend(state_dts)
        for obs, label_xy, local_measurement in zip(
            episode.observations, truth_xy, raw_measurements, strict=True
        ):
            measured = obs.measurement.relative_position_xy
            if (
                not obs.measurement.valid
                or measured is None
                or local_measurement is None
            ):
                continue
            local_measurement = np.asarray(local_measurement, dtype=float)
            error = local_measurement - label_xy
            residual_rows.append(
                {
                    "error": error,
                    "range": hypot(*measured),
                    "episode": episode.metadata["episode"],
                    "timestamp": obs.ego.timestamp,
                }
            )

    errors = [row["error"] for row in residual_rows]
    if not errors:
        raise ValueError("No valid measurement/label pairs for calibration")
    strata = {}
    for low, high in RANGE_BINS_M:
        subset = [row["error"] for row in residual_rows if low <= row["range"] < high]
        key = f"{low:g}-{high:g}m" if isfinite(high) else f">={low:g}m"
        strata[key] = _stats(subset)

    # Lag-1 is calculated only when two valid residuals are consecutive frames
    # in the same episode; gaps and dropout intervals do not bridge correlation.
    lag_pairs = []
    for ep in episodes:
        positions, _, _, _ = _local_truth_and_odometry(ep, config)
        estimator = ObjectStateEstimator(config)
        previous = None
        for obs, label_xy in zip(ep.observations, positions, strict=True):
            estimate = estimator.update(obs)
            if obs.measurement.valid and estimate.raw.position_xy_m is not None:
                error = np.asarray(estimate.raw.position_xy_m) - label_xy
                segment = (
                    estimate.raw.odometry_epoch,
                    estimate.raw.target_id,
                    estimate.raw.acquisition_id,
                )
                if (
                    previous is not None
                    and obs.ego.frame == previous[0] + 1
                    and segment == previous[1]
                ):
                    lag_pairs.append((previous[2], error))
                previous = (obs.ego.frame, segment, error)
            else:
                previous = None
    lag_stats = {"pair_count": len(lag_pairs)}
    if lag_pairs:
        left, right = (
            np.asarray([x for x, _ in lag_pairs]),
            np.asarray([y for _, y in lag_pairs]),
        )
        lag_stats["same_axis_correlation"] = [
            None
            if np.std(left[:, i]) == 0 or np.std(right[:, i]) == 0
            else float(np.corrcoef(left[:, i], right[:, i])[0, 1])
            for i in range(2)
        ]
    q = fit_cv_spectral_density(process_residuals, process_dts)
    dt_summary = (
        {
            "count": len(dt_values),
            "min_s": min(dt_values),
            "median_s": float(np.median(dt_values)),
            "max_s": max(dt_values),
        }
        if dt_values
        else {"count": 0}
    )
    result = {
        "schema": "classical-history-calibration-v1",
        "status": "development_diagnostic_not_frozen",
        "split_used": "train",
        "label_frame_id": label_frame,
        "reference_point": "leader_actor_origin",
        "estimation_config_used": dict(config),
        "measurement_residuals": {
            "frame_id": "capture_estimated_ego_odometry_xy_left",
            "coordinate_note": "raw measured leader actor-origin XY and truth labels use the same capture-time estimated ego-odometry anchor",
            "all_ranges_m": _stats(errors),
            "range_strata": strata,
            "lag1": lag_stats,
        },
        "classical_cv": {
            "state_order": ["x_m", "y_m", "vx_mps", "vy_mps"],
            "q_acceleration_spectral_density_m2_per_s3": q,
            "q_floor_m2_per_s3": Q_FLOOR_M2_PER_S3,
            "q_process_residual_count": len(process_residuals),
            "process_residual_velocity_method": "finite differences of consecutive validated label positions; no invalid/missing label is interpolated",
            "q_convention": "continuous white acceleration Q(dt)=q*[[dt^3/3 I2, dt^2/2 I2],[dt^2/2 I2, dt I2]]",
            "measurement_covariance_initial_R_m2": np.diag(
                np.maximum(
                    np.diag(np.asarray(_stats(errors)["second_moment_m2"])),
                    R_EIGENVALUE_FLOOR_M2,
                )
            ).tolist(),
            "measurement_covariance_full_bias_inclusive_m2": _stats(errors)[
                "second_moment_eigenvalue_floored_m2"
            ],
            "measurement_covariance_eigenvalue_floor_m2": R_EIGENVALUE_FLOOR_M2,
            "actual_interval_s": dt_summary,
        },
        "ego_odometry_mismatch": {
            "episodes_with_world_pose_labels": len(mismatch_rows),
            "translation_rmse_m_by_episode": [
                row["translation_rmse_m"] for row in mismatch_rows
            ],
            "yaw_rmse_rad_by_episode": [row["yaw_rmse_rad"] for row in mismatch_rows],
            "frame_mismatch": "derived-geometry labels already share estimated odometry and cannot independently diagnose world-frame odometry error",
        },
        "provenance": [_episode_provenance(ep) for ep in episodes],
        "limitations": [
            "Development data only; not accepted or frozen calibration and not a hardware-equivalence claim.",
            "R residuals include the selected generated sensor profile, range dependence, temporal correlation, bias and any label/odometry yaw mismatch; one constant R is only an initial approximation.",
            "q uses finite-difference label velocities and is sensitive to route dynamics, sampling, simulator trajectory generation and odometry alignment.",
            "The pilot route/profile/seed is not an independent heldout; no holdout was read or tuned.",
        ],
    }
    return result


def _episode_provenance(episode: ObjectEpisode) -> dict:
    metadata = episode.metadata
    return {
        "episode": metadata["episode"],
        "route_group": metadata["route_group"],
        "trajectory_family": metadata["trajectory_family"],
        "split": metadata["split"],
        "source_trajectory_sha256": metadata["source_trajectory_sha256"],
        "sensor_seed": metadata["sensor_seed"],
        "sensor_profile_name": metadata["sensor_profile_name"],
        "sensor_model_version": metadata["sensor_model_version"],
        "config_sha256": metadata["config_sha256"],
        "sensor_profile_sha256": metadata["sensor_profile_sha256"],
        "source_sha256": metadata["source_sha256"],
        "stream_sha256": metadata["files"],
    }


def calibrate_manifests(manifests, *, config_path: Path | None = None) -> dict:
    """Load validated labeled episodes after rejecting any non-train manifest."""

    paths = [Path(path) for path in manifests]
    if not paths:
        raise ValueError("At least one manifest is required")
    metadata = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if any(not isinstance(item, dict) for item in metadata):
        raise ValueError("Manifest must contain a JSON object")
    if any(item.get("split") != "train" for item in metadata):
        raise ValueError("History calibration accepts the train split only")
    digests = [item.get("source_trajectory_sha256") for item in metadata]
    if len(set(digests)) != len(digests):
        raise ValueError(
            "duplicate underlying source variants cannot count as independent samples"
        )
    episodes = load_object_dataset(paths, config_path=config_path)
    estimation_config = load_benchmark(config_path or DEFAULT_CONFIG)["estimation"]
    report = calibrate_episodes(episodes, estimation_config=estimation_config)
    report["provenance"] = [
        {
            **row,
            "manifest_path": str(path),
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for row, path in zip(report["provenance"], paths, strict=True)
    ]
    report["config_path"] = None if config_path is None else str(config_path)
    report["config_sha256"] = metadata[0].get("config_sha256")
    return report


def write_calibration_receipt(
    manifests, output: Path, *, config_path: Path | None = None
) -> dict:
    report = calibrate_manifests(manifests, config_path=config_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
