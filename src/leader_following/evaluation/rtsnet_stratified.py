"""Offline matched historical XY scores, never imported by runtime.

Each timestamp is counted once at its final bounded-window estimate, including
segment tails. This matches training validation, rather than scoring every
revision or just the current filtered position. Labels remain in the shared
capture-time estimated-ego odometry anchor, not an independent world frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from leader_following.config import file_digest, load_benchmark
from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.estimation.train_rtsnet import (
    _classical_positions,
    _validate_physics_summary,
    load_training_episodes,
)
from leader_following.models.rtsnet import RTSNet1


METHODS = ("raw", "classical_rts", "rtsnet")


def physical_strata(source: dict, actual_speed_mps) -> dict[str, list[str]]:
    """Use recorded scoring geometry/profile; speed is measured, not commanded."""
    speed = [
        "unknown"
        if not np.isfinite(value) or value < 0
        else "low_0_to_5_mps"
        if value < 5
        else "medium_5_to_15_mps"
        if value < 15
        else "high_15_plus_mps"
        for value in actual_speed_mps
    ]
    return {
        "speed": speed,
        "geometry": [
            source.get("quality", {})
            .get("scoring_geometry", {})
            .get("class", "unknown")
        ]
        * len(speed),
        "driving_behavior": [
            source.get("collection_settings", {}).get("leader_speed_profile", "unknown")
        ]
        * len(speed),
    }


def summarize_comparison(
    labels,
    predictions,
    *,
    observed,
    initialized,
    classical_available,
    strata,
    leader_heading_rad=None,
):
    """Pool squared errors over identical observation-backed timestamps.

    Missing, uninitialized and absent-classical exclusions are disjoint. A
    nonfinite estimate on common support fails instead of improving the score
    by exclusion. Strata include empty support, with null rather than zero RMSE.
    """
    labels = np.asarray(labels, dtype=float)
    if labels.ndim != 2 or labels.shape[1] != 2 or not np.isfinite(labels).all():
        raise ValueError("Labels must be finite Nx2 positions")
    n = len(labels)
    masks = [
        np.asarray(value, dtype=bool)
        for value in (observed, initialized, classical_available)
    ]
    if any(value.shape != (n,) for value in masks):
        raise ValueError("Support masks must contain one entry per timestamp")
    observed, initialized, classical_available = masks
    common = observed & initialized & classical_available
    if set(predictions) != set(METHODS):
        raise ValueError("Exactly raw, classical_rts and rtsnet are required")
    errors = {}
    for method in METHODS:
        positions = np.asarray(predictions[method], dtype=float)
        if positions.shape != labels.shape or not np.isfinite(positions[common]).all():
            raise ValueError("Common-support predictions must be finite Nx2 positions")
        errors[method] = positions - labels
    heading = (
        np.full(n, np.nan)
        if leader_heading_rad is None
        else np.asarray(leader_heading_rad, dtype=float)
    )
    if heading.shape != (n,):
        raise ValueError("Leader headings must align with timestamps")

    def summarize(selection):
        mask = common & selection
        frame_mask = mask & np.isfinite(heading)
        method_scores = {}
        for method, error in errors.items():
            norm = np.linalg.norm(error[mask], axis=1)
            xy = error[frame_mask]
            angle = heading[frame_mask]
            longitudinal = xy[:, 0] * np.cos(angle) + xy[:, 1] * np.sin(angle)
            lateral = -xy[:, 0] * np.sin(angle) + xy[:, 1] * np.cos(angle)
            method_scores[method] = {
                "position_rmse_m": float(np.sqrt(np.mean(norm**2)))
                if len(norm)
                else None,
                "p95_error_m": float(np.percentile(norm, 95)) if len(norm) else None,
                "position_mae_m": float(np.mean(norm)) if len(norm) else None,
                "max_error_m": float(np.max(norm)) if len(norm) else None,
                "bias_xy_m": error[mask].mean(axis=0).tolist() if len(norm) else None,
                "heading_support_count": int(frame_mask.sum()),
                "longitudinal_rmse_m": float(np.sqrt(np.mean(longitudinal**2)))
                if len(longitudinal)
                else None,
                "lateral_rmse_m": float(np.sqrt(np.mean(lateral**2)))
                if len(lateral)
                else None,
            }
        return {
            "counts": {
                "rows": int(selection.sum()),
                "common_observed_support": int(mask.sum()),
                "excluded": int((selection & ~common).sum()),
                "missing_observation": int((selection & ~observed).sum()),
                "observed_uninitialized": int(
                    (selection & observed & ~initialized).sum()
                ),
                "observed_initialized_without_classical": int(
                    (selection & observed & initialized & ~classical_available).sum()
                ),
            },
            "methods": method_scores,
        }

    groups = {}
    for name, values in strata.items():
        values = np.asarray(values, dtype=str)
        if values.shape != (n,):
            raise ValueError("Strata must align with timestamps")
        groups[name] = {
            value: summarize(values == value) for value in sorted(set(values))
        }
    return {"overall": summarize(np.ones(n, dtype=bool)), "strata": groups}


def validate_candidate(candidate_path: Path, acceptance_path: Path, config_path: Path):
    """Verify existing acceptance plus fit/source/data/physical bindings.

    This development entry point refuses any test manifest before reading its
    path or payload. Loading train with validation preserves cross-split checks.
    """
    candidate_path, acceptance_path, config_path = map(
        Path, (candidate_path, acceptance_path, config_path)
    )
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    manifests = candidate["manifests"]
    if not manifests or any(
        item.get("split") not in {"train", "validation"} for item in manifests
    ):
        raise ValueError(
            "Only train/validation manifests may be read; sealed holdout is forbidden"
        )
    accepted = json.loads(acceptance_path.read_text(encoding="utf-8"))
    if accepted.get("status") != "PASS" or any(
        accepted.get("checks", {}).get(key) != "PASS"
        for key in ("fidelity", "provenance", "validation", "runtime_latency")
    ):
        raise ValueError("An accepted PASS checkpoint receipt is required")
    if accepted.get("training_receipt_sha256") != file_digest(candidate_path):
        raise ValueError("Acceptance does not bind this training receipt")
    digest = file_digest(config_path)
    if digest != candidate["config_sha256"] or digest != accepted.get(
        "training_config_sha256", accepted.get("config_sha256")
    ):
        raise ValueError("Exact training config SHA256 is required")
    config = load_benchmark(config_path)
    if config["history"]["lag_seconds"] != 1.0:
        raise ValueError("Formal evaluation requires fixed lag 1 second")
    if candidate.get("architecture") != "RTSNet-1-cv-xy-v1":
        raise ValueError("Unexpected neural architecture")
    checkpoint = (candidate_path.parent / candidate["checkpoint"]["path"]).resolve()
    if not checkpoint.is_relative_to(candidate_path.parent.resolve()):
        raise ValueError("Checkpoint must remain inside its fit directory")
    checkpoint_digest = file_digest(checkpoint)
    if checkpoint_digest != candidate["checkpoint"][
        "sha256"
    ] or checkpoint_digest != accepted.get("checkpoint_sha256"):
        raise ValueError("Checkpoint SHA256 mismatch")
    for path, expected in candidate["source_code_sha256"].items():
        if file_digest(Path(path)) != expected:
            raise ValueError(f"Training source changed: {path}")
    for item in manifests:
        if file_digest(Path(item["path"])) != item["sha256"]:
            raise ValueError("Dataset manifest SHA256 mismatch")
    train, validation = load_training_episodes(
        [item["path"] for item in manifests if item["split"] == "train"],
        [item["path"] for item in manifests if item["split"] == "validation"],
        config_path=config_path,
    )
    physics = candidate["physical_qualification"]
    if file_digest(Path(physics["path"])) != physics["sha256"]:
        raise ValueError("Physics summary SHA256 mismatch")
    _validate_physics_summary((*train, *validation), Path(physics["path"]))
    return config, checkpoint, train, validation


def _physical_axes(episode, estimation):
    """Derive actor-origin speed and heading only from explicit world labels."""
    labels = episode.object_episode.labels
    n = len(labels)
    speed, heading = np.full(n, np.nan), np.full(n, np.nan)
    if not all(label.frame_id == "carla_world_xy_left" for label in labels):
        return speed, heading
    times = np.array([label.measurement_timestamp for label in labels])
    xy = np.array([label.leader_actor_origin_xyyaw[:2] for label in labels])
    if n > 1:
        velocity = np.gradient(xy, times, axis=0)
        speed = np.linalg.norm(velocity, axis=1)
    estimator = ObjectStateEstimator(estimation)
    for index, (observation, label) in enumerate(
        zip(episode.object_episode.observations, labels, strict=True)
    ):
        estimate = estimator.update(observation)
        heading[index] = (
            label.leader_actor_origin_xyyaw[2]
            - label.ego_actor_origin_xyyaw[2]
            + estimate.ego_odometry[2]
        )
    return speed, heading


@torch.no_grad()
def evaluate_episodes(model, episodes, config):
    """Run complete scalar causal sequences, with independent resets per episode."""
    model.eval()
    collected = {
        name: []
        for name in (
            "labels",
            "observed",
            "initialized",
            "classical_available",
            "heading",
            *METHODS,
        )
    }
    strata = {
        name: []
        for name in (
            "physical_source",
            "split",
            "speed",
            "geometry",
            "driving_behavior",
            "map",
            "observation_availability",
        )
    }
    sources = {}
    for episode in episodes:
        if episode.split not in {"train", "validation"}:
            raise ValueError("Sealed test episodes are forbidden")
        history = config["history"]
        output = model.forward_sequence(
            episode.observations_xy.cpu(),
            episode.timestamps_s.cpu(),
            observation_mask=episode.observation_mask.cpu(),
            segments=episode.segments,
            lag_seconds=history["lag_seconds"],
            max_samples=history["max_samples"],
        )
        classical = _classical_positions(
            episode.object_episode,
            config["estimation"],
            lag_seconds=history["lag_seconds"],
            max_samples=history["max_samples"],
        )
        classical_rows = [classical.get(float(t)) for t in episode.timestamps_s]
        n = len(classical_rows)
        speed, heading = _physical_axes(episode, config["estimation"])
        metadata = episode.metadata
        source_id = metadata["source_trajectory_sha256"]
        source_path = Path(metadata["physical_source_manifest"])
        if file_digest(source_path) != metadata["physical_source_manifest_sha256"]:
            raise ValueError("Physical source manifest changed")
        source = json.loads(source_path.read_text(encoding="utf-8"))
        physical = physical_strata(source, speed)
        for name in physical:
            strata[name].extend(physical[name])
        strata["physical_source"].extend([source_id] * n)
        strata["split"].extend([episode.split] * n)
        strata["map"].extend([metadata.get("physical_source_map") or "unknown"] * n)
        mask = episode.observation_mask.cpu().numpy().astype(bool)
        strata["observation_availability"].extend(
            "missing" if not valid else
            "first_or_reacquired" if i == 0 or not mask[i - 1] else
            "continuous_observation"
            for i, valid in enumerate(mask)
        )
        sources[source_id] = {
            "map": metadata.get("physical_source_map"),
            "family": metadata["trajectory_family"],
            "split": episode.split,
            "manifest_sha256": metadata["physical_source_manifest_sha256"],
            "geometry": physical["geometry"][0],
            "driving_behavior": physical["driving_behavior"][0],
        }
        rows = {
            "labels": episode.labels_xy.cpu().numpy(),
            "raw": episode.observations_xy.cpu().numpy(),
            "classical_rts": np.array(
                [row[:2] if row is not None else (0, 0) for row in classical_rows]
            ),
            "rtsnet": output.smoothed[:, :2].cpu().numpy(),
            "observed": episode.observation_mask.cpu().numpy()
            & output.observation_mask.cpu().numpy(),
            "initialized": output.state_mask.cpu().numpy(),
            "classical_available": np.array(
                [row is not None for row in classical_rows]
            ),
            "heading": heading,
        }
        for name, value in rows.items():
            collected[name].append(value)
    if not collected["labels"]:
        raise ValueError("No development episodes selected")
    arrays = {name: np.concatenate(value) for name, value in collected.items()}
    result = summarize_comparison(
        arrays["labels"],
        {name: arrays[name] for name in METHODS},
        observed=arrays["observed"],
        initialized=arrays["initialized"],
        classical_available=arrays["classical_available"],
        strata=strata,
        leader_heading_rad=arrays["heading"],
    )
    if not result["overall"]["counts"]["common_observed_support"]:
        raise ValueError("No common observation-backed historical support")
    return {
        "schema": "rtsnet-stratified-development-v1",
        "scope": "development train/validation only; no heldout or closed-loop claim",
        "final_test_read": False,
        "sequence_backend": "scalar",
        "lag_seconds": config["history"]["lag_seconds"],
        "max_samples": config["history"]["max_samples"],
        "historical_window_convention": "one final release estimate per timestamp; segment tails at last available observation",
        "coordinate_frame": "capture-time estimated-ego odometry anchor, leader actor origin",
        "error_axes": "leader body forward/left, transformed through the same capture ego anchor; world-label rows only",
        "speed_definition": "norm of central world actor-origin position difference over label timestamps; one-sided endpoints",
        "speed_bin_edges_mps": [0, 5, 15],
        "aggregation": "timestamp-weighted including all sensor variants; physical-source counts are separate, not independent sample counts",
        "episode_count": len(episodes),
        "physical_source_count": len(sources),
        "sources": sources,
        **result,
    }


def evaluate_candidate(
    candidate_path, acceptance_path, config_path, *, split="validation"
):
    """Load an accepted CPU checkpoint and evaluate a declared development split."""
    if split not in {"train", "validation", "both"}:
        raise ValueError("Only development train/validation splits are supported")
    config, checkpoint, train, validation = validate_candidate(
        candidate_path, acceptance_path, config_path
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = RTSNet1()
    model.load_state_dict(payload["state_dict"], strict=True)
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Checkpoint contains nonfinite parameters")
    episodes = (
        train
        if split == "train"
        else validation
        if split == "validation"
        else train + validation
    )
    result = evaluate_episodes(model, episodes, config)
    result["provenance"] = {
        "candidate_sha256": file_digest(Path(candidate_path)),
        "acceptance_sha256": file_digest(Path(acceptance_path)),
        "config_sha256": file_digest(Path(config_path)),
        "checkpoint_sha256": file_digest(checkpoint),
        "evaluator_sha256": file_digest(Path(__file__)),
        "selected_split": split,
        "manifests": [
            {"sha256": file_digest(episode.manifest_path), "split": episode.split}
            for episode in episodes
        ],
    }
    return result
