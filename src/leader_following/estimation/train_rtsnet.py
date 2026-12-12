"""Offline fixed-lag RTSNet preparation and training helpers.

This module only reads validated object episodes and never imports CARLA,
perception, or controller code. Training is an explicit call; importing this
module has no filesystem or accelerator side effects.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from leader_following.config import file_digest, load_benchmark
from leader_following.estimation.history_smoothing import (
    CVHistorySmoother,
)
from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.evaluation.history_calibration import (
    align_labels_to_estimator_odometry,
)
from leader_following.evaluation.object_dataset import (
    ObjectEpisode,
    load_object_dataset,
)
from leader_following.models.rtsnet import RTSNet1
from leader_following.models import rtsnet as rtsnet_module


@dataclass(frozen=True, slots=True)
class PreparedEpisode:
    manifest_path: Path
    split: str
    metadata: dict
    timestamps_s: torch.Tensor
    observations_xy: torch.Tensor
    observation_mask: torch.Tensor
    labels_xy: torch.Tensor
    segments: tuple[tuple[int, int | str | None, int], ...]
    object_episode: ObjectEpisode


def load_training_episodes(
    train_manifests,
    validation_manifests,
    *,
    config_path: Path,
) -> tuple[tuple[PreparedEpisode, ...], tuple[PreparedEpisode, ...]]:
    """Load only explicitly assigned train/validation episodes after hash checks."""

    train_paths = tuple(Path(path).resolve() for path in train_manifests)
    validation_paths = tuple(Path(path).resolve() for path in validation_manifests)
    if not train_paths or not validation_paths:
        raise ValueError("At least one train and one validation manifest are required")
    if len(set(train_paths + validation_paths)) != len(train_paths) + len(
        validation_paths
    ):
        raise ValueError("A manifest cannot appear more than once or in both splits")

    roles = [(path, "train") for path in train_paths] + [
        (path, "validation") for path in validation_paths
    ]
    for path, expected_split in roles:
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Could not read {expected_split} manifest {path}"
            ) from error
        actual_split = metadata.get("split") if isinstance(metadata, dict) else None
        if actual_split != expected_split:
            raise ValueError(
                f"Expected {expected_split} split manifest, got {actual_split!r}: {path}"
            )

    # This loader verifies the benchmark binding, manifest structure, every
    # payload hash, and that route families/source trajectories never cross
    # train and validation.
    episodes = load_object_dataset(
        train_paths + validation_paths, config_path=Path(config_path)
    )
    config = load_benchmark(Path(config_path))
    prepared = [
        _prepare_episode(path, episode, config["estimation"])
        for (path, _), episode in zip(roles, episodes, strict=True)
    ]
    train = tuple(row for row in prepared if row.split == "train")
    validation = tuple(row for row in prepared if row.split == "validation")
    if len(train) != len(train_paths) or len(validation) != len(validation_paths):
        raise ValueError("Loaded manifest split assignments changed during validation")
    return train, validation


def _prepare_episode(
    manifest_path: Path, episode: ObjectEpisode, estimation_config: dict
) -> PreparedEpisode:
    labels_xy, _, _ = align_labels_to_estimator_odometry(episode, estimation_config)
    estimator = ObjectStateEstimator(estimation_config)
    observed_xy, valid, times, segments = [], [], [], []
    for observation in episode.observations:
        estimate = estimator.update(observation)
        position = estimate.raw.position_xy_m
        observed_xy.append((0.0, 0.0) if position is None else position)
        valid.append(position is not None)
        times.append(observation.ego.timestamp)
        segments.append(
            (
                estimate.raw.odometry_epoch,
                estimate.raw.target_id,
                estimate.raw.acquisition_id,
            )
        )
    labels = np.asarray(labels_xy, dtype=np.float32)
    times_array = np.asarray(times, dtype=np.float64)
    if (
        labels.shape != (len(times), 2)
        or not np.isfinite(labels).all()
        or not np.isfinite(times_array).all()
        or (np.diff(times_array) <= 0).any()
    ):
        raise ValueError("Training labels and timestamps must be finite and aligned")
    return PreparedEpisode(
        manifest_path,
        episode.metadata["split"],
        episode.metadata,
        torch.tensor(times, dtype=torch.float64),
        torch.tensor(observed_xy, dtype=torch.float32),
        torch.tensor(valid, dtype=torch.bool),
        torch.from_numpy(labels),
        tuple(segments),
        episode,
    )


def _validate_physics_summary(episodes, summary_path: Path) -> dict:
    try:
        summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read physics summary {summary_path}") from error
    if (
        not isinstance(summary, dict)
        or summary.get("status") != "PASS"
        or summary.get("final_test_capture_started") is not False
    ):
        raise ValueError("Training requires a PASS train/validation physics summary")
    qualified = summary.get("qualified_sources")
    if not isinstance(qualified, list) or not qualified:
        raise ValueError("Physics summary must list qualified_sources")
    by_trajectory = {}
    for source in qualified:
        if not isinstance(source, dict):
            raise ValueError("Invalid qualified source entry in physics summary")
        trajectory = source.get("source_trajectory_sha256")
        if not isinstance(trajectory, str) or not trajectory:
            raise ValueError("Qualified source is missing trajectory hash")
        if trajectory in by_trajectory:
            raise ValueError("Physics summary repeats a qualified source trajectory")
        by_trajectory[trajectory] = source

    validated = []
    for episode in episodes:
        metadata = episode.metadata
        trajectory = metadata["source_trajectory_sha256"]
        source = by_trajectory.get(trajectory)
        if source is None or source.get("status") != "PASS":
            raise ValueError(f"No PASS physical qualification for source {trajectory}")
        expected_fields = {
            "source_geometry_sha256": metadata.get("physical_source_geometry_sha256"),
            "physics_receipt_sha256": metadata.get(
                "physical_source_physics_receipt_sha256"
            ),
            "map": metadata.get("physical_source_map"),
            "split": episode.split,
            "family_id": metadata.get("trajectory_family"),
            "route_sha256": metadata.get("physical_source_route_sha256"),
        }
        if (
            metadata.get("physical_source_quality_status") != "PASS"
            or metadata.get("physical_source_split") != episode.split
            or metadata.get("physical_source_family_id")
            != metadata.get("trajectory_family")
            or metadata.get("physical_source_trajectory_sha256") != trajectory
            or metadata.get("physical_source_geometry_sha256")
            != metadata.get("source_sha256", {}).get("geometry")
            or any(source.get(key) != value for key, value in expected_fields.items())
        ):
            raise ValueError(
                f"Physical source provenance does not match episode {metadata['episode']}"
            )
        source_manifest_path = Path(metadata.get("physical_source_manifest", ""))
        if not source_manifest_path.is_file():
            raise ValueError("Qualified physical source manifest is missing")
        source_manifest_digest = file_digest(source_manifest_path)
        if source_manifest_digest != metadata.get("physical_source_manifest_sha256"):
            raise ValueError("Physical source manifest SHA256 mismatch")
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        source_geometry_path = source_manifest_path.with_name("truth.jsonl.gz")
        if (
            not source_geometry_path.is_file()
            or file_digest(source_geometry_path)
            != (expected_fields["source_geometry_sha256"])
        ):
            raise ValueError("Physical source geometry SHA256 mismatch")
        if (
            source_manifest.get("status") != "PASS"
            or source_manifest.get("source_trajectory_sha256") != trajectory
            or source_manifest.get("split") != episode.split
            or source_manifest.get("family_id")
            != metadata.get("physical_source_family_id")
            or source_manifest.get("map") != expected_fields["map"]
            or source_manifest.get("route_sha256") != expected_fields["route_sha256"]
            or source_manifest.get("files", {}).get("truth.jsonl.gz", {}).get("sha256")
            != expected_fields["source_geometry_sha256"]
            or source_manifest.get("provenance", {}).get("physics_receipt_sha256")
            != expected_fields["physics_receipt_sha256"]
        ):
            raise ValueError("Physical source manifest does not match qualified source")
        validated.append(
            {
                "source_trajectory_sha256": trajectory,
                "source_geometry_sha256": expected_fields["source_geometry_sha256"],
                "physics_receipt_sha256": expected_fields["physics_receipt_sha256"],
                "physical_source_manifest": str(source_manifest_path.resolve()),
                "physical_source_manifest_sha256": source_manifest_digest,
                "split": episode.split,
                "family_id": metadata["trajectory_family"],
                "map": expected_fields["map"],
            }
        )
    return {
        "path": str(Path(summary_path).resolve()),
        "sha256": file_digest(Path(summary_path)),
        "qualified_sources": validated,
    }


def _bounded_prefix_counts(episodes, row_limit: int) -> tuple[int, ...]:
    if row_limit < len(episodes):
        raise ValueError(
            "max_training_rows must include at least one row per train episode"
        )
    counts = [0] * len(episodes)
    remaining = row_limit
    while remaining:
        progressed = False
        for index, episode in enumerate(episodes):
            if counts[index] < len(episode.timestamps_s):
                counts[index] += 1
                remaining -= 1
                progressed = True
                if not remaining:
                    break
        if not progressed:
            break
    if not any(counts):
        raise ValueError("No training rows selected")
    return tuple(counts)


def _prefix_episode(episode: PreparedEpisode, count: int) -> PreparedEpisode:
    return PreparedEpisode(
        episode.manifest_path,
        episode.split,
        episode.metadata,
        episode.timestamps_s[:count],
        episode.observations_xy[:count],
        episode.observation_mask[:count],
        episode.labels_xy[:count],
        episode.segments[:count],
        episode.object_episode,
    )


def _initialize_from_shared_estimation(
    model: RTSNet1, estimation: dict, episodes
) -> dict:
    """Initialize gain heads from the same shared configured CV KF/RTS model."""

    q = float(estimation["acceleration_spectral_density"])
    r = np.diag(
        [estimation["measurement_variance_x"], estimation["measurement_variance_y"]]
    )
    dts = [
        float(right - left)
        for episode in episodes
        for left, right in zip(
            episode.timestamps_s[:-1].tolist(), episode.timestamps_s[1:].tolist()
        )
    ]
    if not dts:
        raise ValueError("Gain initialization requires at least one train interval")
    dt = float(np.median(dts))
    transition = np.eye(4)
    transition[:2, 2:] = dt * np.eye(2)
    process = q * np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2))
    observation = np.zeros((2, 4))
    observation[:, :2] = np.eye(2)
    covariance = np.diag(
        [
            r[0, 0],
            r[1, 1],
            estimation["initial_velocity_variance"],
            estimation["initial_velocity_variance"],
        ]
    )
    gain = None
    predicted_covariance = None
    for _ in range(2000):
        predicted_covariance = transition @ covariance @ transition.T + process
        cross = predicted_covariance @ observation.T
        innovation_covariance = observation @ cross + r
        gain = np.linalg.solve(innovation_covariance, cross.T).T
        residual = np.eye(4) - gain @ observation
        updated = residual @ predicted_covariance @ residual.T + gain @ r @ gain.T
        updated = (updated + updated.T) / 2
        if np.max(np.abs(updated - covariance)) < 1e-12:
            covariance = updated
            break
        covariance = updated
    assert gain is not None and predicted_covariance is not None
    cross_covariance = covariance @ transition.T
    smoother_gain = np.linalg.solve(predicted_covariance, cross_covariance.T).T
    with torch.no_grad():
        model.FC2[-1].weight.zero_()
        model.FC2[-1].bias.copy_(
            torch.as_tensor(
                gain.reshape(-1),
                device=model.FC2[-1].bias.device,
                dtype=model.FC2[-1].bias.dtype,
            )
        )
        model.FC1_bw[-1].weight.zero_()
        model.FC1_bw[-1].bias.copy_(
            torch.as_tensor(
                smoother_gain.reshape(-1),
                device=model.FC1_bw[-1].bias.device,
                dtype=model.FC1_bw[-1].bias.dtype,
            )
        )
    return {
        "method": "shared_config_constant_CV_KF_RTS_gain_heads",
        "shared_estimation_config": {
            key: estimation[key]
            for key in (
                "acceleration_spectral_density",
                "measurement_variance_x",
                "measurement_variance_y",
                "initial_velocity_variance",
            )
        },
        "acceleration_spectral_density": q,
        "measurement_covariance_m2": r.tolist(),
        "initialization_dt_median_s": dt,
        "filter_gain": gain.tolist(),
        "smoother_gain": smoother_gain.tolist(),
        "final_gain_head_weights_zeroed": True,
    }


def _sequence_output(
    model,
    episode: PreparedEpisode,
    *,
    lag_seconds,
    max_samples,
    device,
    sequence_backend="scalar",
    usage=None,
):
    if sequence_backend == "batched_windows":
        from leader_following.models.rtsnet_training import (
            forward_sequence_batched_windows,
        )

        return forward_sequence_batched_windows(
            model,
            episode.observations_xy.to(device),
            episode.timestamps_s.to(device),
            observation_mask=episode.observation_mask.to(device),
            segments=episode.segments,
            lag_seconds=lag_seconds,
            max_samples=max_samples,
            usage=usage,
        )
    if sequence_backend != "scalar":
        raise ValueError("sequence_backend must be scalar or batched_windows")
    output = model.forward_sequence(
        episode.observations_xy.to(device),
        episode.timestamps_s.to(device),
        observation_mask=episode.observation_mask.to(device),
        segments=episode.segments,
        lag_seconds=lag_seconds,
        max_samples=max_samples,
    )
    if usage is not None:
        reference = _usage(
            episode, output, lag_seconds=lag_seconds, max_samples=max_samples
        )
        usage.clear()
        usage.update(
            scalar_window_calls=reference["causal_windows"],
            scalar_window_rows=reference["causal_window_rows"],
            backward_steps=reference["causal_window_rows"]
            - reference["causal_windows"],
            maximum_smoothing_window_rows=reference["maximum_smoothing_window_rows"],
        )
    return output


def _classical_positions(episode, estimation_config, *, lag_seconds, max_samples):
    smoother = CVHistorySmoother(
        lag_seconds,
        estimation_config["acceleration_spectral_density"],
        (
            (estimation_config["measurement_variance_x"], 0.0),
            (0.0, estimation_config["measurement_variance_y"]),
        ),
        estimation_config["initial_velocity_variance"],
        max_samples,
    )
    estimator = ObjectStateEstimator(estimation_config)
    positions = {}
    for observation in episode.observations:
        estimate = estimator.update(observation)
        retained = smoother.update(estimate.raw)
        for row in (*smoother.released, *retained):
            positions[row.timestamp_s] = row.smoothed_state
    return positions


def _position_rmse(
    predicted: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
) -> float:
    if not bool(mask.any()):
        raise ValueError("No labeled timestamps have a valid estimated state")
    errors = predicted[mask, :2] - labels[mask]
    return float(
        torch.sqrt(torch.mean(torch.sum(errors.square(), dim=1))).detach().cpu()
    )


def _classical_validation_tensors(episode, estimation_config, *, lag_seconds, max_samples, device):
    classical = _classical_positions(
        _episode_for_classical(episode), estimation_config,
        lag_seconds=lag_seconds, max_samples=max_samples,
    )
    rows = [classical.get(float(t)) for t in episode.timestamps_s]
    return (
        torch.tensor([row is not None for row in rows], dtype=torch.bool, device=device),
        torch.tensor([row or (0., 0., 0., 0.) for row in rows],
                     dtype=torch.float32, device=device),
    )


@dataclass(frozen=True)
class _ClassicalValidationCache:
    episodes: tuple
    settings: tuple
    tensors: tuple


def _build_classical_validation_cache(
    episodes, estimation_config, *, lag_seconds, max_samples, device
):
    """Cache only the fixed comparator, never learned predictions or gradients."""
    episodes = tuple(episodes)
    settings = (json.dumps(estimation_config, sort_keys=True), lag_seconds,
                max_samples, str(device))
    tensors = tuple(
        _classical_validation_tensors(
            episode, estimation_config, lag_seconds=lag_seconds,
            max_samples=max_samples, device=device,
        ) for episode in episodes
    )
    return _ClassicalValidationCache(episodes, settings, tensors)


def _evaluate(
    model,
    episodes,
    estimation_config,
    *,
    lag_seconds,
    max_samples,
    device,
    sequence_backend="scalar",
    classical_cache=None,
):
    episodes = tuple(episodes)
    if classical_cache is not None:
        settings = (json.dumps(estimation_config, sort_keys=True), lag_seconds,
                    max_samples, str(device))
        if (classical_cache.settings != settings
                or len(classical_cache.episodes) != len(episodes)
                or any(a is not b for a, b in zip(classical_cache.episodes, episodes))):
            raise ValueError("Classical validation cache inputs changed")
    model.eval()
    learned_errors, classical_errors = [], []
    observed_support_count = 0
    invalid_measurement_count = 0
    uninitialized_count = 0
    episode_usage = []
    with torch.no_grad():
        for episode_index, episode in enumerate(episodes):
            backend_usage = {}
            output = _sequence_output(
                model,
                episode,
                lag_seconds=lag_seconds,
                max_samples=max_samples,
                device=device,
                sequence_backend=sequence_backend,
                usage=backend_usage,
            )
            labels = episode.labels_xy.to(device)
            episode_usage.append(
                {
                    "episode": episode.metadata["episode"],
                    **_usage(
                        episode,
                        output,
                        lag_seconds=lag_seconds,
                        max_samples=max_samples,
                    ),
                    "backend_execution": {
                        "sequence_backend": sequence_backend,
                        **backend_usage,
                    },
                }
            )
            observed_mask = output.state_mask & output.observation_mask
            observed_support_count += int(observed_mask.sum().cpu())
            invalid_measurement_count += int(
                (output.state_mask & ~output.observation_mask).sum().cpu()
            )
            uninitialized_count += int((~output.state_mask).sum().cpu())
            classical_mask, classical_states = (
                classical_cache.tensors[episode_index] if classical_cache is not None
                else _classical_validation_tensors(
                    episode, estimation_config, lag_seconds=lag_seconds,
                    max_samples=max_samples, device=device,
                )
            )
            common_mask = observed_mask & classical_mask
            if common_mask.any():
                learned_errors.append(
                    (output.smoothed[common_mask, :2] - labels[common_mask])
                    .square()
                    .sum(dim=1)
                )
                classical_errors.append(
                    (classical_states[common_mask, :2] - labels[common_mask])
                    .square()
                    .sum(dim=1)
                )
    if not learned_errors:
        raise ValueError("Validation has no labeled positions")
    learned_mse = float(torch.cat(learned_errors).mean().sqrt().cpu())
    classical_mse = (
        float(torch.cat(classical_errors).mean().sqrt().cpu())
        if classical_errors
        else None
    )
    return {
        "sequence_backend": sequence_backend,
        "historical_position_rmse_m": learned_mse,
        "matched_classical_cv_rts_rmse_m": classical_mse,
        "common_observed_support_count": sum(len(rows) for rows in classical_errors),
        "learned_position_count": sum(len(rows) for rows in learned_errors),
        "observed_support_count": observed_support_count,
        "prediction_only_count": invalid_measurement_count,
        "uninitialized_count": uninitialized_count,
        "rows_consumed": sum(row["rows_consumed"] for row in episode_usage),
        "missing_observation_count": sum(
            row["missing_observations"] for row in episode_usage
        ),
        "excluded_from_primary_metrics": sum(
            row["rows_consumed"] for row in episode_usage
        )
        - sum(len(rows) for rows in learned_errors),
        "per_episode": episode_usage,
    }


def _episode_for_classical(prepared: PreparedEpisode) -> ObjectEpisode:
    return prepared.object_episode


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_write(path: Path, writer) -> None:
    """Publish one complete file, retaining the prior version on write failure."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict) -> None:
    encoded = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    _atomic_write(path, lambda stream: stream.write(encoded))


def _save_checkpoint(path: Path, payload: dict) -> None:
    _atomic_write(path, lambda stream: torch.save(payload, stream))


def _rng_state(device: str) -> dict:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
    }


def _restore_rng(state: dict, device: str) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["algorithm"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    if device.startswith("cuda"):
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _usage(episode, output, *, lag_seconds, max_samples) -> dict:
    """Count actual masks and reference causal windows, independent of execution backend."""
    initialized = output.state_mask.detach().cpu().tolist()
    observed = output.observation_mask.detach().cpu().tolist()
    records = deque()
    previous_segment = None
    windows = window_rows = maximum_window_rows = segments = 0
    for timestamp, segment, valid in zip(
        episode.timestamps_s.tolist(), episode.segments, initialized, strict=True
    ):
        if segment != previous_segment:
            if records:
                windows += 1
                window_rows += len(records)
            records.clear()
            previous_segment = segment
            segments += int(valid)
        elif valid and not records:
            segments += 1
        if not valid:
            continue
        records.append(timestamp)
        windows += 1
        window_rows += len(records)
        maximum_window_rows = max(maximum_window_rows, len(records))
        while len(records) > max_samples or records[0] < timestamp - lag_seconds:
            records.popleft()
    if records:
        windows += 1
        window_rows += len(records)
    eligible = sum(
        state and measured
        for state, measured in zip(initialized, observed, strict=True)
    )
    return {
        "rows_consumed": len(initialized),
        "eligible_targets": eligible,
        "missing_observations": sum(not value for value in observed),
        "prediction_only": sum(
            state and not measured
            for state, measured in zip(initialized, observed, strict=True)
        ),
        "uninitialized": sum(not value for value in initialized),
        "excluded_from_loss": len(initialized) - eligible,
        "initialized_segments": segments,
        "causal_windows": windows,
        "causal_window_rows": window_rows,
        "maximum_smoothing_window_rows": maximum_window_rows,
    }


def train_rtsnet(
    train_manifests,
    validation_manifests,
    *,
    config_path: Path,
    physics_summary: Path,
    output_dir: Path,
    max_training_rows: int | None = None,
    epochs: int = 75,
    learning_rate: float = 1e-4,
    patience: int = 10,
    seed: int = 276,
    lag_seconds: float = 1.0,
    max_samples: int = 256,
    device: str = "cuda",
    sequence_backend: str = "scalar",
    resume: bool = False,
) -> dict:
    """Fit complete causal episodes; resume only an identical, locally recorded run.

    ``last.pt`` commits after each episode and validation. A process interruption
    inside an episode replays only that episode from its committed RNG state.
    The epoch budget is part of run identity, not a new budget on each resume.
    """
    invocation_started = time.perf_counter()
    if sequence_backend not in ("scalar", "batched_windows"):
        raise ValueError("sequence_backend must be scalar or batched_windows")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(patience) is not int or patience < 1:
        raise ValueError("patience must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not np.isfinite(lag_seconds) or lag_seconds < 0:
        raise ValueError("lag_seconds must be finite and nonnegative")
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    if max_training_rows is not None and (
        type(max_training_rows) is not int or max_training_rows < 1
    ):
        raise ValueError("max_training_rows must be None or a positive integer")
    destination = Path(output_dir).resolve()
    if not resume and destination.exists():
        raise FileExistsError(f"Training destination already exists: {destination}")
    if resume and not (destination / "run.json").is_file():
        raise ValueError("Resume requires an existing run identity and last.pt")
    if device == "auto":
        # Complete-data mode never silently falls back to CPU.
        device = (
            "cuda" if max_training_rows is None or torch.cuda.is_available() else "cpu"
        )
    if torch.device(device).type not in ("cpu", "cuda"):
        raise ValueError("Training device must be cpu or cuda")
    use_cuda = device.startswith("cuda")
    if use_cuda and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if use_cuda:
        device = (
            str(torch.device("cuda", torch.cuda.current_device()))
            if device == "cuda"
            else str(torch.device(device))
        )
    train_episodes, validation_episodes = load_training_episodes(
        train_manifests, validation_manifests, config_path=config_path
    )
    physics_provenance = _validate_physics_summary(
        (*train_episodes, *validation_episodes), Path(physics_summary)
    )
    train_rows_available = sum(len(episode.timestamps_s) for episode in train_episodes)
    independent_source_spans = {
        episode.metadata["source_trajectory_sha256"]: float(
            episode.timestamps_s[-1] - episode.timestamps_s[0]
        )
        for episode in train_episodes
    }
    train_counts = (
        tuple(len(episode.timestamps_s) for episode in train_episodes)
        if max_training_rows is None
        else _bounded_prefix_counts(train_episodes, max_training_rows)
    )
    selected = tuple(
        _prefix_episode(episode, count)
        for episode, count in zip(train_episodes, train_counts, strict=True)
    )
    config = load_benchmark(Path(config_path))
    root = Path(__file__).resolve().parents[3]
    source_files = (
        Path(__file__).resolve(),
        Path(rtsnet_module.__file__).resolve(),
        root / "scripts" / "train_rtsnet.py",
        *(
            root / "src" / "leader_following" / name
            for name in (
                "config.py",
                "runtime.py",
                "estimation/object_state.py",
                "estimation/history_smoothing.py",
                "evaluation/object_dataset.py",
                "evaluation/history_calibration.py",
                "sensors/virtual_mobileye.py",
            )
        ),
    )
    if sequence_backend == "batched_windows":
        source_files += (
            root / "src" / "leader_following" / "models" / "rtsnet_training.py",
        )
    manifests = [
        {
            "path": str(ep.manifest_path),
            "sha256": file_digest(ep.manifest_path),
            "split": ep.split,
        }
        for ep in (*train_episodes, *validation_episodes)
    ]
    source_hashes = {str(path): file_digest(path) for path in source_files}
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": device,
        "cuda_version": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(torch.device(device))
        if use_cuda
        else None,
        "cuda_device_count": torch.cuda.device_count() if use_cuda else 0,
        "cuda_capability": list(torch.cuda.get_device_capability(torch.device(device)))
        if use_cuda
        else None,
        "cudnn_version": torch.backends.cudnn.version() if use_cuda else None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if use_cuda
        else None,
        "parameter_dtype": "torch.float32",
        "autocast": False,
        "tf32": False,
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
    }
    settings = {
        "sequence_backend": sequence_backend,
        "epochs": epochs,
        "patience": patience,
        "seed": seed,
        "learning_rate": learning_rate,
        "lag_seconds": lag_seconds,
        "max_samples": max_samples,
        "max_training_rows": max_training_rows,
    }
    identity = {
        "schema": "rtsnet-resumable-run-v1",
        "settings": settings,
        "config_sha256": file_digest(Path(config_path)),
        "manifests": manifests,
        "physical_qualification": physics_provenance,
        "source_code_sha256": source_hashes,
        "environment": environment,
    }
    if resume:
        recorded_identity = json.loads(
            (destination / "run.json").read_text(encoding="utf-8")
        )
        if recorded_identity != identity:
            raise ValueError(
                "Resume run identity mismatch: settings, config, data, code or environment changed"
            )
        archived_config = destination / "config.toml"
        if (
            not archived_config.is_file()
            or file_digest(archived_config) != identity["config_sha256"]
        ):
            raise ValueError("Resume archived configuration is missing or changed")
        state = torch.load(
            destination / "last.pt", map_location="cpu", weights_only=True
        )
        if state.get("identity") != identity:
            raise ValueError("Resume checkpoint identity mismatch")
    else:
        destination.mkdir(parents=True, exist_ok=False)
        config_bytes = Path(config_path).read_bytes()
        if hashlib.sha256(config_bytes).hexdigest() != identity["config_sha256"]:
            raise ValueError("Training configuration changed during preparation")
        (destination / "config.toml").write_bytes(config_bytes)
        _write_json(destination / "run.json", identity)
        state = {
            "identity": identity,
            "completed_epochs": 0,
            "next_episode": 0,
            "epoch_loss_sum": 0.0,
            "epoch_target_count": 0,
            "epoch_usage": [],
            "training_history": [],
            "validation_history": [],
            "epoch_metrics": [],
            "best_epoch": None,
            "best_score": None,
            "best_state_dict": None,
            "epochs_without_improvement": 0,
            "stop_reason": None,
            "execution": {
                "backward_calls": 0,
                "optimizer_steps": 0,
                "training_rows_consumed": 0,
                "supervised_targets_consumed": 0,
                "causal_windows_consumed": 0,
                "causal_window_rows_consumed": 0,
                "training_step_seconds": 0.0,
                "validation_seconds": 0.0,
                "wall_seconds": 0.0,
                "cuda_peak_allocated_bytes": 0 if use_cuda else None,
                "cuda_peak_reserved_bytes": 0 if use_cuda else None,
                "timing_cuda_synchronized": use_cuda,
                "first_optimizer_step": None,
                "backend_execution": {"sequence_backend": sequence_backend},
                "device": device,
                "parameter_dtype": "torch.float32",
            },
            "per_episode_usage": [None] * len(selected),
        }
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    model = RTSNet1().to(device=device, dtype=torch.float32)
    gain_initialization = _initialize_from_shared_estimation(
        model, config["estimation"], train_episodes
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if resume:
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        _restore_rng(state["rng"], device)
    session_start = invocation_started
    previous_wall_seconds = state["execution"]["wall_seconds"]
    if resume and (destination / "receipt.json").is_file():
        previous_receipt = json.loads(
            (destination / "receipt.json").read_text(encoding="utf-8")
        )
        previous_wall_seconds = max(
            previous_wall_seconds, previous_receipt["execution"]["wall_seconds"]
        )
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    def synchronize():
        if use_cuda:
            torch.cuda.synchronize(device)

    def event(name, **details):
        with (destination / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": name, **details}, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def update_timing():
        state["execution"]["wall_seconds"] = (
            previous_wall_seconds + time.perf_counter() - session_start
        )
        if use_cuda:
            for key, measure in (
                ("cuda_peak_allocated_bytes", torch.cuda.max_memory_allocated),
                ("cuda_peak_reserved_bytes", torch.cuda.max_memory_reserved),
            ):
                state["execution"][key] = max(state["execution"][key], measure(device))

    def commit_last():
        synchronize()
        update_timing()
        state["state_dict"] = model.state_dict()
        state["optimizer_state_dict"] = optimizer.state_dict()
        state["rng"] = _rng_state(device)
        _save_checkpoint(destination / "last.pt", state)

    def export_best():
        if state["best_state_dict"] is None:
            return
        payload = {
            "architecture": "RTSNet-1-cv-xy-v1",
            "state_order": ["x", "y", "vx", "vy"],
            "observation_order": ["x", "y"],
            "lag_seconds": lag_seconds,
            "max_samples": max_samples,
            "state_dict": state["best_state_dict"],
            "completed_epochs": state["best_epoch"],
        }
        _save_checkpoint(destination / "best.pt", payload)
        _save_checkpoint(destination / "rtsnet.pt", payload)

    def write_receipt(status):
        update_timing()
        per_episode = [
            {
                "episode": episode.metadata["episode"],
                "manifest_sha256": file_digest(episode.manifest_path),
                "available": len(episode.timestamps_s),
                "selected": count,
                "available_sample_span_s": float(
                    episode.timestamps_s[-1] - episode.timestamps_s[0]
                ),
                "selected_sample_span_s": float(
                    episode.timestamps_s[count - 1] - episode.timestamps_s[0]
                ),
                "excluded_by_cap": len(episode.timestamps_s) - count,
                **(usage or {}),
            }
            for episode, count, usage in zip(
                train_episodes, train_counts, state["per_episode_usage"], strict=True
            )
        ]
        best_validation = (
            state["validation_history"][state["best_epoch"] - 1]
            if state["best_epoch"] is not None
            else None
        )
        receipt = {
            "schema": "rtsnet-training-candidate-v1",
            "status": status,
            "architecture": "RTSNet-1-cv-xy-v1",
            "training": {
                **settings,
                "completed_epochs": state["completed_epochs"],
                "next_episode": state["next_episode"],
                "best_epoch": state["best_epoch"],
                "epochs_without_improvement": state["epochs_without_improvement"],
                "stop_reason": state["stop_reason"],
                "loss": "mean squared historical XY position at initialized observation-backed timestamps",
                "optimizer_update_weighting": "one Adam update per eligible episode, independent of episode length; no pooled-target epoch objective",
                "epoch_loss_aggregation": "target-count-weighted descriptive mean of episode losses evaluated before their respective updates",
                "normalization": "per-feature L2 normalization with epsilon 1e-12; no train-fitted z-score",
                "train_loss_mse_by_epoch": state["training_history"],
                "validation_by_epoch": state["validation_history"],
                "epoch_metrics": state["epoch_metrics"],
                "checkpoint_selection": "minimum independent-validation historical_position_rmse_m",
            },
            "validation": best_validation,
            "physical_qualification": physics_provenance,
            "training_row_coverage": {
                "mode": "complete_trajectories"
                if max_training_rows is None
                else "pilot_prefix_cap",
                "available": train_rows_available,
                "selected_total": sum(train_counts),
                "selection": "complete causal episodes"
                if max_training_rows is None
                else "deterministic round-robin episode prefixes",
                "per_episode": per_episode,
                "independent_physical_trajectories": len(
                    {ep.metadata["source_trajectory_sha256"] for ep in train_episodes}
                ),
                "trajectory_families": len(
                    {ep.metadata["trajectory_family"] for ep in train_episodes}
                ),
                "noisy_streams": len(train_episodes),
                "independent_source_sample_span_s": sum(
                    independent_source_spans.values()
                ),
                "source_sample_spans_s": independent_source_spans,
                "measured_traversals": sum(
                    usage is not None for usage in state["per_episode_usage"]
                ),
                "measured_totals_per_selected_traversal": {
                    key: sum(
                        usage[key]
                        for usage in state["per_episode_usage"]
                        if usage is not None
                    )
                    for key in (
                        "rows_consumed",
                        "eligible_targets",
                        "missing_observations",
                        "prediction_only",
                        "uninitialized",
                        "excluded_from_loss",
                        "causal_windows",
                        "causal_window_rows",
                    )
                },
                "count_semantics": "per_episode counts one selected traversal; execution counts episode progress, with last.pt authoritative after an interrupted checkpoint publish; causal_windows and causal_window_rows describe reference scalar causal windows including initialized arrivals and flushes, while backend_execution reports actual selected-backend work",
            },
            "shared_classical_gain_initialization": gain_initialization,
            "config_sha256": identity["config_sha256"],
            "manifests": manifests,
            "episodes": [
                {
                    "episode": ep.metadata["episode"],
                    "split": ep.split,
                    "trajectory_family": ep.metadata["trajectory_family"],
                    "source_trajectory_sha256": ep.metadata["source_trajectory_sha256"],
                    "sensor_profile_sha256": ep.metadata["sensor_profile_sha256"],
                    "observation_stream_sha256": ep.metadata["files"]["observations"][
                        "sha256"
                    ],
                    "label_stream_sha256": ep.metadata["files"]["labels"]["sha256"],
                }
                for ep in (*train_episodes, *validation_episodes)
            ],
            "source_code_sha256": source_hashes,
            "environment": environment,
            "execution": state["execution"],
            "checkpoint": (
                {"path": "rtsnet.pt", "sha256": file_digest(destination / "rtsnet.pt")}
                if (destination / "rtsnet.pt").is_file()
                else None
            ),
            "resume_checkpoint": {
                "path": "last.pt",
                "sha256": file_digest(destination / "last.pt"),
                "authoritative": True,
                "receipt_progress_authoritative": status != "interrupted",
            },
            "limitations": [
                "Candidate checkpoint only; requires independent fidelity and data gates before runtime use.",
                "No final-test or test manifest was loaded, scored, or included in training.",
                "Resume replays an interrupted episode from the preceding committed episode boundary; last.pt is authoritative.",
                "Interrupted receipt counters may include an episode whose checkpoint publish failed; resume always restores the cursor, optimizer and counters from last.pt.",
            ],
        }
        _write_json(destination / "receipt.json", receipt)
        return receipt

    if not resume:
        commit_last()
    else:
        export_best()  # Recover best/export files if interruption followed the last commit.
    event(
        "resumed" if resume else "started",
        completed_epochs=state["completed_epochs"],
        next_episode=state["next_episode"],
    )
    write_receipt("training")
    try:
        cache_started = time.perf_counter()
        classical_cache = _build_classical_validation_cache(
            validation_episodes, config["estimation"], lag_seconds=lag_seconds,
            max_samples=max_samples, device=device,
        )
        state["execution"]["classical_validation_cache_build_seconds"] = (
            time.perf_counter() - cache_started
        )
        while state["completed_epochs"] < epochs and state["stop_reason"] is None:
            epoch_started = time.perf_counter()
            epoch_timing_complete = state["next_episode"] == 0
            model.train()
            epoch_number = state["completed_epochs"] + 1
            for index in range(state["next_episode"], len(selected)):
                episode = selected[index]
                synchronize()
                started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                backend_usage = {}
                output = _sequence_output(
                    model,
                    episode,
                    lag_seconds=lag_seconds,
                    max_samples=max_samples,
                    device=device,
                    sequence_backend=sequence_backend,
                    usage=backend_usage,
                )
                labels = episode.labels_xy.to(device)
                loss_mask = output.state_mask & output.observation_mask
                usage = _usage(
                    episode, output, lag_seconds=lag_seconds, max_samples=max_samples
                )
                target_count = usage["eligible_targets"]
                loss_value = None
                if target_count:
                    loss = F.mse_loss(output.smoothed[loss_mask, :2], labels[loss_mask])
                    if not torch.isfinite(loss):
                        raise ValueError(
                            "Training produced nonfinite historical-position loss"
                        )
                    loss_value = float(loss.detach().cpu())
                    if loss.requires_grad:
                        loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), max_norm=10.0, error_if_nonfinite=True
                        )
                        first_step = state["execution"]["first_optimizer_step"] is None
                        before = (
                            [p.detach().clone() for p in model.parameters()]
                            if first_step
                            else None
                        )
                        optimizer.step()
                        state["execution"]["backward_calls"] += 1
                        state["execution"]["optimizer_steps"] += 1
                        if first_step:
                            changed = sum(
                                not torch.equal(previous, current)
                                for previous, current in zip(
                                    before, model.parameters(), strict=True
                                )
                            )
                            state["execution"]["first_optimizer_step"] = {
                                "epoch": epoch_number,
                                "episode_index": index,
                                "loss_mse": loss_value,
                                "gradient_norm_before_clip": float(
                                    grad_norm.detach().cpu()
                                ),
                                "changed_parameter_tensors": changed,
                                "parameter_tensors": len(before),
                                "all_parameters_fp32": all(
                                    p.dtype == torch.float32 for p in model.parameters()
                                ),
                                "optimizer_state_initialized": bool(optimizer.state),
                            }
                    state["epoch_loss_sum"] += loss_value * target_count
                    state["epoch_target_count"] += target_count
                synchronize()
                step_seconds = time.perf_counter() - started
                usage = {
                    **usage,
                    "episode": episode.metadata["episode"],
                    "training_seconds": step_seconds,
                    "backend_execution": {
                        "sequence_backend": sequence_backend,
                        **backend_usage,
                    },
                }
                state["epoch_usage"].append(usage)
                state["per_episode_usage"][index] = usage
                execution = state["execution"]
                execution["training_step_seconds"] += step_seconds
                execution["training_rows_consumed"] += usage["rows_consumed"]
                execution["supervised_targets_consumed"] += target_count
                execution["causal_windows_consumed"] += usage["causal_windows"]
                execution["causal_window_rows_consumed"] += usage["causal_window_rows"]
                backend_total = execution["backend_execution"]
                for key, value in backend_usage.items():
                    if key == "maximum_smoothing_window_rows":
                        backend_total[key] = max(backend_total.get(key, 0), value)
                    else:
                        backend_total[key] = backend_total.get(key, 0) + value
                state["next_episode"] = index + 1
                commit_last()
                event(
                    "episode_completed",
                    epoch=epoch_number,
                    episode_index=index,
                    loss_mse=loss_value,
                    seconds=step_seconds,
                    usage=usage,
                )
                write_receipt("training")
                del output, labels
            if not state["epoch_target_count"]:
                raise ValueError("No training episode produced a valid position loss")
            if not state["execution"]["optimizer_steps"]:
                raise ValueError(
                    "No training episode produced a differentiable optimizer update"
                )
            synchronize()
            started = time.perf_counter()
            validation = _evaluate(
                model,
                validation_episodes,
                config["estimation"],
                lag_seconds=lag_seconds,
                max_samples=max_samples,
                device=device,
                sequence_backend=sequence_backend,
                classical_cache=classical_cache,
            )
            synchronize()
            validation_seconds = time.perf_counter() - started
            update_timing()
            score = validation["historical_position_rmse_m"]
            if not np.isfinite(score):
                raise ValueError(
                    "Validation produced nonfinite historical-position RMSE"
                )
            improved = state["best_score"] is None or score < state["best_score"]
            state["training_history"].append(
                state["epoch_loss_sum"] / state["epoch_target_count"]
            )
            state["validation_history"].append(validation)
            state["execution"]["validation_seconds"] += validation_seconds
            state["epoch_metrics"].append(
                {
                    "epoch": epoch_number,
                    "train_loss_mse": state["training_history"][-1],
                    "validation": validation,
                    "validation_seconds": validation_seconds,
                    "train_usage": state["epoch_usage"],
                    "training_seconds": sum(
                        row["training_seconds"] for row in state["epoch_usage"]
                    ),
                    "cuda_peak_allocated_bytes": state["execution"][
                        "cuda_peak_allocated_bytes"
                    ],
                    "cuda_peak_reserved_bytes": state["execution"][
                        "cuda_peak_reserved_bytes"
                    ],
                }
            )
            state["completed_epochs"] = epoch_number
            state["next_episode"] = 0
            state["epoch_loss_sum"] = 0.0
            state["epoch_target_count"] = 0
            state["epoch_usage"] = []
            if improved:
                state["best_score"] = score
                state["best_epoch"] = epoch_number
                state["best_state_dict"] = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                state["epochs_without_improvement"] = 0
            else:
                state["epochs_without_improvement"] += 1
            if state["epochs_without_improvement"] >= patience:
                state["stop_reason"] = "early_stopping"
            elif epoch_number == epochs:
                state["stop_reason"] = "epoch_budget"
            commit_last()
            if improved:
                export_best()
            write_receipt("training")
            update_timing()
            event(
                "epoch_completed",
                epoch=epoch_number,
                train_loss_mse=state["training_history"][-1],
                validation=validation,
                improved=improved,
                epoch_seconds=time.perf_counter() - epoch_started,
                epoch_timing_complete=epoch_timing_complete,
                validation_seconds=validation_seconds,
                wall_seconds=state["execution"]["wall_seconds"],
                learning_rate=optimizer.param_groups[0]["lr"],
                best_epoch=state["best_epoch"],
                epochs_without_improvement=state["epochs_without_improvement"],
                early_stopping_patience=patience,
                cuda_peak_allocated_bytes=state["execution"]["cuda_peak_allocated_bytes"],
                cuda_peak_reserved_bytes=state["execution"]["cuda_peak_reserved_bytes"],
            )
    except BaseException as error:
        event(
            "interrupted",
            error_type=type(error).__name__,
            error=str(error),
            completed_epochs=state["completed_epochs"],
            next_episode=state["next_episode"],
        )
        write_receipt("interrupted")
        raise
    export_best()
    event(
        "completed",
        completed_epochs=state["completed_epochs"],
        stop_reason=state["stop_reason"],
    )
    return write_receipt("candidate_pending_root_fidelity_validation")
