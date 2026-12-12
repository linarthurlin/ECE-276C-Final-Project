"""Training backend that batches independent, exact fixed-lag backward windows.

The forward filter remains ordered across each complete identity segment. Only
backward passes are batched: every window starts from the learned backward
priors, sees the same records as the streaming implementation, and contributes
only its released rows (or the final retained tail). No state is detached.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from .rtsnet import (
    OBSERVATION_DIM,
    STATE_DIM,
    RTSNet1,
    RTSNetSequenceOutput,
    constant_velocity_transition,
    normalize_feature,
)


@dataclass(frozen=True, slots=True)
class _Window:
    indices: tuple[int, ...]
    released: int


def _smoother_gain_batched(
    model: RTSNet1,
    features: tuple[Tensor, Tensor, Tensor],
    hidden: dict[str, Tensor],
) -> tuple[Tensor, dict[str, Tensor]]:
    """RTSNet1.smoother_gain equations with an explicit independent batch axis."""

    b1, b2, b3 = (normalize_feature(feature) for feature in features)
    fc3 = model.FC3_bw(b2)
    q_out, q_hidden = model.GRU_Q_bw(fc3.unsqueeze(0), hidden["q_bw"])
    fc4 = model.FC4_bw(torch.cat((b1, b3), dim=-1))
    sigma_input = torch.cat((q_out.squeeze(0), fc4), dim=-1).unsqueeze(0)
    sigma_out, _ = model.GRU_Sigma_bw(sigma_input, hidden["sigma_bw"])
    sigma_vector = sigma_out.squeeze(0)
    gain_features = model.FC1_bw(sigma_vector)
    sigma_feedback = model.FC2_bw(torch.cat((sigma_vector, gain_features), dim=-1))
    return gain_features.reshape(-1, STATE_DIM, STATE_DIM), {
        "q_bw": q_hidden,
        "sigma_bw": sigma_feedback.unsqueeze(0),
    }


def _smooth_windows(
    model: RTSNet1,
    windows: list[_Window],
    predicted: list[Tensor],
    filtered: list[Tensor],
    output: list[Tensor],
) -> None:
    by_length: dict[int, list[_Window]] = defaultdict(list)
    for window in windows:
        by_length[len(window.indices)].append(window)
    for length, group in by_length.items():
        if length == 1:
            for window in group:
                index = window.indices[0]
                output[index] = filtered[index]
            continue
        # [window time, independent window, state]. Equal lengths need no padding.
        filtered_batch = [
            torch.stack([filtered[window.indices[index]] for window in group])
            for index in range(length)
        ]
        predicted_batch = [
            torch.stack([predicted[window.indices[index]] for window in group])
            for index in range(length)
        ]
        smoothed = list(filtered_batch)
        prediction_only = [
            [
                filtered[window.indices[index]] is predicted[window.indices[index]]
                for window in group
            ]
            for index in range(length)
        ]
        # Track analytic identities through the prediction-only suffix. A
        # mixed batch cannot express per-row identity with Python `is`.
        unchanged = [[True] * len(group) for _ in range(length)]
        for index in range(length - 2, -1, -1):
            unchanged[index] = [
                same and missing
                for same, missing in zip(
                    unchanged[index + 1], prediction_only[index + 1], strict=True
                )
            ]
        unchanged_masks = torch.tensor(
            unchanged, dtype=torch.bool, device=filtered_batch[-1].device
        ).unsqueeze(-1)
        prediction_masks = torch.tensor(
            prediction_only, dtype=torch.bool, device=filtered_batch[-1].device
        ).unsqueeze(-1)
        initial = model.initial_hidden()
        hidden = {
            key: initial[key].expand(1, len(group), STATE_DIM**2).contiguous()
            for key in ("q_bw", "sigma_bw")
        }
        for index in range(length - 2, -1, -1):
            features = model.backward_features(
                smoothed[index + 1],
                filtered_batch[index + 1],
                predicted_batch[index + 1],
                smoothed[index + 2] if index + 2 < length else None,
            )
            b1, b2, b3 = features
            features = (
                torch.where(
                    unchanged_masks[index + 1] & prediction_masks[index + 1],
                    torch.zeros_like(b1),
                    b1,
                ),
                torch.where(unchanged_masks[index + 1], torch.zeros_like(b2), b2),
                torch.where(prediction_masks[index + 1], torch.zeros_like(b3), b3)
                if index == length - 2
                else b3,
            )
            gain, hidden = _smoother_gain_batched(model, features, hidden)
            correction = smoothed[index + 1] - predicted_batch[index + 1]
            smoothed[index] = filtered_batch[index] + torch.bmm(
                gain, correction.unsqueeze(-1)
            ).squeeze(-1)
            smoothed[index] = torch.where(
                unchanged_masks[index], filtered_batch[index], smoothed[index]
            )
        for batch_index, window in enumerate(group):
            for offset in range(window.released):
                output[window.indices[offset]] = smoothed[offset][batch_index]


def forward_sequence_batched_windows(
    model: RTSNet1,
    observations: Tensor,
    timestamps_s: Tensor,
    *,
    observation_mask: Tensor | None = None,
    segments: tuple[object, ...] | None = None,
    lag_seconds: float,
    max_samples: int,
    usage: dict[str, int] | None = None,
) -> RTSNetSequenceOutput:
    """Return RTSNet1.forward_sequence outputs with independent windows batched.

    This backend uses the existing RTSNet1 modules and parameters unchanged.
    It supports full autograd through the complete forward recurrence, including
    records that have left the mutable smoothing window. As with the scalar
    method, final retained rows are evaluated at their own segment's end.

    Optional ``usage`` receives counts for windows actually needed by this
    backend. ``backward_steps`` counts individual window corrections, before
    batching. Windows whose intermediate results would all be overwritten are
    omitted. Existing entries in ``usage`` are replaced.
    """

    if observations.ndim != 2 or observations.shape[1] != OBSERVATION_DIM:
        raise ValueError("observations must have shape [T, 2]")
    length = observations.shape[0]
    if timestamps_s.shape != (length,):
        raise ValueError("timestamps must have shape [T]")
    if not isfinite(lag_seconds) or lag_seconds < 0:
        raise ValueError("lag_seconds must be finite and nonnegative")
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    if observation_mask is None:
        observation_mask = torch.isfinite(observations).all(dim=1)
    if observation_mask.shape != (length,):
        raise ValueError("observation_mask must have shape [T]")
    observation_mask = observation_mask.bool() & torch.isfinite(observations).all(dim=1)
    timestamp_values = tuple(float(value) for value in timestamps_s.detach().cpu())
    if not all(isfinite(value) for value in timestamp_values):
        raise ValueError("timestamps must be finite")
    if segments is None:
        segments = ((0, None, 0),) * length
    if len(segments) != length:
        raise ValueError("segments must contain one identity per timestamp")
    # One host transfer avoids a GPU synchronization at every filter step.
    measured_values = observation_mask.detach().cpu().tolist()
    zero = observations.new_zeros(STATE_DIM)
    predicted_out = [zero for _ in range(length)]
    filtered_out = [zero for _ in range(length)]
    smoothed_out = [zero for _ in range(length)]
    state_mask = [False] * length
    windows: list[_Window] = []
    start = 0
    while start < length:
        end = start + 1
        while end < length and segments[end] == segments[start]:
            end += 1
        if any(
            right <= left
            for left, right in zip(
                timestamp_values[start:end], timestamp_values[start + 1 : end]
            )
        ):
            raise ValueError("timestamps must increase within a segment")

        # Same filter recurrence as RTSNet1._forward_segment. Keeping this
        # local avoids invoking or changing its scalar smooth_window method.
        state: Tensor | None = None
        previous_filtered: Tensor | None = None
        previous_observation: Tensor | None = None
        previous_correction: Tensor | None = None
        previous_timestamp: float | None = None
        hidden = model.initial_hidden()
        retained: list[int] = []
        for index in range(start, end):
            timestamp = timestamp_values[index]
            observation = observations[index] if measured_values[index] else None
            if state is None:
                if observation is None:
                    continue
                state = torch.cat((observation, observation.new_zeros(2)))
                predicted = state
                filtered = state
                previous_correction = state.new_zeros(4)
                previous_timestamp = timestamp
                previous_observation = observation
            else:
                assert (
                    previous_timestamp is not None and previous_correction is not None
                )
                transition = constant_velocity_transition(
                    timestamp - previous_timestamp,
                    device=state.device,
                    dtype=state.dtype,
                )
                predicted = transition @ state
                observation_difference = (
                    observation - previous_observation
                    if observation is not None and previous_observation is not None
                    else predicted.new_zeros(OBSERVATION_DIM)
                )
                evolution_difference = (
                    state - previous_filtered
                    if previous_filtered is not None
                    else predicted.new_zeros(STATE_DIM)
                )
                filtered, hidden, correction = model.filter_step(
                    predicted,
                    observation,
                    observation_difference,
                    evolution_difference,
                    previous_correction,
                    hidden,
                )
                previous_filtered = state
                previous_correction = correction
                state = filtered
                previous_timestamp = timestamp
                if observation is not None:
                    previous_observation = observation
            predicted_out[index] = predicted
            filtered_out[index] = filtered
            state_mask[index] = True
            retained.append(index)
            cutoff = timestamp - lag_seconds
            removed = 0
            while len(retained) - removed > max_samples or (
                removed < len(retained) and timestamp_values[retained[removed]] < cutoff
            ):
                removed += 1
            if removed:
                windows.append(_Window(tuple(retained), removed))
                del retained[:removed]
        if retained:
            windows.append(_Window(tuple(retained), len(retained)))
        start = end

    _smooth_windows(model, windows, predicted_out, filtered_out, smoothed_out)
    if usage is not None:
        usage.clear()
        usage.update(
            batched_windows=len(windows),
            batched_window_rows=sum(len(window.indices) for window in windows),
            backward_steps=sum(len(window.indices) - 1 for window in windows),
            maximum_smoothing_window_rows=max(
                (len(window.indices) for window in windows), default=0
            ),
        )
    return RTSNetSequenceOutput(
        torch.stack(predicted_out),
        torch.stack(filtered_out),
        torch.stack(smoothed_out),
        torch.tensor(state_mask, dtype=torch.bool, device=observations.device),
        observation_mask,
    )
