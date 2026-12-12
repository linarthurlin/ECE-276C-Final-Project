"""Standalone one-pass RTSNet and bounded causal CV-history refinement.

This is an independent implementation of the published RTSNet equations.
The paper's backward B1 (smoothed next minus predicted next) and B2
(smoothed next minus filtered next) are distinct. The pinned public source
uses the B2 expression for both feature slots; this implementation follows
the paper and deliberately tests the distinction.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F


STATE_DIM = 4
OBSERVATION_DIM = 2
FEATURE_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class RTSNetEstimate:
    timestamp_s: float
    filtered_state: tuple[float, float, float, float]
    smoothed_state: tuple[float, float, float, float]
    observation_backed: bool
    segment: tuple[int, int | str | None, int]


@dataclass(frozen=True, slots=True)
class RTSNetSequenceOutput:
    predicted: Tensor
    filtered: Tensor
    smoothed: Tensor
    state_mask: Tensor
    observation_mask: Tensor


@dataclass(slots=True)
class _Record:
    timestamp_s: float
    observation_backed: bool
    predicted: Tensor
    filtered: Tensor


def normalize_feature(feature: Tensor) -> Tensor:
    """Apply the paper implementation's per-vector L2 normalization."""

    return F.normalize(feature, p=2, dim=-1, eps=FEATURE_EPS)


def constant_velocity_transition(
    dt: float,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    transition = torch.eye(STATE_DIM, device=device, dtype=dtype)
    transition[:2, 2:] = dt * torch.eye(OBSERVATION_DIM, device=device, dtype=dtype)
    return transition


def filter_update(predicted: Tensor, observation: Tensor, gain: Tensor) -> Tensor:
    """Apply the RTSNet/Kalman measurement update for injected gain tests."""

    if predicted.shape != (4,) or observation.shape != (2,) or gain.shape != (4, 2):
        raise ValueError("Expected state (4,), observation (2,), and gain (4, 2)")
    return predicted + gain @ (observation - predicted[:2])


def rts_update(
    filtered: Tensor, predicted_next: Tensor, smoothed_next: Tensor, gain: Tensor
) -> Tensor:
    """Apply one Rauch-Tung-Striebel correction with an injected 4-by-4 gain."""

    if any(value.shape != (4,) for value in (filtered, predicted_next, smoothed_next)):
        raise ValueError("RTS state inputs must have shape (4,)")
    if gain.shape != (4, 4):
        raise ValueError("RTS smoother gain must have shape (4, 4)")
    return filtered + gain @ (smoothed_next - predicted_next)


def run_cv_with_gains(
    observations: tuple[Tensor | None, ...],
    timestamps_s: tuple[float, ...],
    filter_gains: tuple[Tensor, ...],
    smoother_gains: tuple[Tensor, ...],
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]:
    """Run a CV sequence with injected gains for classical-equivalence checks.

    `filter_gains[t-1]` updates observation t; `smoother_gains[t]` corrects
    filtered state t from the smoothed and predicted state at t+1.
    """

    length = len(observations)
    if (
        length == 0
        or len(timestamps_s) != length
        or len(filter_gains) != length - 1
        or len(smoother_gains) != length - 1
    ):
        raise ValueError("Expected T observations/timestamps and T-1 gains")
    if any(not isfinite(value) for value in timestamps_s):
        raise ValueError("timestamps must be finite")
    if any(right <= left for left, right in zip(timestamps_s, timestamps_s[1:])):
        raise ValueError("timestamps must increase")
    if observations[0] is None:
        raise ValueError("first observation must initialize position")
    reference = observations[0]
    assert reference is not None
    filtered = [torch.cat((reference, reference.new_zeros(2)))]
    predicted = [filtered[0]]
    for index, observation in enumerate(observations[1:]):
        dt = timestamps_s[index + 1] - timestamps_s[index]
        prior = constant_velocity_transition(
            dt, device=filtered[-1].device, dtype=filtered[-1].dtype
        ) @ filtered[-1]
        predicted.append(prior)
        if observation is None:
            filtered.append(prior)
        else:
            filtered.append(filter_update(prior, observation, filter_gains[index]))
    smoothed = list(filtered)
    for index in range(length - 2, -1, -1):
        smoothed[index] = rts_update(
            filtered[index], predicted[index + 1], smoothed[index + 1],
            smoother_gains[index],
        )
    return tuple(filtered), tuple(predicted), tuple(smoothed)


class RTSNet1(nn.Module):
    """Paper-equation RTSNet with one filtering and one smoothing pass.

    Recurrent input/output dimensions follow the approved m=4, n=2 design.
    The fixed-dt paper network has no explicit dt feature; actual timestamp dt
    is used by the known CV transition in the smoother below.
    """

    def __init__(self):
        super().__init__()
        # Forward feature lifts and Q/Sigma/S recurrent streams.
        self.FC5 = nn.Sequential(nn.Linear(4, 20), nn.ReLU())
        self.FC6 = nn.Sequential(nn.Linear(4, 20), nn.ReLU())
        self.FC7 = nn.Sequential(nn.Linear(4, 20), nn.ReLU())
        self.GRU_Q = nn.GRU(20, 16)
        self.GRU_Sigma = nn.GRU(36, 16)
        self.FC1 = nn.Sequential(nn.Linear(16, 4), nn.ReLU())
        self.GRU_S = nn.GRU(24, 4)
        self.FC2 = nn.Sequential(nn.Linear(20, 800), nn.ReLU(), nn.Linear(800, 8))
        self.FC3 = nn.Sequential(nn.Linear(12, 16), nn.ReLU())
        self.FC4 = nn.Sequential(nn.Linear(32, 16), nn.ReLU())

        # Backward Q/Sigma streams and unconstrained 4-by-4 gain head.
        self.FC3_bw = nn.Sequential(nn.Linear(4, 20), nn.ReLU())
        self.GRU_Q_bw = nn.GRU(20, 16)
        self.FC4_bw = nn.Sequential(nn.Linear(8, 40), nn.ReLU())
        self.GRU_Sigma_bw = nn.GRU(56, 16)
        self.FC1_bw = nn.Sequential(
            nn.Linear(16, 640), nn.ReLU(), nn.Linear(640, 16)
        )
        self.FC2_bw = nn.Sequential(nn.Linear(32, 16), nn.ReLU())

        # Trainable initial covariance-proxy states. Each update starts from
        # these parameters; window backward state is never carried forward.
        self.prior_Q = nn.Parameter(torch.zeros(16))
        self.prior_Sigma = nn.Parameter(torch.zeros(16))
        self.prior_S = nn.Parameter(torch.zeros(4))

    def initial_hidden(self) -> dict[str, Tensor]:
        """Return fresh recurrent states derived from learned initial priors."""

        return {
            "q": self.prior_Q.reshape(1, 1, 16),
            "sigma": self.prior_Sigma.reshape(1, 1, 16),
            "s": self.prior_S.reshape(1, 1, 4),
            "q_bw": self.prior_Q.reshape(1, 1, 16),
            "sigma_bw": self.prior_Sigma.reshape(1, 1, 16),
        }

    @staticmethod
    def forward_features(features: tuple[Tensor, Tensor, Tensor, Tensor]):
        if tuple(feature.shape for feature in features) != (
            torch.Size([2]), torch.Size([2]), torch.Size([4]), torch.Size([4])
        ):
            raise ValueError("Forward features must have dimensions 2, 2, 4, 4")
        return tuple(normalize_feature(feature) for feature in features)

    @staticmethod
    def backward_features(
        smoothed_next: Tensor,
        filtered_next: Tensor,
        predicted_next: Tensor,
        smoothed_after_next: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return normalized paper B1, B2, B3 (not the pinned-code duplicate)."""

        b1 = (
            torch.zeros_like(predicted_next)
            if smoothed_next is predicted_next
            else normalize_feature(smoothed_next - predicted_next)
        )
        # The terminal smoothed state is the filtered tensor itself. Its B2
        # is identically zero, including its derivative. Avoid differentiating
        # X-X through two epsilon-normalizations: their large cancelling
        # derivatives otherwise introduce graph-order-dependent roundoff.
        b2 = (
            torch.zeros_like(filtered_next)
            if smoothed_next is filtered_next
            else normalize_feature(smoothed_next - filtered_next)
        )
        if smoothed_after_next is None:
            b3_raw = (
                torch.zeros_like(predicted_next)
                if filtered_next is predicted_next
                else filtered_next - predicted_next
            )
        else:
            b3_raw = smoothed_after_next - smoothed_next
        return b1, b2, normalize_feature(b3_raw)

    def filter_gain(
        self, features: tuple[Tensor, Tensor, Tensor, Tensor], hidden: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        f1, f2, f3, f4 = self.forward_features(features)
        fc5 = self.FC5(f3)
        fc6 = self.FC6(f4)
        fc7 = self.FC7(torch.cat((f1, f2)))
        q_out, q_hidden = self.GRU_Q(fc5.reshape(1, 1, 20), hidden["q"])
        sigma_input = torch.cat((q_out.reshape(16), fc6)).reshape(1, 1, 36)
        sigma_out, _ = self.GRU_Sigma(sigma_input, hidden["sigma"])
        sigma_vector = sigma_out.reshape(16)
        fc1 = self.FC1(sigma_vector)
        s_input = torch.cat((fc1, fc7)).reshape(1, 1, 24)
        s_out, s_hidden = self.GRU_S(s_input, hidden["s"])
        s_vector = s_out.reshape(4)
        gain_features = self.FC2(torch.cat((sigma_vector, s_vector)))
        gain = gain_features.reshape(4, 2)

        # Feedback path matches Arch. 2: output covariance and gain jointly
        # update Sigma's recurrent state for the next filtering step.
        fc3 = self.FC3(torch.cat((s_vector, gain_features)))
        sigma_feedback = self.FC4(torch.cat((sigma_vector, fc3)))
        next_hidden = dict(hidden)
        next_hidden.update(q=q_hidden, sigma=sigma_feedback.reshape(1, 1, 16), s=s_hidden)
        return gain, next_hidden

    def smoother_gain(
        self, features: tuple[Tensor, Tensor, Tensor], hidden: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        b1, b2, b3 = (normalize_feature(feature) for feature in features)
        fc3 = self.FC3_bw(b2)
        q_out, q_hidden = self.GRU_Q_bw(fc3.reshape(1, 1, 20), hidden["q_bw"])
        fc4 = self.FC4_bw(torch.cat((b1, b3)))
        sigma_input = torch.cat((q_out.reshape(16), fc4)).reshape(1, 1, 56)
        sigma_out, _ = self.GRU_Sigma_bw(sigma_input, hidden["sigma_bw"])
        sigma_vector = sigma_out.reshape(16)
        gain_features = self.FC1_bw(sigma_vector)
        gain = gain_features.reshape(4, 4)
        sigma_feedback = self.FC2_bw(torch.cat((sigma_vector, gain_features)))
        next_hidden = dict(hidden)
        next_hidden.update(
            q_bw=q_hidden, sigma_bw=sigma_feedback.reshape(1, 1, 16)
        )
        return gain, next_hidden

    def filter_step(
        self,
        predicted: Tensor,
        observation: Tensor | None,
        observation_difference: Tensor,
        evolution_difference: Tensor,
        previous_correction: Tensor,
        hidden: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        if observation is None:
            return predicted, hidden, predicted.new_zeros(STATE_DIM)
        innovation = observation - predicted[:OBSERVATION_DIM]
        gain, next_hidden = self.filter_gain(
            (
                observation_difference,
                innovation,
                evolution_difference,
                previous_correction,
            ),
            hidden,
        )
        filtered = filter_update(predicted, observation, gain)
        return filtered, next_hidden, filtered - predicted

    def smooth_window(self, records: list[_Record]) -> tuple[Tensor, ...]:
        if not records:
            return ()
        smoothed = [row.filtered for row in records]
        hidden = self.initial_hidden()
        for index in range(len(records) - 2, -1, -1):
            current = records[index]
            following = records[index + 1]
            after_next = smoothed[index + 2] if index + 2 < len(smoothed) else None
            features = self.backward_features(
                smoothed[index + 1], following.filtered, following.predicted, after_next
            )
            gain, hidden = self.smoother_gain(features, hidden)
            # A prediction-only suffix has no RTS correction. Preserve this
            # structural identity rather than create filtered + gain @ (X-X),
            # whose next B2 would carry large cancelling normalization grads.
            smoothed[index] = (
                current.filtered
                if smoothed[index + 1] is following.predicted
                else rts_update(
                    current.filtered, following.predicted, smoothed[index + 1], gain
                )
            )
        return tuple(smoothed)

    def forward_sequence(
        self,
        observations: Tensor,
        timestamps_s: Tensor,
        *,
        observation_mask: Tensor | None = None,
        segments: tuple[object, ...] | None = None,
        lag_seconds: float,
        max_samples: int,
    ) -> RTSNetSequenceOutput:
        """Differentiable fixed-lag inference over one or more identity segments."""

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

        zero = observations.new_zeros(STATE_DIM)
        predicted_output = [zero for _ in range(length)]
        filtered_output = [zero for _ in range(length)]
        smoothed_output = [zero for _ in range(length)]
        state_mask = torch.zeros(length, dtype=torch.bool, device=observations.device)
        start = 0
        while start < length:
            end = start + 1
            while end < length and segments[end] == segments[start]:
                end += 1
            if any(
                right <= left
                for left, right in zip(timestamp_values[start:end], timestamp_values[start + 1:end])
            ):
                raise ValueError("timestamps must increase within a segment")
            local = self._forward_segment(
                observations[start:end],
                timestamp_values[start:end],
                observation_mask[start:end],
                lag_seconds=lag_seconds,
                max_samples=max_samples,
            )
            local_predicted, local_filtered, local_smoothed, local_state_mask = local
            for offset in range(end - start):
                index = start + offset
                predicted_output[index] = local_predicted[offset]
                filtered_output[index] = local_filtered[offset]
                smoothed_output[index] = local_smoothed[offset]
                state_mask[index] = local_state_mask[offset]
            start = end
        return RTSNetSequenceOutput(
            torch.stack(predicted_output),
            torch.stack(filtered_output),
            torch.stack(smoothed_output),
            state_mask,
            observation_mask,
        )

    def _forward_segment(
        self,
        observations: Tensor,
        timestamps_s: tuple[float, ...],
        observation_mask: Tensor,
        *,
        lag_seconds: float,
        max_samples: int,
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[bool]]:
        length = len(timestamps_s)
        zero = observations.new_zeros(STATE_DIM)
        predicted_out = [zero for _ in range(length)]
        filtered_out = [zero for _ in range(length)]
        smoothed_out = [zero for _ in range(length)]
        state_mask = [False] * length
        records: list[_Record] = []
        record_indices: list[int] = []
        state: Tensor | None = None
        previous_filtered: Tensor | None = None
        previous_observation: Tensor | None = None
        previous_correction: Tensor | None = None
        previous_timestamp: float | None = None
        hidden = self.initial_hidden()

        for index, (timestamp, raw_observation) in enumerate(
            zip(timestamps_s, observations, strict=True)
        ):
            measured = bool(observation_mask[index])
            observation = raw_observation if measured else None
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
                assert previous_timestamp is not None and previous_correction is not None
                dt = timestamp - previous_timestamp
                transition = constant_velocity_transition(
                    dt, device=state.device, dtype=state.dtype
                )
                predicted = transition @ state
                if observation is None or previous_observation is None:
                    observation_difference = predicted.new_zeros(OBSERVATION_DIM)
                else:
                    observation_difference = observation - previous_observation
                evolution_difference = (
                    state - previous_filtered
                    if previous_filtered is not None
                    else predicted.new_zeros(STATE_DIM)
                )
                filtered, hidden, correction = self.filter_step(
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
            records.append(_Record(timestamp, measured, predicted, filtered))
            record_indices.append(index)
            smoothed_window = self.smooth_window(records)
            cutoff = timestamp - lag_seconds
            removed = 0
            while (
                len(records) - removed > max_samples
                or (
                    removed < len(records)
                    and records[removed].timestamp_s < cutoff
                )
            ):
                smoothed_out[record_indices[removed]] = smoothed_window[removed]
                removed += 1
            if removed:
                del records[:removed]
                del record_indices[:removed]

        if records:
            final_smoothed = self.smooth_window(records)
            for index, value in zip(record_indices, final_smoothed, strict=True):
                smoothed_out[index] = value
        return predicted_out, filtered_out, smoothed_out, state_mask


class BoundedRTSNetSmoother:
    """Causal stream with once-only filtering and bounded mutable RTS windows."""

    def __init__(self, model: RTSNet1, *, lag_seconds: float, max_samples: int):
        if not isfinite(lag_seconds) or lag_seconds < 0:
            raise ValueError("lag_seconds must be finite and nonnegative")
        if type(max_samples) is not int or max_samples < 1:
            raise ValueError("max_samples must be a positive integer")
        self.model = model
        self.lag_seconds = float(lag_seconds)
        self.max_samples = max_samples
        self.reset()

    def reset(self) -> None:
        self._segment: tuple[int, int | str | None, int] | None = None
        self._last_input_timestamp: float | None = None
        self._last_filter_timestamp: float | None = None
        self._last_state: Tensor | None = None
        self._previous_filtered: Tensor | None = None
        self._last_observation: tuple[float, float] | None = None
        self._last_correction: Tensor | None = None
        self._forward_hidden = self.model.initial_hidden()
        self._records: list[_Record] = []
        self._boundary_state: Tensor | None = None
        self._retained: tuple[RTSNetEstimate, ...] = ()
        self.released: tuple[RTSNetEstimate, ...] = ()

    @property
    def retained(self) -> tuple[RTSNetEstimate, ...]:
        return self._retained

    @property
    def boundary_state(self) -> Tensor | None:
        return None if self._boundary_state is None else self._boundary_state.detach().clone()

    @torch.no_grad()
    def update(
        self,
        timestamp_s: float,
        position_xy_m: tuple[float, float] | None,
        *,
        segment: tuple[int, int | str | None, int],
    ) -> tuple[RTSNetEstimate, ...]:
        if not isfinite(timestamp_s):
            raise ValueError("timestamp must be finite")
        if len(segment) != 3:
            raise ValueError("segment must contain epoch, target, and acquisition IDs")
        if position_xy_m is not None:
            if len(position_xy_m) != 2 or not all(isfinite(value) for value in position_xy_m):
                raise ValueError("position must contain two finite coordinates")
            position_xy_m = (float(position_xy_m[0]), float(position_xy_m[1]))

        self.released = ()
        if segment != self._segment:
            self.reset()
            self._segment = segment
        if (
            self._last_input_timestamp is not None
            and timestamp_s <= self._last_input_timestamp
        ):
            raise ValueError("timestamps must increase within a segment")
        self._last_input_timestamp = float(timestamp_s)

        if self._last_state is None:
            if position_xy_m is None:
                return ()
            reference = next(self.model.parameters())
            state = torch.tensor(
                [*position_xy_m, 0.0, 0.0], device=reference.device, dtype=reference.dtype
            )
            record = _Record(timestamp_s, position_xy_m is not None, state, state)
            self._last_state = state
            self._last_filter_timestamp = float(timestamp_s)
            self._last_observation = position_xy_m
            self._last_correction = state.new_zeros(4)
            self._previous_filtered = None
        else:
            assert self._last_filter_timestamp is not None
            record_previous_state = self._last_state
            dt = float(timestamp_s - self._last_filter_timestamp)
            transition = constant_velocity_transition(
                dt, device=self._last_state.device, dtype=self._last_state.dtype
            )
            predicted = transition @ self._last_state
            if position_xy_m is None or self._last_observation is None:
                observation_difference = predicted.new_zeros(2)
            else:
                observation_difference = torch.tensor(
                    position_xy_m, device=predicted.device, dtype=predicted.dtype
                ) - torch.tensor(
                    self._last_observation, device=predicted.device, dtype=predicted.dtype
                )
            if position_xy_m is None:
                measurement = None
            else:
                measurement = torch.tensor(
                    position_xy_m, device=predicted.device, dtype=predicted.dtype
                )
            evolution = (
                self._last_state - self._previous_filtered
                if self._previous_filtered is not None
                else predicted.new_zeros(4)
            )
            assert self._last_correction is not None
            filtered, self._forward_hidden, correction = self.model.filter_step(
                predicted,
                measurement if position_xy_m is not None else None,
                observation_difference,
                evolution,
                self._last_correction,
                self._forward_hidden,
            )
            record = _Record(timestamp_s, position_xy_m is not None, predicted, filtered)
            self._last_state = filtered
            self._previous_filtered = record_previous_state
            self._last_filter_timestamp = float(timestamp_s)
            self._last_correction = correction
            if position_xy_m is not None:
                self._last_observation = position_xy_m

        self._records.append(record)
        estimates = self._smooth_window()
        cutoff = timestamp_s - self.lag_seconds
        removed = 0
        while (
            len(self._records) > self.max_samples
            or self._records[0].timestamp_s < cutoff
        ):
            removed += 1
            popped = self._records.pop(0)
            self._boundary_state = popped.filtered.detach().clone()
        self.released = estimates[:removed]
        self._retained = estimates[removed:]
        return self._retained

    def _smooth_window(self) -> tuple[RTSNetEstimate, ...]:
        if not self._records:
            return ()
        smoothed = self.model.smooth_window(self._records)
        assert self._segment is not None
        return tuple(
            RTSNetEstimate(
                row.timestamp_s,
                tuple(float(value) for value in row.filtered.detach()),
                tuple(float(value) for value in refined.detach()),
                row.observation_backed,
                self._segment,
            )
            for row, refined in zip(self._records, smoothed, strict=True)
        )
