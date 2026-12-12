"""Bounded causal Cartesian CV filtering and historical RTS refinement.

Positions use one local odometry frame and one actor-origin reference point.
This numerical component does not commit paths or infer tracking timeouts.
"""

from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class RawLeaderObservation:
    timestamp_s: float
    position_xy_m: tuple[float, float] | None
    odometry_epoch: int
    target_id: int | str | None
    acquisition_id: int = 0

    def __post_init__(self):
        if not isfinite(self.timestamp_s):
            raise ValueError("Observation timestamp must be finite")
        if any(type(value) is not int or value < 0
               for value in (self.odometry_epoch, self.acquisition_id)):
            raise ValueError("Epoch and acquisition ID must be nonnegative integers")
        if self.target_id is not None and type(self.target_id) not in (int, str):
            raise ValueError("Target ID must be an integer, string or None")
        if self.position_xy_m is not None:
            xy = tuple(self.position_xy_m)
            if len(xy) != 2 or not all(isfinite(value) for value in xy):
                raise ValueError("Observed position must contain two finite coordinates")
            object.__setattr__(self, "position_xy_m", xy)


@dataclass(frozen=True, slots=True)
class HistoryEstimate:
    timestamp_s: float
    filtered_state: tuple[float, float, float, float]
    smoothed_state: tuple[float, float, float, float]
    observation_backed: bool
    odometry_epoch: int
    target_id: int | str | None
    acquisition_id: int = 0


@dataclass(slots=True)
class _FilteredSample:
    observation: RawLeaderObservation
    state: np.ndarray
    covariance: np.ndarray
    predicted: np.ndarray
    predicted_covariance: np.ndarray
    transition: np.ndarray


class CVHistorySmoother:
    """Stream each measurement once, then smooth only the retained window.

    The latest causal posterior is retained independently of eviction. Thus
    removing window samples never resets the prior or double-counts a sample.
    The first valid XY initializes position with covariance R and velocity
    zero with the supplied prior variance; it is not updated a second time.
    """

    def __init__(self, lag_seconds, acceleration_spectral_density,
                 measurement_covariance, initial_velocity_variance, max_samples):
        if (not isfinite(lag_seconds) or lag_seconds < 0
                or not isfinite(acceleration_spectral_density)
                or acceleration_spectral_density < 0
                or not isfinite(initial_velocity_variance)
                or initial_velocity_variance <= 0
                or type(max_samples) is not int or max_samples < 1):
            raise ValueError("Invalid CV smoother configuration")
        r = np.array(measurement_covariance, dtype=float, copy=True)
        if (r.shape != (2, 2) or not np.isfinite(r).all()
                or not np.allclose(r, r.T, atol=1e-12, rtol=0)):
            raise ValueError("Measurement covariance must be finite and symmetric 2x2")
        r = (r + r.T) / 2
        try:
            np.linalg.cholesky(r)
        except np.linalg.LinAlgError as error:
            raise ValueError("Measurement covariance must be positive definite") from error
        self.lag_seconds = lag_seconds
        self.acceleration_spectral_density = acceleration_spectral_density
        self.initial_velocity_variance = initial_velocity_variance
        self.max_samples = max_samples
        self._r = r
        self._h = np.eye(2, 4)
        self._samples = deque()
        self._segment = None
        self._timestamp = None
        self._last = None
        self.released: tuple[HistoryEstimate, ...] = ()

    def update(self, observation: RawLeaderObservation) -> tuple[HistoryEstimate, ...]:
        self.released = ()
        segment = (observation.odometry_epoch, observation.target_id, observation.acquisition_id)
        if segment != self._segment:
            self._samples.clear()
            self._timestamp = self._last = None
            self._segment = segment
        if self._timestamp is not None and observation.timestamp_s <= self._timestamp:
            raise ValueError("Observation timestamps must increase within a segment")
        self._timestamp = observation.timestamp_s
        if self._last is None:
            if observation.position_xy_m is None:
                return ()
            state = np.array([*observation.position_xy_m, 0.0, 0.0])
            covariance = np.zeros((4, 4))
            covariance[:2, :2] = self._r
            covariance[2:, 2:] = self.initial_velocity_variance * np.eye(2)
            sample = _FilteredSample(observation, state, covariance, state, covariance, np.eye(4))
        else:
            previous = self._last
            dt = observation.timestamp_s - previous.observation.timestamp_s
            transition = np.eye(4)
            transition[:2, 2:] = dt * np.eye(2)
            q = self.acceleration_spectral_density * np.kron(
                [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2)
            )
            predicted = transition @ previous.state
            predicted_covariance = transition @ previous.covariance @ transition.T + q
            state, covariance = predicted, predicted_covariance
            if observation.position_xy_m is not None:
                ph = predicted_covariance @ self._h.T
                innovation_covariance = self._h @ ph + self._r
                gain = np.linalg.solve(innovation_covariance, ph.T).T
                state = predicted + gain @ (observation.position_xy_m - self._h @ predicted)
                residual = np.eye(4) - gain @ self._h
                covariance = residual @ predicted_covariance @ residual.T + gain @ self._r @ gain.T
                covariance = (covariance + covariance.T) / 2
            sample = _FilteredSample(observation, state, covariance, predicted,
                                     predicted_covariance, transition)
        self._last = sample
        self._samples.append(sample)
        # Smooth before eviction so irregular/cap crossings cannot discard an
        # observation before its final control-facing emission is available.
        samples = tuple(self._samples)
        smoothed = [entry.state.copy() for entry in samples]
        for index in range(len(samples) - 2, -1, -1):
            current, following = samples[index:index + 2]
            cross_covariance = current.covariance @ following.transition.T
            gain = np.linalg.solve(following.predicted_covariance, cross_covariance.T).T
            smoothed[index] += gain @ (smoothed[index + 1] - following.predicted)
        estimates = tuple(
            HistoryEstimate(entry.observation.timestamp_s, tuple(entry.state), tuple(refined),
                            entry.observation.position_xy_m is not None,
                            *segment)
            for entry, refined in zip(samples, smoothed, strict=True)
        )

        cutoff = observation.timestamp_s - self.lag_seconds
        removed = 0
        while len(self._samples) > self.max_samples or self._samples[0].observation.timestamp_s < cutoff:
            self._samples.popleft()
            removed += 1
        self.released = estimates[:removed]
        return estimates[removed:]
