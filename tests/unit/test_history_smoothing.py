"""Numerical and lifecycle contracts independent of the RTS recurrence."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from leader_following.estimation.history_smoothing import (
    CVHistorySmoother,
    RawLeaderObservation,
)


def observation(time, xy, epoch=1, target=7):
    return RawLeaderObservation(time, xy, epoch, target)


def smoother(lag=10.0, maximum=100, **kwargs):
    return CVHistorySmoother(
        lag_seconds=lag,
        acceleration_spectral_density=kwargs.get("q", 0.4),
        measurement_covariance=kwargs.get("r", ((0.3, 0.08), (0.08, 0.5))),
        initial_velocity_variance=3.0,
        max_samples=maximum,
    )


def joint_posterior(observations):
    """Solve one block precision system, without Kalman filtering or RTS."""
    size = 4 * len(observations)
    precision = np.zeros((size, size))
    information = np.zeros(size)
    r = np.array([[0.3, 0.08], [0.08, 0.5]])
    prior = np.zeros((4, 4))
    prior[:2, :2], prior[2:, 2:] = r, 3 * np.eye(2)
    prior_information = np.linalg.solve(prior, np.eye(4))
    precision[:4, :4] += prior_information
    information[:4] += prior_information @ [*observations[0].position_xy_m, 0, 0]
    for index in range(1, len(observations)):
        dt = observations[index].timestamp_s - observations[index - 1].timestamp_s
        f = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        q = 0.4 * np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2))
        constraint = np.zeros((4, size))
        constraint[:, 4 * (index - 1):4 * index] = -f
        constraint[:, 4 * index:4 * (index + 1)] = np.eye(4)
        precision += constraint.T @ np.linalg.solve(q, constraint)
        if observations[index].position_xy_m is not None:
            h = np.zeros((2, size))
            h[:, 4 * index:4 * index + 2] = np.eye(2)
            precision += h.T @ np.linalg.solve(r, h)
            information += h.T @ np.linalg.solve(r, observations[index].position_xy_m)
    return np.linalg.solve(precision, information).reshape(-1, 4)


def test_irregular_missing_sequence_matches_joint_gaussian_posterior():
    sequence = [observation(0, (1, -2)), observation(0.13, (1.4, -1.8)),
                observation(0.48, None), observation(0.91, (2.3, -1.3))]
    model = smoother()
    for row in sequence:
        result = model.update(row)
    np.testing.assert_allclose([row.smoothed_state for row in result],
                               joint_posterior(sequence), atol=1e-10)
    for index, row in enumerate(result):
        np.testing.assert_allclose(row.filtered_state, joint_posterior(sequence[:index + 1])[-1],
                                   atol=1e-10)
    assert result[-1].smoothed_state == result[-1].filtered_state
    assert [row.observation_backed for row in result] == [True, True, False, True]


def test_zero_lag_is_forward_filter_and_does_not_reuse_smoothed_state():
    full, zero = smoother(), smoother(lag=0)
    for time, xy in [(0, (0, 0)), (0.2, (2, 1)), (0.5, None), (1.1, (-1, 3))]:
        row = observation(time, xy)
        expected = full.update(row)[-1]
        result = zero.update(row)
        assert len(result) == 1
        assert result[0].smoothed_state == result[0].filtered_state
        np.testing.assert_allclose(result[0].filtered_state, expected.filtered_state)


def test_evicted_forward_boundary_matches_full_prefix():
    bounded, full = smoother(lag=0.55, maximum=3), smoother()
    for index in range(20):
        row = observation(index * 0.2, (np.sin(index), index / 3))
        result, reference = bounded.update(row), full.update(row)
        assert len(result) <= 3
        assert result[0].timestamp_s >= row.timestamp_s - 0.55
        np.testing.assert_allclose([r.smoothed_state for r in result],
                                   [r.smoothed_state for r in reference[-len(result):]], atol=1e-11)


@pytest.mark.parametrize("epoch,target", [(2, 7), (1, 9)])
def test_identity_or_epoch_starts_new_segment(epoch, target):
    model = smoother()
    model.update(observation(20, (100, 100)))
    assert model.update(observation(0, None, epoch, target)) == ()
    result = model.update(observation(0.1, (2, 3), epoch, target))
    assert len(result) == 1
    assert result[0].filtered_state == (2, 3, 0, 0)


def test_explicit_reacquisition_starts_new_segment_with_same_leader():
    model = smoother()
    model.update(observation(10, (100, 100)))
    result = model.update(RawLeaderObservation(0, (2, 3), 1, 7, acquisition_id=1))
    assert result[0].filtered_state == (2, 3, 0, 0)
    assert result[0].acquisition_id == 1


def test_missing_first_samples_never_invent_state_and_replay_is_deterministic():
    sequence = [observation(0, None), observation(0.1, None),
                observation(0.2, (3, 4)), observation(0.5, (4, 5))]
    first, second = smoother(), smoother()
    for row in sequence:
        left, right = first.update(row), second.update(row)
        assert left == right
        if row.timestamp_s < 0.2:
            assert left == ()
    assert left[0].timestamp_s == 0.2


def test_raw_input_is_frozen_and_does_not_alias_mutable_position():
    xy = [1, 2]
    row = observation(0, xy)
    xy[0] = 999
    model = smoother()
    assert model.update(row)[0].filtered_state == (1, 2, 0, 0)
    with pytest.raises(FrozenInstanceError):
        row.timestamp_s = 2


@pytest.mark.parametrize("time", [0, -1, float("nan"), float("inf")])
def test_bad_time_is_rejected_without_poisoning_state(time):
    model = smoother()
    model.update(observation(0, (0, 0)))
    with pytest.raises(ValueError):
        model.update(observation(time, (1, 1)))
    assert model.update(observation(1, (1, 1)))[-1].timestamp_s == 1


@pytest.mark.parametrize("r", [((0, 0), (0, 1)), ((1, 2), (0, 1)),
                               ((1, 2), (2, 1)), ((float("nan"), 0), (0, 1))])
def test_invalid_measurement_covariance_is_rejected(r):
    with pytest.raises(ValueError):
        smoother(r=r)


def test_covariance_positive_definiteness_checked_after_symmetrization():
    r = ((1.0, 1.0 + 8e-13), (1.0, 1.0 + 1e-13))
    with pytest.raises(ValueError, match="positive definite"):
        smoother(r=r)


@pytest.mark.parametrize("lag,maximum,q", [(-1, 3, 1), (1, 0, 1),
                                          (1, 1.5, 1), (1, 3, -1)])
def test_invalid_configuration_is_rejected(lag, maximum, q):
    with pytest.raises(ValueError):
        smoother(lag, maximum, q=q)
