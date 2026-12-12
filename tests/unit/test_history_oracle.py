"""Oracle only replaces already observed historical positions."""

import pytest

from leader_following.estimation.history_smoothing import RawLeaderObservation
from leader_following.evaluation.history_oracle import observed_history_oracle


def row(time, xy, target=7):
    return RawLeaderObservation(time, xy, 1, target)


def test_cutoff_and_missing_observations_do_not_gain_truth():
    observations = [row(0, (1, 1)), row(1, None), row(2, (3, 3))]
    labels = {0: row(0, (10, 10)), 1: row(1, (20, 20)), 2: row(2, (30, 30))}
    result = observed_history_oracle(observations, labels, 1)
    assert result == (row(0, (10, 10)),)
    labels[2] = row(2, (-999, 999), target=999)
    assert observed_history_oracle(observations, labels, 1) == result
    assert observations[0].position_xy_m == (1, 1)


def test_missing_required_label_rejects_incomplete_join():
    with pytest.raises(ValueError):
        observed_history_oracle([row(0, (1, 1))], {}, 0)


@pytest.mark.parametrize("label", [row(0, (2, 2), 9), row(1, (2, 2)), row(0, None)])
def test_label_identity_timestamp_or_validity_mismatch_is_rejected(label):
    with pytest.raises(ValueError):
        observed_history_oracle([row(0, (1, 1))], {0: label}, 0)


def test_multiple_segments_and_unordered_observations_are_rejected():
    with pytest.raises(ValueError):
        observed_history_oracle([row(0, None), row(1, None, 9)], {}, 2)
    with pytest.raises(ValueError):
        observed_history_oracle([row(1, None), row(0, None)], {}, 2)


def test_nonfinite_cutoff_is_rejected():
    with pytest.raises(ValueError):
        observed_history_oracle([], {}, float("nan"))


@pytest.mark.parametrize("future", [
    RawLeaderObservation(1, (99, 99), 1, 8),
    RawLeaderObservation(1, (99, 99), 2, 7),
    RawLeaderObservation(1, (99, 99), 1, 7, acquisition_id=1),
])
def test_future_observation_identity_does_not_change_available_prefix(future):
    available = row(0, (1, 1))
    labels = {0: row(0, (2, 3))}
    assert observed_history_oracle([available, future], labels, 0) == (labels[0],)
