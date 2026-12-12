"""Offline-only observed-history diagnostic. Never a runtime estimator."""

from math import isfinite

from leader_following.estimation.history_smoothing import RawLeaderObservation


def observed_history_oracle(observations, labels_by_timestamp, cutoff_s):
    """Return truth XY only for valid observations available through cutoff.

    Labels are RawLeaderObservation records in the same declared frame and
    reference point, keyed by timestamp. This deliberately requires identity
    and timestamp metadata rather than accepting anonymous XY truth arrays.
    Missing required labels fail the join; missing observations add no point.
    Availability equals exposure timestamp in this standalone replay API.
    A live archive adapter must enforce receive/decision availability first.
    """
    if not isfinite(cutoff_s):
        raise ValueError("Oracle cutoff must be finite")
    segment = None
    previous = None
    result = []
    for observation in observations:
        if observation.timestamp_s > cutoff_s:
            continue
        key = (observation.odometry_epoch, observation.target_id, observation.acquisition_id)
        if segment is not None and key != segment:
            raise ValueError("Oracle observations must belong to one segment")
        if previous is not None and observation.timestamp_s <= previous:
            raise ValueError("Oracle observation timestamps must increase")
        segment, previous = key, observation.timestamp_s
        if observation.position_xy_m is None:
            continue
        label = labels_by_timestamp.get(observation.timestamp_s)
        if (not isinstance(label, RawLeaderObservation)
                or label.timestamp_s != observation.timestamp_s
                or (label.odometry_epoch, label.target_id, label.acquisition_id) != key
                or label.position_xy_m is None):
            raise ValueError("Missing or mismatched observed-history label")
        result.append(label)
    return tuple(result)
