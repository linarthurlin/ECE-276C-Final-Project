"""Online emission contracts with irregular time, missing data and capacity."""

import numpy as np
import pytest

from leader_following.control.history_commitment import HistoryCommitment
from leader_following.estimation.history_smoothing import (
    CVHistorySmoother,
    RawLeaderObservation,
)


def model(lag=1.0, maximum=20):
    return CVHistorySmoother(lag, 0.4, ((0.2, 0.0), (0.0, 0.3)), 3.0, maximum)


def advance(smoother, committer, time, xy, acquisition=0, promote=None):
    raw = RawLeaderObservation(time, xy, 0, 1, acquisition)
    mutable = smoother.update(raw)
    return committer.update(
        time,
        (*smoother.released, *mutable),
        evicted=smoother.released,
        promote_through=promote,
    )


def test_irregular_crossing_emits_all_eligible_points_once_and_selects_greatest():
    smoother, queue = model(), HistoryCommitment(1.0)
    for t in (0.0, 0.2, 0.7):
        assert not advance(smoother, queue, t, (t, t * t)).committed
    result = advance(smoother, queue, 1.4, (1.4, 1.96))
    assert [p.timestamp_s for p in result.committed] == [0.0, 0.2]
    assert result.strict.timestamp_s == 0.2
    assert result.watermark_s == 0.2
    assert all(p.provenance == "strict_lag" for p in result.committed)
    assert [
        p.timestamp_s for p in advance(smoother, queue, 1.8, (1.8, 3.24)).committed
    ] == [0.7]


def test_capacity_eviction_is_visible_short_lag_promotion_not_silent_loss():
    smoother, queue = model(maximum=2), HistoryCommitment(1.0)
    advance(smoother, queue, 0.0, (0, 0))
    advance(smoother, queue, 0.1, (1, 0))
    result = advance(smoother, queue, 0.2, (2, 0))
    assert len(result.committed) == 1
    point = result.committed[0]
    assert point.timestamp_s == 0
    assert point.provenance == "short_lag_capacity"
    assert point.effective_lag_s == pytest.approx(0.2)
    assert result.strict is None


def test_missing_predictions_do_not_extend_observed_support():
    smoother, queue = model(), HistoryCommitment(1.0)
    advance(smoother, queue, 0.0, (0, 0))
    advance(smoother, queue, 0.4, None)
    result = advance(smoother, queue, 1.5, (2, 0))
    assert [p.timestamp_s for p in result.committed] == [0.0]
    assert all(p.observation_backed for p in result.mutable)


def test_guard_promotion_is_irreversible_and_revisions_do_not_reemit():
    smoother, queue = model(), HistoryCommitment(1.0)
    advance(smoother, queue, 0.0, (0, 0))
    result = advance(smoother, queue, 0.2, (1, 1), promote=0.2)
    frozen = tuple(p.position_xy_m for p in result.committed)
    assert len(frozen) == 2
    assert all(p.provenance == "short_lag_guard" for p in result.committed)
    later = advance(smoother, queue, 0.4, (-20, 4))
    assert not later.committed
    assert result.committed[1].position_xy_m == frozen[1]
    assert later.watermark_s == 0.2


def test_release_state_matches_full_posterior_before_window_eviction():
    bounded, full = model(lag=0.5), model(lag=100)
    for t in (0, 0.2, 0.7, 1.6):
        raw = RawLeaderObservation(t, (t * t, t), 0, 1)
        result = bounded.update(raw)
        reference = full.update(raw)
        expected = {p.timestamp_s: p for p in reference}
        for row in (*bounded.released, *result):
            # Released points retain the streaming boundary, not recycled smooth states.
            np.testing.assert_allclose(
                row.smoothed_state, expected[row.timestamp_s].smoothed_state
            )


def test_segment_reset_and_nonmonotonic_decisions():
    smoother, queue = model(), HistoryCommitment(1.0)
    advance(smoother, queue, 0.0, (0, 0), promote=0.0)
    result = advance(smoother, queue, 0.1, (8, 3), acquisition=1)
    assert result.watermark_s is None
    assert not result.committed
    with pytest.raises(ValueError, match="increase"):
        queue.update(0.1, result.mutable)


def test_guard_must_name_an_available_observation_not_a_prediction():
    smoother, queue = model(), HistoryCommitment(1.0)
    advance(smoother, queue, 0.0, (0, 0))
    mutable = smoother.update(RawLeaderObservation(0.2, None, 0, 1))
    with pytest.raises(ValueError, match="observed"):
        queue.update(0.2, mutable, promote_through=0.2)


def test_strict_output_retains_last_greatest_eligible_between_arrivals():
    smoother, queue = model(), HistoryCommitment(1.0)
    advance(smoother, queue, 0.0, (0, 0))
    advance(smoother, queue, 0.7, (1, 0))
    assert advance(smoother, queue, 1.1, (2, 0)).strict.timestamp_s == 0.0
    result = advance(smoother, queue, 1.2, (3, 0))
    assert result.strict.timestamp_s == 0.0
    assert not result.committed


def test_zero_lag_commits_current_once_and_rejects_future_without_mutation():
    from dataclasses import replace

    smoother, queue = model(lag=0), HistoryCommitment(0)
    result = advance(smoother, queue, 0.0, (0, 0))
    assert result.committed[0].effective_lag_s == 0
    mutable = smoother.update(RawLeaderObservation(0.1, (1, 0), 0, 1))
    with pytest.raises(ValueError, match="available"):
        queue.update(0.1, (replace(mutable[0], timestamp_s=0.2),))
    assert queue.update(0.1, mutable).committed[0].timestamp_s == 0.1


def test_restricted_spline_keeps_polynomial_and_projection_roots_on_domain():
    from leader_following.control.baseline import SplineSegment

    original = SplineSegment.fit(((0, 0), (1, 2), (3, -1), (5, 0)), 10.0)
    boundary = original.start + 0.45 * (original.stop - original.start)
    protected = original.restrict(boundary)
    assert protected.start == original.start
    assert protected.stop == boundary
    np.testing.assert_array_equal(protected.coefficients, original.coefficients)
    for t in np.linspace(original.start, boundary, 20):
        np.testing.assert_allclose(protected.sample(t), original.sample(t), atol=1e-13)
        np.testing.assert_allclose(
            protected.tangent(t), original.tangent(t), atol=1e-13
        )
    # u=0.2 remains in the domain; u=0.8 is outside the restricted prefix.
    assert protected.roots(np.array([0.16, -1, 1])) == pytest.approx(
        [original.start + 0.2 * (original.stop - original.start)]
    )
    assert not protected.coefficients.flags.writeable
    assert original.coefficients.flags.writeable
    with pytest.raises(ValueError):
        protected.coefficients[0, 0] = 9


def history_row(t, x, y):
    from leader_following.estimation.history_smoothing import HistoryEstimate

    state = (float(x), float(y), 1.0, 0.0)
    return HistoryEstimate(float(t), state, state, True, 0, 1)


@pytest.mark.parametrize("curved", [False, True])
def test_guard_freezes_only_prefix_and_leaves_a_revisable_suffix(curved):
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=100, max_segments=100)
    rows = tuple(history_row(i, i, np.sin(i) if curved else 0) for i in range(12))
    path.revise(rows)
    original = path.segments[-1]
    boundary = original.start + 0.4 * (original.stop - original.start)
    before = [original.sample(t) for t in np.linspace(0, boundary, 15)]
    assert path.freeze(boundary)
    assert path.anchor.provenance == "derived_guard_anchor"
    assert path.segments[-1].stop > boundary
    old_end = path.segments[-1].sample(path.segments[-1].stop)
    revised = tuple(
        history_row(i, i, (np.sin(i) if curved else 0) + (2 if i >= 8 else 0))
        for i in range(12)
    )
    path.revise(revised)
    for i, t in enumerate(np.linspace(0, boundary, 15)):
        np.testing.assert_allclose(path.segments[0].sample(t), before[i], atol=1e-12)
    assert (
        np.linalg.norm(path.segments[-1].sample(path.segments[-1].stop) - old_end) > 1
    )
    np.testing.assert_allclose(
        path.segments[0].sample(boundary), path.segments[-1].sample(boundary)
    )


def test_triangle_reduction_does_not_erase_raw_timestamps():
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=100, max_segments=100)
    rows = tuple(history_row(i, i, 0) for i in range(20))
    path.revise(rows)
    assert path.raw_timestamps == tuple(float(i) for i in range(20))
    assert len(path.reduced_points) == 2
    assert not path.freeze(25)
    assert not path.published


def test_prediction_only_points_cannot_grow_path_and_segment_change_clears_prefix():
    from dataclasses import replace
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=100, max_segments=100)
    path.revise((history_row(0, 0, 0), history_row(1, 1, 0)))
    path.freeze(0.5)
    path.revise((replace(history_row(2, 10, 0), observation_backed=False),))
    assert path.segments[-1].stop == pytest.approx(1.0)
    path.revise((replace(history_row(0, 40, 2), acquisition_id=1),))
    assert not path.published
    assert not path.segments


def test_path_capacity_fails_without_silently_dropping_required_history():
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=2, max_segments=2)
    path.revise((history_row(0, 0, 0), history_row(1, 1, 0)))
    with pytest.raises(ValueError, match="capacity"):
        path.revise((history_row(2, 2, 0),))
    assert path.raw_timestamps == (0.0, 1.0)


def test_committed_measurements_remain_fixed_before_spatial_guard_reaches_them():
    from leader_following.control.history_commitment import (
        ProtectedHistoryPath,
        CommittedPoint,
    )

    path = ProtectedHistoryPath(max_samples=10, max_segments=10)
    rows = tuple(history_row(i, i, 0) for i in range(4))
    point = CommittedPoint(3.0, (3.0, 0.0), "strict_lag", 1.0, (0, 1, 0))
    path.revise(rows, committed=(point,))
    path.revise((history_row(3, 3, 10),))
    np.testing.assert_allclose(path.segments[-1].sample(path.segments[-1].stop), (3, 0))
    assert path.coverage_timestamp(2.5) == 3.0
    assert path.coverage_timestamp(5) is None


def test_external_measured_reference_reuses_baseline_controller_mathematics():
    from leader_following.control.baseline import BaselineController, BaselineConfig

    original, external = (
        BaselineController(BaselineConfig()),
        BaselineController(BaselineConfig()),
    )
    for i in range(12):
        original.path.add((float(i), 0.1 * np.sin(i)))
    segments = original.path.segments
    inputs = dict(
        ego_position=(4.0, 0.0),
        ego_yaw=0.0,
        ego_speed=2.0,
        ego_yaw_rate=0.0,
        ego_acceleration=0.0,
        ego_steering=0.0,
        leader_position=(11.0, 0.1 * np.sin(11)),
        leader_speed=2.0,
        leader_yaw=0.0,
        measured=False,
        dt=0.1,
    )
    expected = original.step(**inputs)
    actual = external.step(**inputs, reference_segments=segments)
    assert actual.steering_rad == pytest.approx(expected.steering_rad, abs=1e-10)
    assert actual.acceleration_mps2 == pytest.approx(
        expected.acceleration_mps2, abs=1e-10
    )
    assert not external.path.history.points


def test_compressed_path_station_watermark_uses_reduced_geometry_not_raw_travel():
    from leader_following.control.baseline import HistoryConfig
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(
        max_samples=100,
        max_segments=100,
        history_config=HistoryConfig(area_threshold_m2=1.0),
    )
    path.revise(tuple(history_row(i, i, 0.2 * (i % 2)) for i in range(11)))
    assert len(path.reduced_points) == 2
    assert path.freeze(path.segments[-1].stop)
    assert path.raw_timestamps == ()
    path.revise((history_row(11, 11, 0),))
    assert path.segments[-1].start == pytest.approx(10.0)
    assert path.segments[-1].stop == pytest.approx(11.0)


def test_frozen_anchor_remains_support_without_mutable_samples():
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=10, max_segments=10)
    path.revise((history_row(0, 0, 0), history_row(1, 1, 0)))
    assert path.freeze(1.0)
    assert path.coverage_timestamp(0.5) == 1.0
    assert path.coverage_timestamp(-1.0) is None
    assert not path.freeze(-1.0)


def test_safe_pruning_uses_physical_station_on_folded_geometry_and_keeps_basis():
    from leader_following.control.baseline import SplineSegment
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=100, max_segments=100)
    # Each global parameter unit is ten physical metres; the route doubles back.
    points = ((0, 0), (10, 0), (10, 10), (0, 10), (0, 0), (-10, 0))
    segments = tuple(
        SplineSegment(float(i), float(i + 1), np.array([a, np.subtract(b, a), (0, 0), (0, 0)], dtype=float)).restrict(float(i + 1))
        for i, (a, b) in enumerate(zip(points, points[1:]))
    )
    path._published = segments
    path.prune_passed(4.5, backward_retention_m=15.0)
    assert path.published == segments[2:]
    assert all(a is b for a, b in zip(path.published, segments[2:], strict=True))
    for uncertain in (None, float("nan"), 3.0, 8.0):
        path.prune_passed(uncertain, backward_retention_m=1.0)
        assert path.published == segments[2:]


def test_safe_pruning_never_frees_unpassed_capacity():
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=10, max_segments=2)
    path.revise(tuple(history_row(i, i, 0) for i in range(5)))
    assert path.freeze(1.0)
    assert path.freeze(2.0)
    path.prune_passed(0.5, backward_retention_m=1.0)
    with pytest.raises(ValueError, match="segment capacity exhausted"):
        path.freeze(3.0)
    assert tuple(p.stop for p in path.published) == (1.0, 2.0)


def test_pruning_at_capacity_releases_only_passed_segments_before_new_freeze():
    from leader_following.control.history_commitment import ProtectedHistoryPath

    path = ProtectedHistoryPath(max_samples=10, max_segments=2)
    path.revise(tuple(history_row(i, i, 0) for i in range(7)))
    assert path.freeze(1.0)
    assert path.freeze(2.0)
    survivor = path.published[-1]
    path.prune_passed(3.5, backward_retention_m=2.0)
    assert path.published == (survivor,)
    assert path.freeze(4.0)
    assert path.published[0] is survivor
    assert path.published[-1].stop == 4.0
    assert path.anchor.station_m == 4.0
