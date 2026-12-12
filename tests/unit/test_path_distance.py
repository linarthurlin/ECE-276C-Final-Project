from collections import OrderedDict
from importlib import import_module
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from leader_following.control.baseline import (
    BaselineConfig,
    BaselineController,
    SplineSegment,
    _project,
)
from leader_following.control.path_distance import (
    path_distance,
    advance_station,
    station_window,
    segment_bounds,
)

distance_module = import_module("leader_following.control.path_distance")


@pytest.fixture
def empty_distance_cache():
    # Keep collection and pre-existing tests usable before the cache is added.
    cache = getattr(distance_module, "_distance_cache", None)
    if cache is not None:
        cache.clear()
    yield
    cache = getattr(distance_module, "_distance_cache", None)
    if cache is not None:
        cache.clear()


def distance_segment(**overrides):
    fields = dict(
        start=0.0,
        stop=10.0,
        parameter_span=10.0,
        coefficients=np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [0.0, 0.0]]),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def float_bits(value):
    return struct.pack("=d", value)


def test_distance_cache_recomputes_after_inplace_mutation(empty_distance_cache):
    segment = distance_segment()
    before = distance_module._segment_distance(segment, 1.0, 8.0)
    segment.coefficients[1, 0] = 12.0
    after = distance_module._segment_distance(segment, 1.0, 8.0)
    assert after > before
    assert float_bits(after) == float_bits(
        distance_module._segment_distance_uncached(segment, 1.0, 8.0)
    )
    assert len(distance_module._distance_cache) == 2


@pytest.mark.parametrize(
    "field,value", [("start", -1.0), ("stop", 9.0), ("parameter_span", 20.0)]
)
def test_distance_cache_separates_domain_fields(
    empty_distance_cache, monkeypatch, field, value
):
    # Stop is key material even for a partial interval whose numeric value is unchanged.
    uncached = Mock(side_effect=[3.0, 4.0])
    monkeypatch.setattr(distance_module, "_segment_distance_uncached", uncached)
    segment = distance_segment()
    assert distance_module._segment_distance(segment, 1.0, 8.0) == 3.0
    setattr(segment, field, value)
    assert distance_module._segment_distance(segment, 1.0, 8.0) == 4.0
    assert distance_module._segment_distance(segment, 1.0, 8.0) == 4.0


@pytest.mark.parametrize("change", ["dtype", "shape", "writeability"])
def test_distance_cache_separates_array_metadata(
    empty_distance_cache, monkeypatch, change
):
    # Invalid polynomial shapes/dtypes isolate key identity without integrating them.
    uncached = Mock(side_effect=[1.0, 2.0])
    monkeypatch.setattr(distance_module, "_segment_distance_uncached", uncached)
    segment = distance_segment()
    assert distance_module._segment_distance(segment, 1.0, 8.0) == 1.0
    original_bytes = segment.coefficients.tobytes(order="C")
    if change == "dtype":
        segment.coefficients = segment.coefficients.view(np.int64)
    elif change == "shape":
        segment.coefficients = segment.coefficients.reshape(2, 4)
    else:
        segment.coefficients.flags.writeable = False
    assert segment.coefficients.tobytes(order="C") == original_bytes
    assert distance_module._segment_distance(segment, 1.0, 8.0) == 2.0
    assert distance_module._segment_distance(segment, 1.0, 8.0) == 2.0


@pytest.mark.parametrize("field", ["start", "stop", "parameter_span", "first", "last"])
def test_distance_cache_preserves_signed_zero_in_each_float(
    empty_distance_cache, monkeypatch, field
):
    # Zero span/domain variants intentionally test only the exact-key wrapper.
    monkeypatch.setattr(
        distance_module, "_segment_distance_uncached", Mock(side_effect=[1.0, 2.0])
    )
    segment = distance_segment()
    first, last = 0.0, 0.0
    if field not in ("first", "last"):
        setattr(segment, field, 0.0)
    assert distance_module._segment_distance(segment, first, last) == 1.0
    if field == "first":
        first = -0.0
    elif field == "last":
        last = -0.0
    else:
        setattr(segment, field, -0.0)
    assert distance_module._segment_distance(segment, first, last) == 2.0
    assert len(distance_module._distance_cache) == 2


def test_distance_cache_keeps_reverse_queries_distinct(empty_distance_cache):
    segment = distance_segment()
    forward = distance_module._segment_distance(segment, 1.0, 8.0)
    reverse = distance_module._segment_distance(segment, 8.0, 1.0)
    assert reverse == pytest.approx(-forward)
    assert len(distance_module._distance_cache) == 2
    assert float_bits(reverse) == float_bits(
        distance_module._segment_distance_uncached(segment, 8.0, 1.0)
    )


def test_distance_cache_evicts_least_recently_used_not_oldest_inserted(
    empty_distance_cache, monkeypatch
):
    calls = []

    def uncached(segment, first, last):
        calls.append(first)
        return float(first)

    monkeypatch.setattr(distance_module, "_segment_distance_uncached", uncached)
    segment = distance_segment()
    for first in range(4096):
        assert distance_module._segment_distance(segment, float(first), 5000.0) == first
    assert isinstance(distance_module._distance_cache, OrderedDict)
    assert distance_module._DISTANCE_CACHE_MAXSIZE == 4096
    assert len(distance_module._distance_cache) == 4096
    distance_module._segment_distance(segment, 0.0, 5000.0)
    assert len(calls) == 4096
    distance_module._segment_distance(segment, 4096.0, 5000.0)
    distance_module._segment_distance(segment, 0.0, 5000.0)
    assert len(calls) == 4097  # A hit promoted zero, so it survives overflow.
    distance_module._segment_distance(segment, 1.0, 5000.0)
    assert calls[-1] == 1.0
    assert len(calls) == 4098
    assert len(distance_module._distance_cache) == 4096


def test_distance_cache_hit_does_not_repeat_partial_curve_integration(
    empty_distance_cache, monkeypatch
):
    segment = distance_segment()
    integral = Mock(wraps=distance_module._integral)
    monkeypatch.setattr(distance_module, "_integral", integral)
    first = distance_module._segment_distance(segment, 1.0, 8.0)
    calls = integral.call_count
    assert calls > 0
    for _ in range(5):
        assert float_bits(
            distance_module._segment_distance(segment, 1.0, 8.0)
        ) == float_bits(first)
    assert integral.call_count == calls


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_distance_cache_is_bit_exact_for_real_polynomials(empty_distance_cache, dtype):
    rng = np.random.default_rng(4096)
    coefficients = [
        [[0, 0], [4, 0], [0, 4], [0, 0]],
        [[0, 0], [20, 0], [0, 0], [0, 0]],
        np.zeros((4, 2)),
        *[rng.normal(size=(4, 2)) for _ in range(10)],
    ]
    for values in coefficients:
        original = SplineSegment(0.0, 10.0, np.asarray(values, dtype=dtype))
        for segment in (original, original.restrict(6.0)):
            intervals = [
                (segment.start, segment.stop),
                (1.0, 5.0),
                (5.0, 1.0),
                (2.0, 2.0),
            ]
            for first, last in intervals:
                expected = float_bits(
                    distance_module._segment_distance_uncached(segment, first, last)
                )
                assert (
                    float_bits(distance_module._segment_distance(segment, first, last))
                    == expected
                )
                assert (
                    float_bits(distance_module._segment_distance(segment, first, last))
                    == expected
                )


def stretched_line():
    return SplineSegment(
        0.0, 100.0, np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    )


def test_chord_parameter_is_not_physical_metres():
    segment = stretched_line()
    assert path_distance((segment,), 50.0, 100.0) == pytest.approx(10.0)
    assert advance_station((segment,), 50.0, 1.7) == pytest.approx(58.5)
    assert segment.sample(58.5)[0] == pytest.approx(11.7)
    assert station_window((segment,), 75.0, 4.0) == pytest.approx((55.0, 95.0))


def test_curve_length_matches_independent_analytic_integral():
    segment = SplineSegment(
        0.0, 10.0, np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [0.0, 0.0]])
    )
    expected = 2 * np.sqrt(5) + np.arcsinh(2)
    assert path_distance((segment,), 0.0, 10.0) == pytest.approx(expected, abs=1e-7)
    halfway = advance_station((segment,), 0.0, expected / 2)
    assert path_distance((segment,), 0.0, halfway) == pytest.approx(
        expected / 2, abs=1e-7
    )


def test_restricted_prefix_preserves_coefficients_and_inverse_across_domains():
    original = stretched_line()
    prefix = original.restrict(50.0)
    tail = SplineSegment(
        50.0, 150.0, np.array([[10.0, 0.0], [10.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    )
    assert path_distance((prefix, tail), 0.0, 150.0) == pytest.approx(20.0)
    assert advance_station((prefix, tail), 0.0, 15.0) == pytest.approx(100.0)
    assert advance_station((prefix, tail), 150.0, -15.0) == pytest.approx(25.0)
    assert advance_station((prefix, tail), 0.0, 20.1) is None
    assert not prefix.coefficients.flags.writeable
    assert prefix.sample(50.0) == pytest.approx((10.0, 0.0))


def test_stationary_fold_integrates_absolute_travel_without_nan():
    segment = SplineSegment(
        0.0, 1.0, np.array([[0.25, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    )
    assert path_distance((segment,), 0.0, 1.0) == pytest.approx(0.5, abs=1e-7)


@pytest.mark.parametrize("domain", [20.0, 100.0])
def test_controller_uses_metres_for_gap_in_qualified_mode(domain):
    segment = SplineSegment(0.0, domain, stretched_line().coefficients.copy())
    controller = BaselineController(
        BaselineConfig(ego_front_offset_m=1.85, leader_rear_offset_m=2.46)
    )
    result = controller.step(
        ego_position=(10.0, 0.0),
        ego_yaw=0.0,
        ego_speed=2.0,
        ego_yaw_rate=0.0,
        ego_acceleration=0.0,
        ego_steering=0.0,
        leader_position=(20.0, 0.0),
        leader_speed=2.0,
        leader_yaw=0.0,
        measured=False,
        dt=0.05,
        reference_segments=(segment,),
        physical_station_metric=True,
    )
    expected = (
        10.0
        - controller.config.ego_front_offset_m
        - controller.config.leader_rear_offset_m
    )
    assert result.longitudinal.along_path_gap_m == pytest.approx(expected)
    station, _ = _project(
        (segment,), np.array([19.0, 0.0]), domain / 2, 2.0, physical_station_metric=True
    )
    assert segment.sample(station)[0] == pytest.approx(12.0)


def test_cubic_arc_and_inverse_agree_with_independent_dense_quadrature():
    segment = SplineSegment(
        10.0, 90.0, np.array([[2.0, 1.0], [6.0, 5.0], [-7.0, 1.0], [4.0, -3.0]])
    )
    dense = np.stack([segment.sample(s) for s in np.linspace(10.0, 90.0, 20001)])
    reference = np.linalg.norm(np.diff(dense, axis=0), axis=1).sum()
    actual = path_distance((segment,), 10.0, 90.0)
    assert actual == pytest.approx(reference, abs=1e-6)
    middle = advance_station((segment,), 10.0, actual * 0.6)
    assert advance_station((segment,), middle, -actual * 0.6) == pytest.approx(
        10.0, abs=1e-5
    )


def test_live_guard_advances_physical_metres_and_freeze_preserves_prefix():
    from pathlib import Path
    from types import SimpleNamespace
    from leader_following.config import load_benchmark
    from leader_following.control.following import FollowingController
    from leader_following.control.history_commitment import ProtectedHistoryPath

    adapter = FollowingController(
        load_benchmark(Path("configs/benchmark.toml")), enforce_support=True
    ).history_adapter
    adapter.path = SimpleNamespace(segments=(stretched_line(),))
    estimate = SimpleNamespace(valid=True, ego_odometry=(10.0, 0.0, 0.0))
    guard, distance, reason, station = adapter._guard(
        estimate, SimpleNamespace(follower_speed_mps=2.0), 0.05
    )
    assert not reason
    assert distance == pytest.approx(0.0)
    assert path_distance(adapter.path.segments, station, guard) == pytest.approx(
        2.0 * (adapter.preview_time_s + 0.05)
    )
    adapter._near_station = station
    stationary_ego = SimpleNamespace(follower_speed_mps=0.0)
    rollback = SimpleNamespace(valid=True, ego_odometry=(9.99, 0.0, 0.0))
    _, distance, reason, projected = adapter._guard(rollback, stationary_ego, 0.05)
    assert not reason and projected == station
    assert distance == pytest.approx(0.01)
    unsupported = SimpleNamespace(valid=True, ego_odometry=(8.0, 0.0, 0.0))
    _, distance, reason, _ = adapter._guard(unsupported, stationary_ego, 0.05)
    assert distance == pytest.approx(2.0)
    assert reason == "association_distance_exceeded"

    path = ProtectedHistoryPath(max_samples=100, max_segments=100)
    rows = [
        SimpleNamespace(
            timestamp_s=float(i),
            smoothed_state=(float(i), 0.01 * i * i, 1.0, 0.0),
            odometry_epoch=0,
            target_id=1,
            acquisition_id=0,
            observation_backed=True,
        )
        for i in range(20)
    ]
    path.revise(rows)
    original = path.segments
    guard = advance_station(original, original[0].start, 3.0)
    expected = [original[0].sample(s) for s in np.linspace(0.0, guard, 31)]
    assert path.freeze(guard)
    published = path.published[0]
    np.testing.assert_allclose(
        [published.sample(s) for s in np.linspace(0.0, guard, 31)], expected
    )
    assert path_distance(path.segments, 0.0, guard) == pytest.approx(3.0, abs=1e-7)
    assert published.stop == path.segments[1].start
    np.testing.assert_allclose(published.sample(guard), path.segments[1].sample(guard))
    across = advance_station(path.segments, guard - 0.1, 1.0)
    assert across > guard
    assert path_distance(path.segments, guard - 0.1, across) == pytest.approx(
        1.0, abs=1e-7
    )


def test_monotonic_projection_uses_supported_forward_boundary_at_standstill():
    segment = stretched_line()
    station, _ = _project(
        (segment,),
        np.array([9.99, 0.0]),
        50.0,
        20.0,
        physical_station_metric=True,
        minimum_station=50.0,
    )
    assert station == pytest.approx(50.0)
    assert np.linalg.norm(segment.sample(station) - (9.99, 0.0)) == pytest.approx(0.01)


def test_equidistant_branches_choose_nearest_physical_station():
    outbound = SplineSegment(
        0.0, 1024.0, np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    )
    inbound = SplineSegment(
        1024.0, 1025.0, np.array([[8.0, 0.0], [-8.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    )
    station, _ = _project(
        (outbound, inbound),
        np.array([4.0, 0.0]),
        1000.0,
        10.0,
        physical_station_metric=True,
    )
    assert station == pytest.approx(512.0)


def test_restricted_cubic_bounds_contain_dense_curve_and_projection_is_unchanged():
    rng = np.random.default_rng(276)
    for _ in range(12):
        segment = SplineSegment(0.0, 20.0, rng.normal(size=(4, 2))).restrict(13.0)
        low_x, low_y, high_x, high_y = segment_bounds(segment)
        points = np.stack([segment.sample(s) for s in np.linspace(0.0, 13.0, 1001)])
        assert np.all(points >= np.array([low_x, low_y]) - 1e-10)
        assert np.all(points <= np.array([high_x, high_y]) + 1e-10)
        point = rng.normal(size=2)
        old, _ = _project((segment,), point, None, 50.0)
        new, _ = _project((segment,), point, None, 50.0, physical_station_metric=True)
        np.testing.assert_allclose(segment.sample(new), segment.sample(old), atol=1e-8)
