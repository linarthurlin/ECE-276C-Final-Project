"""Exact-cache diagnostics must preserve mutable spline and float semantics."""

import struct

import numpy as np

from leader_following.control.baseline import SplineSegment
from leader_following.control.path_distance import _segment_distance
from scripts.diagnostics.profile_rtsnet_control import ExactDistanceCache


def curve():
    return SplineSegment(
        0.0,
        20.0,
        np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0], [0.2, -0.1]]),
    )


def same_float(left, right):
    assert struct.pack("!d", left) == struct.pack("!d", right)


def test_exact_distance_cache_invalidates_mutated_tail_and_parameter_basis():
    cache = ExactDistanceCache(_segment_distance)
    segment = curve()
    first = cache(segment, 2.0, 9.0)
    same_float(first, cache(segment, 2.0, 9.0))
    assert cache.stats["hits"] == 1
    segment.coefficients[1, 0] = 6.0
    changed = cache(segment, 2.0, 9.0)
    assert changed != first
    same_float(changed, _segment_distance(segment, 2.0, 9.0))
    restricted = segment.restrict(10.0)
    same_float(cache(restricted, 2.0, 9.0), _segment_distance(restricted, 2.0, 9.0))
    rebased = SplineSegment(0.0, 10.0, segment.coefficients.copy())
    assert cache(rebased, 2.0, 9.0) != changed
    assert cache.stats["misses"] == 4


def test_exact_distance_cache_preserves_order_dtype_and_signed_zero():
    cache = ExactDistanceCache(_segment_distance)
    segment = curve()
    for first, last in ((2.0, 9.0), (9.0, 2.0), (0.0, 0.0), (-0.0, 0.0)):
        same_float(cache(segment, first, last), _segment_distance(segment, first, last))
    assert cache.stats["misses"] == 4
    other_dtype = SplineSegment(0.0, 20.0, segment.coefficients.astype(np.float32))
    same_float(cache(other_dtype, 2.0, 9.0), _segment_distance(other_dtype, 2.0, 9.0))
    assert cache.stats["misses"] == 5


def test_exact_distance_cache_is_bounded_and_never_rounds_query_endpoints():
    cache = ExactDistanceCache(_segment_distance, maxsize=2)
    segment = curve()
    endpoints = (9.0, np.nextafter(9.0, np.inf), 10.0)
    for last in endpoints:
        same_float(cache(segment, 2.0, last), _segment_distance(segment, 2.0, last))
    assert cache.stats["misses"] == 3
    assert cache.stats["entries"] == 2
    cache(segment, 2.0, 9.0)
    assert cache.stats["misses"] == 4


def test_equivalence_probe_recomputes_sampled_cache_hits_bitwise():
    cache = ExactDistanceCache(_segment_distance, verify_hits=True)
    segment = curve()
    expected = cache(segment, 2.0, 9.0)
    for _ in range(256):
        same_float(cache(segment, 2.0, 9.0), expected)
    assert cache.stats["hits"] == 256
    assert cache.stats["verified_hits"] == 1
