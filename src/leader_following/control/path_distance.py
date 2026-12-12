"""Physical distances along immutable polynomial paths, independent of fit knots.

Spline station is a chord-based fit parameter. Its difference need not equal
metres along the fitted curve, especially when observations contain jitter.
These operations leave the original parameter basis and coefficients intact.
"""

from collections import OrderedDict
from functools import lru_cache
import struct

import numpy as np

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)
_DISTANCE_CACHE_MAXSIZE = 4096
_distance_cache = OrderedDict()


def _bounds(coefficients, high):
    start = coefficients[0]
    end = np.polynomial.polynomial.polyval(high, coefficients)
    derivative = (
        coefficients[1] + 2 * high * coefficients[2] + 3 * high**2 * coefficients[3]
    )
    controls = np.stack(
        (start, start + high * coefficients[1] / 3, end - high * derivative / 3, end)
    )
    return (*controls.min(axis=0), *controls.max(axis=0))


@lru_cache(maxsize=4096)
def _published_bounds(coefficients_bytes, high):
    return _bounds(
        np.frombuffer(coefficients_bytes, dtype=np.float64).reshape(4, 2), high
    )


def segment_bounds(segment):
    """Conservative cubic Bezier control-hull AABB, including restricted basis."""
    high = (segment.stop - segment.start) / segment.parameter_span
    if not segment.coefficients.flags.writeable:
        return _published_bounds(
            np.asarray(segment.coefficients, dtype=np.float64).tobytes(), high
        )
    return _bounds(segment.coefficients, high)


def _integral(coefficients, low, high, depth=0):
    def gauss(a, b):
        u = (a + b) / 2 + (b - a) / 2 * _NODES
        velocity = (
            coefficients[1]
            + 2 * u[:, None] * coefficients[2]
            + 3 * u[:, None] ** 2 * coefficients[3]
        )
        return float((b - a) / 2 * (_WEIGHTS @ np.linalg.norm(velocity, axis=1)))

    whole = gauss(low, high)
    mid = (low + high) / 2
    split = gauss(low, mid) + gauss(mid, high)
    if depth >= 8 or abs(split - whole) <= 1e-8 * (1 + split):
        return split
    return _integral(coefficients, low, mid, depth + 1) + _integral(
        coefficients, mid, high, depth + 1
    )


@lru_cache(maxsize=4096)
def _published_length(coefficients_bytes, high):
    coefficients = np.frombuffer(coefficients_bytes, dtype=np.float64).reshape(4, 2)
    return _integral(coefficients, 0.0, high)


def _segment_distance_uncached(segment, first, last):
    low = (first - segment.start) / segment.parameter_span
    high = (last - segment.start) / segment.parameter_span
    if not np.any(segment.coefficients[2:]):
        return float(np.linalg.norm(segment.coefficients[1]) * (high - low))
    # Preserve the original immutable-length fast path on an exact-query miss.
    if (
        first == segment.start
        and last == segment.stop
        and not segment.coefficients.flags.writeable
    ):
        return _published_length(
            np.asarray(segment.coefficients, dtype=np.float64).tobytes(), high
        )
    return _integral(segment.coefficients, low, high)


def _segment_distance(segment, first, last):
    """Memoize exact queries across callers; misses retain the original math."""
    coefficients = segment.coefficients
    key = (
        coefficients.tobytes(order="C"),
        coefficients.dtype.str,
        coefficients.shape,
        bool(coefficients.flags.writeable),
        struct.pack(
            "=5d", segment.start, segment.stop, segment.parameter_span, first, last
        ),
    )
    try:
        result = _distance_cache.pop(key)
    except KeyError:
        result = _segment_distance_uncached(segment, first, last)
    _distance_cache[key] = result
    if len(_distance_cache) > _DISTANCE_CACHE_MAXSIZE:
        _distance_cache.popitem(last=False)
    return result


def path_distance(segments, first, last):
    """Signed geometric arc length between two existing parameter stations."""
    if last < first:
        return -path_distance(segments, last, first)
    if first < segments[0].start - 1e-8 or last > segments[-1].stop + 1e-8:
        raise ValueError("Physical distance is outside the path domain")
    return sum(
        _segment_distance(s, max(first, s.start), min(last, s.stop))
        for s in segments
        if max(first, s.start) < min(last, s.stop)
    )


def advance_station(segments, station, distance_m):
    """Invert geometric travel; return None when observed support is too short."""
    if distance_m == 0:
        return station
    forward = distance_m > 0
    remaining = abs(distance_m)
    cursor = station
    for segment in segments if forward else reversed(segments):
        boundary = segment.stop if forward else segment.start
        if (forward and boundary <= cursor) or (not forward and boundary >= cursor):
            continue
        length = abs(
            _segment_distance(segment, min(cursor, boundary), max(cursor, boundary))
        )
        if remaining > length + 1e-9:
            remaining -= length
            cursor = boundary
            continue
        if length <= 1e-12:
            return cursor
        low, high = 0.0, 1.0
        fraction = min(1.0, remaining / length)
        for _ in range(32):
            position = cursor + fraction * (boundary - cursor)
            travelled = abs(
                _segment_distance(segment, min(cursor, position), max(cursor, position))
            )
            error = travelled - remaining
            if abs(error) <= 1e-7:
                return float(position)
            if error < 0:
                low = fraction
            else:
                high = fraction
            u = (position - segment.start) / segment.parameter_span
            derivative = (
                segment.coefficients[1]
                + 2 * u * segment.coefficients[2]
                + 3 * u * u * segment.coefficients[3]
            )
            slope = float(
                np.linalg.norm(derivative)
                / segment.parameter_span
                * abs(boundary - cursor)
            )
            proposal = fraction - error / slope if slope > 1e-12 else (low + high) / 2
            fraction = proposal if low < proposal < high else (low + high) / 2
        return float(cursor + fraction * (boundary - cursor))
    return None


def station_window(segments, near, radius_m):
    if near is None:
        return segments[0].start, segments[-1].stop
    near = float(np.clip(near, segments[0].start, segments[-1].stop))
    low = advance_station(segments, near, -radius_m)
    high = advance_station(segments, near, radius_m)
    return (
        segments[0].start if low is None else low,
        segments[-1].stop if high is None else high,
    )


def nearer_station(segments, near, candidate, previous):
    """Compare arc distances without integrating candidates on the same side.

    Arc length is monotone in the fit parameter even on a spatially folding
    curve. Only candidates straddling near need explicit metric conversion.
    """
    if candidate == previous:
        return False
    if candidate <= near and previous <= near:
        return candidate > previous
    if candidate >= near and previous >= near:
        return candidate < previous
    return abs(path_distance(segments, near, candidate)) < abs(
        path_distance(segments, near, previous)
    )
