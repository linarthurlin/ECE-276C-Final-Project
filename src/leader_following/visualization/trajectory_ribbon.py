"""Metric-width ground ribbons, shared by all observational views.

A ribbon illustrates the centre path expanded by half vehicle width. It is
not a collision certificate or a full swept rigid-body envelope on turns.
"""

from __future__ import annotations

import math
from typing import Iterable

from leader_following.visualization.transforms import camera_coordinates

Point = tuple[float, float]
Polygon = tuple[Point, ...]


def recorded_control_geometry(reference, frame, timestamp, *, baseline_extensions=False):
    """Sample the recorded normalized cubic; never fit or use observer truth."""
    if reference is None:
        return {}
    if (reference.get("schema_version") != 1
            or reference.get("coordinate_frame") != "ego_odometry_forward_left"
            or reference.get("polynomial_basis") != "ascending_power"
            or reference.get("parameterization") != "u=(station-start)/(parameter_stop-start)"
            or reference.get("capture_frame") != frame
            or not math.isclose(reference.get("capture_timestamp_s", math.nan), timestamp, abs_tol=1e-6)):
        raise ValueError("Unsupported or unsynchronized recorded control reference")
    ex, ey, yaw = reference["ego_pose"]
    if not all(math.isfinite(v) for v in (ex, ey, yaw)):
        raise ValueError("Nonfinite recorded reference pose")
    c, s = math.cos(yaw), math.sin(yaw)

    def local(point):
        x, y = point
        if not all(math.isfinite(v) for v in (x, y)):
            raise ValueError("Nonfinite recorded reference point")
        dx, dy = x - ex, y - ey
        return (c * dx + s * dy, -s * dx + c * dy)

    points = []
    sampled_segments = []
    for segment in reference["segments"]:
        start, stop, parameter_stop = (segment[k] for k in ("start", "stop", "parameter_stop"))
        coefficients = segment["coefficients"]
        # Reconstructing start + span can round below the recorded stop.
        # Allow only arithmetic roundoff; retain the original normalization.
        endpoint_roundoff = 8 * max(math.ulp(v) for v in (start, stop, parameter_stop))
        if (not all(math.isfinite(v) for v in (start, stop, parameter_stop))
                or not start < stop or parameter_stop <= start
                or stop - parameter_stop > endpoint_roundoff
                or len(coefficients) != 4
                or any(len(row) != 2 or not all(math.isfinite(v) for v in row) for row in coefficients)):
            raise ValueError("Invalid recorded control polynomial")
        # Dense evaluation of the original polynomial, with both domain endpoints.
        samples = []
        for i in range(33):
            u = (stop - start) * i / 32 / (parameter_stop - start)
            samples.append(local(tuple(sum(row[axis] * u ** power for power, row in enumerate(coefficients)) for axis in (0, 1))))
        points.extend(samples)
        sampled_segments.append(tuple(samples))
    extensions = ()
    supported = tuple(points)
    if baseline_extensions and len(sampled_segments) == 1:
        segment = reference["segments"][0]
        if (math.isclose(segment["stop"] - segment["start"], 80.0, abs_tol=1e-6)
                and all(v == 0 for row in segment["coefficients"][2:] for v in row)):
            extensions, supported = (sampled_segments[0],), ()
    if baseline_extensions and len(sampled_segments) >= 3:
        # BaselinePath.geometry publishes exactly one tangent at each end.
        # Verify that identity before assigning extrapolation semantics.
        endpoints = (reference["segments"][0], reference["segments"][-1])
        if not all(all(v == 0 for row in segment["coefficients"][2:] for v in row)
                   and math.isclose(segment["stop"] - segment["start"], 40.0, abs_tol=1e-6)
                   for segment in endpoints):
            raise ValueError("Baseline tangent extension identity is unsupported")
        extensions = (sampled_segments[0], sampled_segments[-1])
        supported = tuple(point for segment in sampled_segments[1:-1] for point in segment)
    preview_error = None
    preview_origin = reference["preview"].get("ego_preview_xy_m")
    if preview_origin is not None:
        preview_error = local(reference["preview"]["point_xy_m"])[1] - local(preview_origin)[1]
    return {
        "points": tuple(points),
        "supported": supported,
        "extensions": extensions,
        "preview_lateral_error": preview_error,
        "association": local(reference["association"]["point_xy_m"]),
        "preview": local(reference["preview"]["point_xy_m"]),
        "reduced": tuple(local(p) for p in reference.get("reduced_history_xy_m", ())),
        "raw": tuple([local(reference["raw_observation_xy_m"])]) if reference.get("raw_observation_xy_m") is not None else (),
        "committed": tuple(local(p["position_xy_m"]) for p in (reference.get("committed_this_update") or ())),
    }


def reference_layers(record):
    """Style the exact recorded reference; retain all extrapolated geometry."""
    extensions = getattr(record, "extrapolated_reference_ego_xy", ())
    if extensions:
        return ((record.supported_reference_ego_xy, "CONTROL REF", False),) + tuple(
            (points, "TANGENT EXTENSION", True) for points in extensions
        )
    points, label = reference_trajectory(record)
    return ((points, label, False),) if points else ()


def reference_trajectory(record) -> tuple[tuple[Point, ...], str]:
    """Never substitute observer route/GT for an absent controller reference."""
    if len(record.predicted_horizon_ego_xy) >= 2:
        return record.predicted_horizon_ego_xy, "CONTROL REF"
    if len(record.breadcrumb_ego_xy) >= 2:
        return record.breadcrumb_ego_xy, "HISTORY REF"
    return (), "REF NOT RECORDED"


def ribbon_mesh(points: Iterable[Point], width_m: float) -> tuple[Polygon, ...]:
    """Expand finite segments in metres with bounded round joins.

    Separate contours are filled in one winding path to avoid dark alpha seams.
    Nonfinite samples break the strip; repeated samples do not create normals.
    """
    if not math.isfinite(width_m) or width_m <= 0:
        raise ValueError("Vehicle ribbon width must be finite and positive")
    half = width_m * 0.5
    polygons: list[Polygon] = []
    previous = None
    prior_direction = None
    for raw in points:
        x, y = raw
        if not math.isfinite(x) or not math.isfinite(y):
            previous = prior_direction = None
            continue
        point = (float(x), float(y))
        if previous is not None:
            dx, dy = point[0] - previous[0], point[1] - previous[1]
            distance = math.hypot(dx, dy)
            if distance <= 1e-8:
                continue
            direction = (dx / distance, dy / distance)
            nx, ny = -direction[1] * half, direction[0] * half
            polygons.append(
                (
                    (previous[0] + nx, previous[1] + ny),
                    (previous[0] - nx, previous[1] - ny),
                    (point[0] - nx, point[1] - ny),
                    (point[0] + nx, point[1] + ny),
                )
            )
            if (
                prior_direction is not None
                and abs(
                    prior_direction[0] * direction[1]
                    - prior_direction[1] * direction[0]
                )
                > 1e-6
            ):
                polygons.append(
                    tuple(
                        (
                            previous[0] + half * math.cos(k * math.tau / 16),
                            previous[1] + half * math.sin(k * math.tau / 16),
                        )
                        for k in range(16)
                    )
                )
            prior_direction = direction
        previous = point
    return tuple(polygons)


def project_ribbon_polygon(polygon: Polygon, mount, *, near_m: float = 0.25) -> Polygon:
    """Clip a metric polygon at the camera near plane before perspective divide."""
    vertices = camera_coordinates(polygon, mount)
    if not vertices:
        return ()
    clipped = []
    previous = vertices[-1]
    for current in vertices:
        previous_inside, inside = previous[2] >= near_m, current[2] >= near_m
        if previous_inside != inside:
            fraction = (near_m - previous[2]) / (current[2] - previous[2])
            clipped.append(
                tuple(
                    previous[k] + fraction * (current[k] - previous[k])
                    for k in range(3)
                )
            )
        if inside:
            clipped.append(current)
        previous = current
    if len(clipped) < 3:
        return ()
    focal = mount.image_width / (2.0 * math.tan(math.radians(mount.fov) * 0.5))
    return tuple(
        (
            mount.image_width / 2 + focal * right / depth,
            mount.image_height / 2 - focal * up / depth,
        )
        for right, up, depth in clipped
    )


def project_centerline(points: Iterable[Point], mount, *, near_m: float = 0.25):
    """Project individual segments without bridging missing or behind-camera gaps."""
    previous = None
    focal = mount.image_width / (2.0 * math.tan(math.radians(mount.fov) * 0.5))
    segments = []
    for point in points:
        if not all(math.isfinite(v) for v in point):
            previous = None
            continue
        current = camera_coordinates([point], mount)[0]
        if previous is not None and (previous[2] >= near_m or current[2] >= near_m):
            start, end = previous, current
            if (start[2] >= near_m) != (end[2] >= near_m):
                fraction = (near_m - start[2]) / (end[2] - start[2])
                intersection = tuple(
                    start[k] + fraction * (end[k] - start[k]) for k in range(3)
                )
                if start[2] < near_m:
                    start = intersection
                else:
                    end = intersection
            segments.append(
                tuple(
                    (
                        mount.image_width / 2 + focal * p[0] / p[2],
                        mount.image_height / 2 - focal * p[1] / p[2],
                    )
                    for p in (start, end)
                )
            )
        previous = current
    return tuple(segments)


def draw_ribbon(canvas, polygons, project, color: str, alpha: int) -> None:
    """Draw all strip contours in one pass, including at curved joins."""
    import skia
    from leader_following.visualization.skia_canvas import make_fill

    path = skia.Path()
    for polygon in polygons:
        pixels = project(polygon)
        if len(pixels) < 3:
            continue
        path.moveTo(*pixels[0])
        for pixel in pixels[1:]:
            path.lineTo(*pixel)
        path.close()
    canvas.drawPath(path, make_fill(color, alpha))
