"""Camera-only ground-path clipping at the recorded front bumper plane."""

import math


def front_bumper_x(observer):
    """Read the forward body boundary in the ego actor frame, in metres."""
    ego = (observer.get("physical") or {}).get("ego") or {}
    center, extent = ego.get("bbox_center_local_m"), ego.get("bbox_extent_m")
    if (not isinstance(center, (list, tuple)) or len(center) != 3
            or not isinstance(extent, (list, tuple)) or len(extent) != 3):
        return None
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (*center, *extent)):
        return None
    return center[0] + extent[0] if extent[0] > 0 else None


def clip_polygon_ahead(polygon, front_x):
    """Clip a metric-width ground polygon before camera projection."""
    if not polygon:
        return ()
    clipped = []
    previous = polygon[-1]
    for current in polygon:
        if (previous[0] >= front_x) != (current[0] >= front_x):
            fraction = (front_x - previous[0]) / (current[0] - previous[0])
            clipped.append((front_x, previous[1] + fraction * (current[1] - previous[1])))
        if current[0] >= front_x:
            clipped.append(current)
        previous = current
    return tuple(clipped)


def clip_path_ahead(points, front_x):
    """Keep separate forward portions; never bridge a rearward or missing span."""
    sections, section = [], []
    previous = None
    for point in points:
        if not all(math.isfinite(v) for v in point):
            if len(section) > 1:
                sections.append(tuple(section))
            section, previous = [], None
            continue
        if previous is not None:
            a, b = previous, point
            inside_a, inside_b = a[0] >= front_x, b[0] >= front_x
            if inside_a != inside_b:
                fraction = (front_x - a[0]) / (b[0] - a[0])
                crossing = (front_x, a[1] + fraction * (b[1] - a[1]))
                a, b = (a, crossing) if inside_a else (crossing, b)
            if inside_a or inside_b:
                if not section:
                    section.append(a)
                section.append(b)
            if not inside_b and section:
                if len(section) > 1:
                    sections.append(tuple(section))
                section = []
        previous = point
    if len(section) > 1:
        sections.append(tuple(section))
    return tuple(sections)
