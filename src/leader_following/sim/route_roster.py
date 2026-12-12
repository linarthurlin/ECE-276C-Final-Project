"""Pure route-family grouping and deterministic split reservation."""

from collections import defaultdict
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence


def _points(route: Mapping) -> tuple[tuple[float, float, float], ...]:
    points = []
    for point in route.get("xyz", ()):
        coordinates = tuple(float(axis) for axis in point)
        if len(coordinates) == 2:
            coordinates += (0.0,)
        if len(coordinates) != 3 or not all(math.isfinite(axis) for axis in coordinates):
            raise ValueError("Route xyz must contain finite two- or three-dimensional points")
        if not points or coordinates != points[-1]:
            points.append(coordinates)
    if len(points) < 2:
        raise ValueError("Each route needs at least two distinct xyz points")
    return tuple(points)


def _resample(points: Sequence[tuple[float, float, float]], spacing: float):
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    count = int(math.floor(total / spacing))
    targets = [index * spacing for index in range(count + 1)]
    if total - targets[-1] > 1e-9:
        targets.append(total)
    else:
        targets[-1] = total
    result, segment, start = [], 0, 0.0
    for target in targets:
        while segment < len(lengths) - 1 and target > start + lengths[segment]:
            start += lengths[segment]
            segment += 1
        fraction = min(1.0, max(0.0, (target - start) / lengths[segment]))
        result.append(tuple(a + fraction * (b - a) for a, b in zip(points[segment], points[segment + 1])))
    return tuple(result)


def _route_digest(points) -> str:
    payload = json.dumps(points, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _bucket(point, cell):
    return math.floor(point[0] / cell), math.floor(point[1] / cell)


def _shared_run_at_least(first, second, tolerance, minimum, spacing):
    cell = tolerance
    buckets = defaultdict(list)
    for point in second:
        buckets[_bucket(point, cell)].append(point)
    radius = math.ceil(tolerance / cell)
    matched_run = 0
    needed = math.floor(minimum / spacing) + 1
    limit_squared = tolerance * tolerance
    for point in first:
        bx, by = _bucket(point, cell)
        matched = any(
            (point[0] - other[0]) ** 2 + (point[1] - other[1]) ** 2 <= limit_squared
            for x in range(bx - radius, bx + radius + 1)
            for y in range(by - radius, by + radius + 1)
            for other in buckets.get((x, y), ())
        )
        matched_run = matched_run + 1 if matched else 0
        if matched_run >= needed:
            return True
    return False


def group_route_families(
    routes: Iterable[Mapping],
    *,
    sample_spacing_m: float = 2.0,
    overlap_tolerance_m: float = 5.0,
    shared_corridor_min_m: float = 20.0,
):
    """Add stable route hashes/family IDs, grouping reverse and shared corridors.

    A short crossing is not a shared route family: routes must remain within the
    spatial tolerance for a contiguous corridor of at least shared_corridor_min_m.
    """
    for name, value in (
        ("sample spacing", sample_spacing_m),
        ("overlap tolerance", overlap_tolerance_m),
        ("minimum shared corridor", shared_corridor_min_m),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("{} must be finite and positive".format(name))

    rows = []
    for source in routes:
        row = dict(source)
        map_name = row.get("map")
        if not isinstance(map_name, str) or not map_name:
            raise ValueError("Every route needs a nonempty map")
        points = _points(row)
        digest = _route_digest(points)
        row["xyz"] = [list(point) for point in points]
        row["route_sha256"] = digest
        row.setdefault("route_id", "{}-{}".format(map_name, digest[:12]))
        row["length_m"] = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        rows.append(row)

    route_ids = [row["route_id"] for row in rows]
    if len(set(route_ids)) != len(route_ids):
        raise ValueError("Route IDs must be unique")

    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first, second):
        a, b = find(first), find(second)
        if a != b:
            parents[max(a, b)] = min(a, b)

    samples = [_resample(_points(row), sample_spacing_m) for row in rows]
    spatial_index = defaultdict(set)
    cell = overlap_tolerance_m
    bucket_radius = math.ceil(overlap_tolerance_m / cell)
    for index, row in enumerate(rows):
        possible = set()
        for point in samples[index]:
            bx, by = _bucket(point, cell)
            for x in range(bx - bucket_radius, bx + bucket_radius + 1):
                for y in range(by - bucket_radius, by + bucket_radius + 1):
                    possible.update(spatial_index[(row["map"], x, y)])
        for previous in sorted(possible):
            if _shared_run_at_least(
                samples[index], samples[previous], overlap_tolerance_m,
                shared_corridor_min_m, sample_spacing_m,
            ):
                union(index, previous)
        for point in samples[index]:
            spatial_index[(row["map"], *_bucket(point, cell))].add(index)

    members = defaultdict(list)
    for index, row in enumerate(rows):
        members[find(index)].append(row["route_id"])
    family_ids = {
        root: "{}-family-{}".format(
            rows[root]["map"],
            hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()[:12],
        )
        for root, ids in members.items()
    }
    for index, row in enumerate(rows):
        row["family_id"] = family_ids[find(index)]
    return rows


def reserve_splits(routes: Iterable[Mapping], requirements: Mapping):
    """Reserve route families deterministically; return rows and split shortages.

    Each requirement accepts ``maps`` (ordered), optional ``curvature_class``
    and ``min_length_m``, ``count``, and optional ``distinct_maps``.
    """
    source = tuple(routes)
    rows = (
        [dict(row) for row in source]
        if all("family_id" in row and "route_sha256" in row for row in source)
        else group_route_families(source)
    )
    assigned_families = set()
    reserved = []
    shortages = {}
    for split, requirement in requirements.items():
        maps = tuple(requirement.get("maps", ()))
        count = requirement.get("count", 0)
        distinct_maps = requirement.get("distinct_maps", 1 if count else 0)
        minimum = requirement.get("min_length_m", 0.0)
        if type(count) is not int or count < 0:
            raise ValueError("Reservation count must be a nonnegative integer")
        if type(distinct_maps) is not int or distinct_maps < 0:
            raise ValueError("distinct_maps must be a nonnegative integer")
        if not math.isfinite(minimum) or minimum < 0:
            raise ValueError("min_length_m must be finite and nonnegative")
        allowed_classes = requirement.get("curvature_class")
        if isinstance(allowed_classes, str):
            allowed_classes = {allowed_classes}
        elif allowed_classes is not None:
            allowed_classes = set(allowed_classes)

        candidates = [
            row for row in rows
            if row["map"] in maps
            and row["length_m"] + 1e-9 >= minimum
            and (allowed_classes is None or row.get("curvature_class") in allowed_classes)
            and row["family_id"] not in assigned_families
        ]
        by_map = {
            map_name: sorted(
                (row for row in candidates if row["map"] == map_name),
                key=lambda row: row["route_id"],
            )
            for map_name in maps
        }
        chosen = []
        chosen_families = set()
        for map_name in maps:
            candidate = next(
                (row for row in by_map[map_name] if row["family_id"] not in chosen_families),
                None,
            )
            if candidate is not None and len(chosen) < min(count, distinct_maps):
                chosen.append(candidate)
                chosen_families.add(candidate["family_id"])
        for map_name in maps:
            for candidate in by_map[map_name]:
                if len(chosen) >= count:
                    break
                if candidate["family_id"] in chosen_families:
                    continue
                chosen.append(candidate)
                chosen_families.add(candidate["family_id"])
            if len(chosen) >= count:
                break

        distinct_count = len({row["map"] for row in chosen})
        missing = max(count - len(chosen), distinct_maps - distinct_count)
        if missing:
            shortages[split] = missing
        for row in chosen:
            assigned_families.add(row["family_id"])
            reserved.append({
                **row,
                "split": split,
                "family_split": split,
                "status": "reserved",
                "actual_status": "reserved",
                "seed": row.get("seed"),
            })
    return reserved, shortages


def speed_profile_distance_m(profile_mps, start_s, end_s):
    """Integrate [time_s, speed_mps] samples with linear interpolation/end hold.

    Pass measured/estimated speeds to predict consumed warm-up distance. Command
    schedules are only a planning estimate; capture must validate observed geometry.
    """
    if not all(math.isfinite(v) for v in (start_s, end_s)) or not 0 <= start_s <= end_s:
        raise ValueError('REJECT: speed integration needs 0 <= start_s <= end_s')
    samples = []
    for row in profile_mps:
        if len(row) != 2:
            raise ValueError('REJECT: speed samples need [time_s, speed_mps]')
        time, speed = map(float, row)
        if (not all(math.isfinite(v) for v in (time, speed)) or time < 0 or speed < 0
                or (samples and time <= samples[-1][0])):
            raise ValueError('REJECT: speed samples need finite increasing times and nonnegative speeds')
        samples.append((time, speed))
    if not samples or samples[0][0] != 0:
        raise ValueError('REJECT: speed profile must start at time zero')

    def value_at(time):
        for (left, first), (right, second) in zip(samples, samples[1:]):
            if time <= right:
                return first + (second - first) * (time - left) / (right - left)
        return samples[-1][1]

    times = [start_s, *(t for t, _ in samples if start_s < t < end_s), end_s]
    return sum((right - left) * (value_at(left) + value_at(right)) / 2
               for left, right in zip(times, times[1:]))


def _planar_route(points):
    try:
        coordinates = _points({'xyz': points})
    except (ValueError, TypeError) as error:
        raise ValueError(f'REJECT: invalid route geometry: {error}') from error
    # Station is horizontal travelled distance, consistent with yaw curvature.
    rows = [coordinates[0]]
    for point in coordinates[1:]:
        if math.dist(point[:2], rows[-1][:2]) > 1e-8:
            rows.append(point)
    if len(rows) < 2:
        raise ValueError('REJECT: route needs two distinct horizontal positions')
    stations = [0.0]
    for first, second in zip(rows, rows[1:]):
        stations.append(stations[-1] + math.dist(first[:2], second[:2]))
    return rows, stations


def _clip_route(points, stations, start, end):
    """Interpolate only crop endpoints, retaining every interior source vertex."""
    def at(target):
        for index, right in enumerate(stations[1:]):
            if target <= right + 1e-9:
                fraction = min(1.0, max(0.0, (target - stations[index]) / (right - stations[index])))
                return [a + fraction * (b - a) for a, b in zip(points[index], points[index + 1])]
        return list(points[-1])

    return [at(start), *(list(p) for p, s in zip(points, stations) if start < s < end), at(end)]


def _scoring_geometry(points):
    """Polyline geometry with robust signed turn lobes, independent of waypoint count.

    Curvature below .002/m is ignored for sign runs; each surviving signed lobe
    must turn >=3 degrees. S-curves require opposite lobes and >=12 degrees total
    turn. A >=150-degree net turn with >=80% directional consistency is a U-turn
    or roundabout. Remaining curves are sharp at >=.08/m peak curvature. These
    are label thresholds, not a vehicle feasibility or lateral-acceleration gate.
    """
    rows, _ = _planar_route(points)
    # Collinear subdivision changes no geometry and must not change curvature.
    corners = []
    for point in rows:
        while len(corners) >= 2:
            first, second = corners[-2:]
            ax, ay = second[0] - first[0], second[1] - first[1]
            bx, by = point[0] - second[0], point[1] - second[1]
            if abs(math.atan2(ax*by - ay*bx, ax*bx + ay*by)) > 1e-9:
                break
            corners.pop()
        corners.append(point)
    rows, stations = _planar_route(corners)
    lengths = [b - a for a, b in zip(stations, stations[1:])]
    headings = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(rows, rows[1:])]
    changes = [math.remainder(b - a, math.tau) for a, b in zip(headings, headings[1:])]
    turn_densities = [turn / min(a, b) for turn, a, b in zip(changes, lengths, lengths[1:])]
    # Three-point circumcircle curvature uses both neighboring chord lengths.
    # A crop can leave 1 mm of an original chord without changing its heading;
    # that endpoint is not an independent high-curvature observation. Continue
    # the next supported estimate only for a consistent smooth signed turn.
    curvatures = []
    for index, turn in enumerate(changes):
        chord = math.dist(rows[index][:2], rows[index + 2][:2])
        value = (2*math.sin(turn) / chord if chord > 1e-8 and abs(turn) < math.pi/2
                 else 2*turn / (lengths[index] + lengths[index + 1]))
        curvatures.append(value)
    if len(changes) >= 2:
        if (lengths[0] < .25*lengths[1] and changes[0]*changes[1] > 0
                and abs(changes[0]) <= 1.5*abs(changes[1])):
            curvatures[0] = curvatures[1]
        if (lengths[-1] < .25*lengths[-2] and changes[-1]*changes[-2] > 0
                and abs(changes[-1]) <= 1.5*abs(changes[-2])):
            curvatures[-1] = curvatures[-2]
    runs = []
    for index, (turn, curvature) in enumerate(zip(changes, turn_densities)):
        if abs(curvature) < .002:
            continue
        sign = 1 if turn > 0 else -1
        if not runs or runs[-1]['sign'] != sign:
            runs.append({'sign': sign, 'turn': 0.0, 'indices': []})
        runs[-1]['turn'] += abs(turn)
        runs[-1]['indices'].append(index)
    runs = [run for run in runs if math.degrees(run['turn']) >= 3.0 - 1e-9]
    signs = [run['sign'] for run in runs]
    sign_changes = sum(a != b for a, b in zip(signs, signs[1:]))
    total = sum(run['turn'] for run in runs)
    net = sum(run['sign'] * run['turn'] for run in runs)
    maximum = max(map(abs, curvatures), default=0.0)
    if abs(math.degrees(net)) >= 150 and abs(net) >= .8 * total:
        kind = 'roundabout_uturn'
    elif sign_changes >= 1 and math.degrees(total) >= 12:
        kind = 's_curve'
    elif runs:
        kind = 'sharp_turn' if maximum >= .08 else 'gentle_curve'
    else:
        kind = 'straight'
    indices = [index for run in runs for index in run['indices']]
    support = None
    if indices:
        first, last = min(indices), max(indices)
        # Include tangent on each side without demanding the entire long straight.
        support = [stations[first + 1] - min(lengths[first:first + 2]) / 2,
                   stations[last + 1] + min(lengths[last:last + 2]) / 2]
    return {
        'class': kind,
        'length_m': stations[-1],
        'net_heading_change_deg': math.degrees(net),
        'absolute_heading_change_deg': math.degrees(total),
        'maximum_abs_curvature_1pm': maximum,
        'sign_changes': sign_changes,
        'target_support_m': support,
    }


def validate_scoring_geometry(points, expected_class, *, scoring_start_m=0.0,
                              scoring_distance_m=None, target_support_m=None,
                              max_curvature_1pm=None):
    """Validate only an exact scoring station interval; never silently retag.

    Input can be planned route XYZ or observed scoring trajectory XY. Stations
    are horizontal metres. Optional target_support_m is in the same station
    frame and requires the complete planned maneuver inside the scoring window.
    Observed trajectories should be supplied after removing pre-roll samples.
    Returns geometry evidence or raises ValueError with a REJECT reason.
    """
    if expected_class not in {'straight', 'gentle_curve', 'sharp_turn', 's_curve', 'roundabout_uturn'}:
        raise ValueError(f'REJECT: unknown geometry class {expected_class}')
    rows, stations = _planar_route(points)
    distance = stations[-1] - scoring_start_m if scoring_distance_m is None else scoring_distance_m
    end = scoring_start_m + distance
    if (not all(math.isfinite(v) for v in (scoring_start_m, distance, end))
            or scoring_start_m < 0 or distance <= 0 or end > stations[-1] + 1e-8):
        raise ValueError('REJECT: scoring window is empty or exceeds route length')
    if target_support_m is not None:
        first, last = target_support_m
        if (not all(math.isfinite(v) for v in (first, last)) or first > last
                or first < scoring_start_m - 1e-8 or last > end + 1e-8):
            raise ValueError('REJECT: scoring window does not contain complete target geometry')
    geometry = _scoring_geometry(_clip_route(rows, stations, scoring_start_m, min(end, stations[-1])))
    if geometry['class'] != expected_class:
        raise ValueError(f"REJECT: expected {expected_class}, scoring window contains {geometry['class']}")
    if max_curvature_1pm is not None:
        if not math.isfinite(max_curvature_1pm) or max_curvature_1pm <= 0:
            raise ValueError('REJECT: maximum curvature must be finite and positive')
        if geometry['maximum_abs_curvature_1pm'] > max_curvature_1pm + 1e-9:
            raise ValueError('REJECT: scoring curvature exceeds steering envelope')
    return {**geometry, 'scoring_start_m': scoring_start_m, 'scoring_end_m': end}


def slice_scoring_route(points, expected_class, *, pre_roll_s, pre_roll_speed_profile_mps,
                        scoring_duration_s, scoring_speed_profile_mps, initial_station_m=0.0,
                        max_curvature_1pm=None):
    """Crop an unchanged polyline so its complete target follows pre-roll.

    Both profiles are local to their own phase and measured in seconds/metres per
    second. initial_station_m accounts for the leader's spawn gap along the route.
    Insufficient lead-in, scoring distance, run-out or label agreement is REJECT.
    """
    if not math.isfinite(initial_station_m) or initial_station_m < 0:
        raise ValueError('REJECT: initial station must be finite and nonnegative')
    warmup = speed_profile_distance_m(pre_roll_speed_profile_mps, 0, pre_roll_s)
    distance = speed_profile_distance_m(scoring_speed_profile_mps, 0, scoring_duration_s)
    if distance <= 0:
        raise ValueError('REJECT: scoring window does not contain complete target geometry')
    rows, stations = _planar_route(points)
    support = None if expected_class == 'straight' else _scoring_geometry(rows)['target_support_m']
    scoring_start = initial_station_m + warmup
    if support is None:
        start = 0.0
    else:
        if support[1] - support[0] > distance + 1e-8:
            raise ValueError('REJECT: scoring window cannot contain complete target geometry')
        if support[0] < scoring_start - 1e-8:
            raise ValueError('REJECT: insufficient lead-in for pre-roll and initial station')
        # Leave up to 2 m of straight before the complete target, limited by slack.
        margin = min(2.0, (distance - (support[1] - support[0])) / 2,
                     support[0] - scoring_start)
        start = support[0] - scoring_start - margin
    end = start + scoring_start + distance
    if end > stations[-1] + 1e-8:
        raise ValueError('REJECT: scoring window exceeds route length')
    # Retain run-out: the physical driver needs future waypoints past scoring.
    cropped = _clip_route(rows, stations, start, stations[-1])
    local_support = None if support is None else [value - start for value in support]
    geometry = validate_scoring_geometry(
        cropped, expected_class, scoring_start_m=scoring_start, scoring_distance_m=distance,
        target_support_m=local_support, max_curvature_1pm=max_curvature_1pm,
    )
    return {'xyz': cropped, 'source_start_m': start, 'source_end_m': stations[-1],
            'pre_roll_distance_m': warmup, 'scoring_start_m': scoring_start,
            'scoring_end_m': scoring_start + distance, 'target_support_m': local_support,
            'scoring_geometry': geometry}


def validate_capture_scoring_geometry(route_points, scoring_positions, expected_class, *,
                                      target_support_m=None, route_index_hints=None,
                                      max_route_deviation_m=5.0, ego_speed_mps=None):
    """Check observed scoring XY shape and complete planned route-station support.

    Supply the scoring boundary and every subsequent leader position, never
    pre-roll. Optional hints are monotone nearest-vertex driver indices sampled
    with those positions, in the original route vertex frame. Hints restrict
    projection to their adjacent segments. Without hints a self-crossing or
    folded route with equally near, distinct stations is REJECT, not guessed.
    Projected stations must move forward within 1 mm roundoff while moving.
    When aligned ego_speed_mps telemetry is supplied, stopped samples (at or
    below 0.25 m/s) may rebound up to 1 cm cumulatively from the stop maximum.
    Every position must stay within max_route_deviation_m of the selected route corridor.
    The default 5 m is an explicit projection guard, not physical qualification.
    """
    if not math.isfinite(max_route_deviation_m) or max_route_deviation_m <= 0:
        raise ValueError('REJECT: maximum route deviation must be finite and positive')
    route_points = tuple(route_points)
    route, stations = _planar_route(route_points)
    observed = []
    for point in scoring_positions:
        coordinates = tuple(float(axis) for axis in point)
        if len(coordinates) not in (2, 3) or not all(math.isfinite(v) for v in coordinates):
            raise ValueError('REJECT: observed positions need finite XY or XYZ')
        observed.append(coordinates[:2])
    if len(observed) < 2:
        raise ValueError('REJECT: scoring needs boundary and observed positions')
    speeds = None if ego_speed_mps is None else tuple(float(speed) for speed in ego_speed_mps)
    if speeds is not None and (len(speeds) != len(observed)
                               or not all(math.isfinite(speed) and speed >= 0 for speed in speeds)):
        raise ValueError('REJECT: ego speeds must be finite, nonnegative, and aligned to scoring positions')
    hints = None if route_index_hints is None else tuple(route_index_hints)
    if hints is not None:
        if (len(hints) != len(observed) or len(route) != len(route_points)
                or any(type(hint) is not int or not 0 <= hint < len(route) for hint in hints)
                or any(a > b for a, b in zip(hints, hints[1:]))):
            raise ValueError('REJECT: route index hints must be aligned, monotone original vertex indices')
    projected, deviations = [], []
    stopped_peak = None
    for sample, point in enumerate(observed):
        indices = (range(len(route) - 1) if hints is None else
                   range(max(0, hints[sample] - 1), min(len(route) - 1, hints[sample] + 1)))
        candidates = []
        for index in indices:
            first, second = route[index:index + 2]
            dx, dy = second[0] - first[0], second[1] - first[1]
            fraction = min(1.0, max(0.0, ((point[0] - first[0]) * dx +
                                        (point[1] - first[1]) * dy) / (dx*dx + dy*dy)))
            deviation = math.hypot(point[0] - first[0] - fraction*dx,
                                   point[1] - first[1] - fraction*dy)
            station = stations[index] + fraction * (stations[index + 1] - stations[index])
            candidates.append((deviation, station, index))
        deviation, station, selected = min(candidates)
        for other_distance, other_station, other_index in candidates:
            if abs(other_distance - deviation) > 1e-6 or abs(other_station - station) <= 1e-3:
                continue
            # Adjacent forward segments form one local corridor, not two branches.
            # Equidistant projections near a sampled arc vertex can differ by mm.
            first, second = route[selected:selected + 2]
            other_first, other_second = route[other_index:other_index + 2]
            forward_dot = sum((b-a)*(d-c) for a, b, c, d in
                              zip(first[:2], second[:2], other_first[:2], other_second[:2]))
            if abs(other_index - selected) == 1 and forward_dot > 0:
                continue
            raise ValueError('REJECT: ambiguous scoring projection onto distinct route stations')
        if deviation > max_route_deviation_m:
            raise ValueError('REJECT: observed scoring route deviation exceeds projection guard')
        if projected:
            stopped = speeds is not None and speeds[sample] <= 0.25
            if stopped:
                stopped_peak = station if stopped_peak is None else max(stopped_peak, station)
                if stopped_peak - station > 0.01:
                    raise ValueError('REJECT: observed scoring route stations move backward')
            else:
                if station < projected[-1] - 1e-3:
                    raise ValueError('REJECT: observed scoring route stations move backward')
                stopped_peak = None
        elif speeds is not None and speeds[sample] <= 0.25:
            stopped_peak = station
        projected.append(max(station, projected[-1]) if projected else station)
        deviations.append(deviation)
    first, last = projected[0], projected[-1]
    # Shared planned-geometry validator enforces identical full-target boundaries.
    validate_scoring_geometry(route, expected_class, scoring_start_m=first,
                              scoring_distance_m=last-first, target_support_m=target_support_m)
    # Validate every raw position above before selecting spatially resolved
    # tangents. Stopped float-position jitter cannot define a physical turn.
    resolution_m = .01
    geometry_points = [observed[0]]
    for point in observed[1:]:
        if math.dist(point, geometry_points[-1]) >= resolution_m:
            geometry_points.append(point)
    if len(geometry_points) < 2:
        raise ValueError('REJECT: observed scoring motion is below 1 cm geometry resolution')
    actual = validate_scoring_geometry(geometry_points, expected_class)
    return {**actual, 'scoring_start_m': first, 'scoring_end_m': last,
            'observed_distance_m': actual['length_m'],
            'observed_geometry_resolution_m': resolution_m,
            'observed_geometry_input_points': len(observed),
            'observed_geometry_retained_points': len(geometry_points),
            'maximum_route_deviation_m': max(deviations),
            'projection_method': 'unique_nearest' if hints is None else 'driver_index_hints',
            'target_support_m': None if target_support_m is None else list(target_support_m)}


def synchronized_route_index(route_points, position, previous_index):
    """Observer-only nearest vertex at the capture position, without driver writes.

    Search the driver's current 30-vertex forward corridor plus its preceding
    vertex for stop roundoff. Use the actual captured position, not the pre-tick
    command position. Equidistant nonadjacent vertices are ambiguous and REJECT.
    The returned hint still needs the capture validator's station/branch checks.
    """
    route_points = tuple(route_points)
    route, _ = _planar_route(route_points)
    if (len(route) != len(route_points) or type(previous_index) is not int
            or not 0 <= previous_index < len(route)):
        raise ValueError('REJECT: capture index needs an original valid route vertex')
    point = tuple(float(axis) for axis in position)
    if len(point) not in (2, 3) or not all(math.isfinite(value) for value in point):
        raise ValueError('REJECT: capture index needs finite XY or XYZ')
    candidates = [(math.dist(point[:2], route[index][:2]), index)
                  for index in range(max(0, previous_index - 1), min(len(route), previous_index + 30))]
    minimum = min(distance for distance, _ in candidates)
    tied = [index for distance, index in candidates if abs(distance - minimum) <= 1e-6]
    if max(tied) - min(tied) > 1:
        raise ValueError('REJECT: ambiguous capture index on nonadjacent route vertices')
    return max(tied)
