"""Offline-only ego-motion evaluation; truth must never enter runtime estimation."""

import numpy as np


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def _relative(poses, i, j):
    xy = _rotate(poses[j, :2] - poses[i, :2], -poses[i, 2])
    return np.array([*xy, _wrap(poses[j, 2] - poses[i, 2])])


def _summary(values, name, unit):
    values = np.asarray(values, dtype=float)
    return {
        f"{name}_rmse_{unit}": float(np.sqrt(np.mean(values**2))) if values.size else None,
        f"{name}_p95_{unit}": float(np.percentile(values, 95)) if values.size else None,
        f"{name}_max_{unit}": float(np.max(values)) if values.size else None,
    }


def relative_pose_errors(times_s, estimated_xyyaw, truth_xyyaw, *, window_s, tolerance_s=1e-6):
    """Compare sampled SE(2) increments over supported historical windows.

    Poses map body coordinates into a common world frame, with yaw in radians.
    Each trajectory uses its own starting yaw. The error is exactly
    ``inv(inv(T_truth_i) @ T_truth_j) @ (inv(T_est_i) @ T_est_j)``.
    For each end j, select the nearest earlier sample to t[j]-window[j],
    within tolerance (ties choose the earlier timestamp). No interpolation
    or shortened-window replacement is performed. A scalar window or a
    length-N vector of positive per-end windows is accepted.

    Trace transforms map end-body coordinates into start-body coordinates.
    All returned numbers/lists are JSON-safe; absent support yields None.
    """
    times = np.asarray(times_s, dtype=float)
    estimated = np.asarray(estimated_xyyaw, dtype=float)
    truth = np.asarray(truth_xyyaw, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("times_s must be finite and strictly increasing")
    for poses in (estimated, truth):
        if poses.shape != (len(times), 3) or not np.all(np.isfinite(poses)):
            raise ValueError("poses must be finite Nx3 arrays matching times_s")
    windows = np.asarray(window_s, dtype=float)
    if windows.ndim == 0:
        windows = np.full(len(times), float(windows))
        if not np.isfinite(window_s) or window_s <= 0:
            raise ValueError("window_s must be finite and positive")
    if windows.shape != times.shape or not np.all(np.isfinite(windows)) or np.any(windows <= 0):
        raise ValueError("window_s must be positive scalar or length-N vector")
    if np.ndim(tolerance_s) != 0 or not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError("tolerance_s must be a finite nonnegative scalar")

    trace = []
    for j, (end, window) in enumerate(zip(times, windows)):
        target = end - window
        insertion = int(np.searchsorted(times, target))
        candidates = [i for i in (insertion - 1, insertion) if 0 <= i < j]
        if not candidates:
            continue
        i = min(candidates, key=lambda index: (abs(times[index] - target), index))
        if abs(times[i] - target) > tolerance_s:
            continue
        relative_estimate = _relative(estimated, i, j)
        relative_truth = _relative(truth, i, j)
        error_xy = _rotate(relative_estimate[:2] - relative_truth[:2], -relative_truth[2])
        error_yaw = float(_wrap(relative_estimate[2] - relative_truth[2]))
        trace.append({
            "i": i, "j": j, "start_time_s": float(times[i]), "end_time_s": float(end),
            "requested_window_s": float(window), "matched_window_s": float(end - times[i]),
            "relative_estimate_xyyaw": relative_estimate.tolist(),
            "relative_truth_xyyaw": relative_truth.tolist(),
            "error_xyyaw": [*error_xy.tolist(), error_yaw],
            "translation_error_m": float(np.linalg.norm(error_xy)),
            "heading_error_rad": error_yaw,
        })
    durations = [pair["matched_window_s"] for pair in trace]
    return {
        "status": "SUPPORTED" if trace else "UNSUPPORTED", "count": len(trace),
        **_summary([pair["translation_error_m"] for pair in trace], "translation", "m"),
        **_summary([abs(pair["heading_error_rad"]) for pair in trace], "heading", "rad"),
        "matched_window_min_s": min(durations) if durations else None,
        "matched_window_max_s": max(durations) if durations else None,
        "trace": trace,
    }


def transformed_point_errors(times_s, estimated_xyyaw, truth_xyyaw, *, window_s,
                             lever_xy_m, tolerance_s=1e-6):
    """Apply both relative transforms to the SAME end-body local point.

    ``lever_xy_m`` is a finite (2,) lever or an (N,2) array indexed by end j.
    The point need not be a measured leader point. Observation-backed leader
    support must be established by the caller; this function cannot infer it.
    Start/end direction is explicit in the relative-pose trace. For backward
    point transport, callers must invert those transforms themselves.
    """
    result = relative_pose_errors(times_s, estimated_xyyaw, truth_xyyaw,
                                 window_s=window_s, tolerance_s=tolerance_s)
    levers = np.asarray(lever_xy_m, dtype=float)
    if levers.shape == (2,):
        levers = np.tile(levers, (len(times_s), 1))
    if levers.shape != (len(times_s), 2) or not np.all(np.isfinite(levers)):
        raise ValueError("lever_xy_m must be finite (2,) or (N,2)")
    for pair in result["trace"]:
        lever = levers[pair["j"]]
        estimated = pair["relative_estimate_xyyaw"]
        truth = pair["relative_truth_xyyaw"]
        estimated_point = np.asarray(estimated[:2]) + _rotate(lever, estimated[2])
        truth_point = np.asarray(truth[:2]) + _rotate(lever, truth[2])
        pair["point_error_m"] = float(np.linalg.norm(estimated_point - truth_point))
    result.update(_summary([pair["point_error_m"] for pair in result["trace"]], "point", "m"))
    return result
