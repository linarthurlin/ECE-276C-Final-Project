"""Pure, offline observer analysis for a bounded physical preflight.

Raw CARLA coordinates stay x-forward/y-right, with positive yaw toward +y.
These functions neither import CARLA nor provide corrections to runtime odometry.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


Row = Mapping[str, Any]


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _timestamps(rows: list[Row]) -> np.ndarray:
    times = np.array([_finite(row["timestamp_s"], "timestamp_s") for row in rows])
    if np.any(np.diff(times) <= 0):
        raise ValueError("timestamp_s must be strictly increasing in capture order")
    return times


def _vector(row: Row, name: str) -> list[float]:
    values = row[name]
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != 3:
        raise ValueError(f"{name} must have exactly three finite components")
    return [_finite(value, name) for value in values]


def summarize_speed_tracking(
    rows: Iterable[Row],
    target_mps: float,
    *,
    hold_duration_s: float = 5.0,
    tolerance_mps: float = 0.2,
) -> dict[str, Any]:
    """Qualify the final sampled tracking hold, excluding coast/brake phases.

    A single contiguous tracking phase is required. A short tracking phase is
    INCOMPLETE even when every recorded speed equals the target. PASS means all
    recorded errors meet tolerance over a terminal span of at least the full
    hold. Interpolation cannot extend that observed span. It does not prove
    behavior between samples or native road safety.
    Saturation here means a pedal at its physical [0, 1] endpoint, not an unknown
    controller-specific limit.
    """
    target = _finite(target_mps, "target_mps")
    hold = _finite(hold_duration_s, "hold_duration_s")
    tolerance = _finite(tolerance_mps, "tolerance_mps")
    if target < 0 or hold <= 0 or tolerance < 0:
        raise ValueError("target/tolerance must be nonnegative and hold positive")
    records = list(rows)
    times = _timestamps(records)
    indices = []
    speeds, throttles, brakes = [], [], []
    for i, row in enumerate(records):
        speed = _finite(row["speed_mps"], "speed_mps")
        throttle = _finite(row["throttle"], "throttle")
        brake = _finite(row["brake"], "brake")
        if speed < 0 or not 0 <= throttle <= 1 or not 0 <= brake <= 1:
            raise ValueError("speed must be nonnegative; pedals must lie in [0, 1]")
        phase = row["phase"]
        if phase not in {"tracking", "coast", "brake"}:
            raise ValueError("phase must be tracking, coast or brake")
        if phase == "tracking":
            indices.append(i)
            speeds.append(speed)
            throttles.append(throttle)
            brakes.append(brake)
    if indices and indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("tracking samples must form one contiguous phase")
    count = len(indices)
    tracking_times = times[indices]
    errors = np.asarray(speeds) - target
    duration = float(tracking_times[-1] - tracking_times[0]) if count else 0.0
    complete = count >= 2 and duration >= hold - 1e-9
    if count:
        hold_start = max(float(tracking_times[0]), float(tracking_times[-1]) - hold)
        mask = tracking_times >= hold_start
        hold_errors = errors[mask]
        # Include the exact hold boundary when sampling does not land on it.
        if tracking_times[mask][0] > hold_start:
            hold_errors = np.r_[
                np.interp(hold_start, tracking_times, errors), hold_errors
            ]
        bad = np.flatnonzero(np.abs(errors) > tolerance + 1e-12)
        trailing_start = int(bad[-1]) + 1 if len(bad) else 0
        trailing_duration = (
            float(tracking_times[-1] - tracking_times[trailing_start])
            if trailing_start < count
            else 0.0
        )
    else:
        hold_errors = np.array([])
        trailing_duration, trailing_start = 0.0, 0
    settled = complete and trailing_duration >= hold - 1e-9
    max_error = float(np.max(np.abs(hold_errors))) if count else None
    throttle_saturated = np.asarray(throttles) >= 1 - 1e-9
    brake_saturated = np.asarray(brakes) >= 1 - 1e-9
    return {
        "status": ("PASS" if settled else "FAIL") if complete else "INCOMPLETE",
        "target_mps": target,
        "tolerance_mps": tolerance,
        "required_hold_duration_s": hold,
        "tracking_duration_s": duration,
        "sample_count": count,
        "input_sample_count": len(records),
        "last_hold": {
            "duration_s": min(duration, hold),
            "sample_count": len(hold_errors),
            "mean_error_mps": float(np.mean(hold_errors)) if count else None,
            "rmse_error_mps": float(np.sqrt(np.mean(hold_errors**2)))
            if count
            else None,
            "max_abs_error_mps": max_error,
        },
        "settling": {
            "settled": settled,
            "time_s": float(tracking_times[trailing_start] - tracking_times[0])
            if settled
            else None,
            "trailing_in_tolerance_s": trailing_duration,
            "hold_progress": min(1.0, trailing_duration / hold),
        },
        "saturation": {
            "throttle_count": int(np.sum(throttle_saturated)),
            "brake_count": int(np.sum(brake_saturated)),
            "any_fraction": float(np.mean(throttle_saturated | brake_saturated))
            if count
            else None,
            "definition": "physical pedal endpoint >= 1 - 1e-9",
        },
        "max_sample_interval_s": float(np.max(np.diff(tracking_times)))
        if count >= 2
        else None,
        "limitations": [
            "Sampled tracking only; behavior between samples is unobserved."
        ],
    }


def _rmse(vectors: np.ndarray) -> float | None:
    return float(np.sqrt(np.mean(np.sum(vectors**2, axis=1)))) if len(vectors) else None


def _fit(basis: np.ndarray, residual: np.ndarray) -> dict[str, Any]:
    """Least squares in two planar body coordinates, with explicit rank gate."""
    matrix = basis.reshape(-1, 2)
    rank = int(np.linalg.matrix_rank(matrix)) if len(matrix) else 0
    if rank < 2:
        return {
            "status": "INSUFFICIENT",
            "fit_rank": rank,
            "r_body_m": None,
            "condition_number": None,
            "corrected_rmse": None,
        }
    offset = np.linalg.lstsq(matrix, residual.reshape(-1), rcond=None)[0]
    corrected = residual - np.einsum("nij,j->ni", basis, offset)
    return {
        "status": "FIT",
        "fit_rank": rank,
        "r_body_m": offset.tolist(),
        "condition_number": float(np.linalg.cond(matrix)),
        "corrected_rmse": _rmse(corrected),
    }


def _central_derivative(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Aligned quadratic three-point derivative, also for nonuniform sampling."""
    before = times[1:-1] - times[:-2]
    after = times[2:] - times[1:-1]
    return (
        (-after / (before * (before + after)))[:, None] * values[:-2]
        + ((after - before) / (before * after))[:, None] * values[1:-1]
        + (before / (after * (before + after)))[:, None] * values[2:]
    )


def analyze_velocity_reference(rows: Iterable[Row]) -> dict[str, Any]:
    """Fit an observational planar offset from aligned raw CARLA telemetry.

    At interior timestamps use native_velocity - d(actor_position)/dt =
    omega_z * J * R(yaw) * r_body, where J rotates numeric XY by +90 degrees.
    CARLA +yaw rotates forward toward right, so no runtime left-handed conversion
    belongs here. Fit support requires pitch/roll <= 3 degrees at all three
    derivative samples. Native yaw-rate <= 1e-6 rad/s supplies no fit excitation.

    FIT reports numerical rank, never acceptance of a physical velocity point.
    Central differences and both displacement closures remain offline observer
    diagnostics. They cannot establish COM identity or justify runtime adoption.
    """
    records = list(rows)
    times = _timestamps(records)
    count = len(records)
    positions = np.array([_vector(r, "position_carla_xyz_m") for r in records]).reshape(
        -1, 3
    )
    velocities = np.array(
        [_vector(r, "velocity_carla_xyz_m") for r in records]
    ).reshape(-1, 3)
    rotations = np.array([_vector(r, "rotation_carla_deg") for r in records]).reshape(
        -1, 3
    )
    angular = np.array(
        [_vector(r, "angular_velocity_carla_degps") for r in records]
    ).reshape(-1, 3)
    flat = np.all(np.abs(rotations[:, [0, 2]]) <= 3.0, axis=1)
    yaw = np.unwrap(np.deg2rad(rotations[:, 1]))
    omega = np.deg2rad(angular[:, 2])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.stack([cosine, -sine, sine, cosine], axis=1).reshape(-1, 2, 2)
    support = (
        flat[:-2] & flat[1:-1] & flat[2:] if count >= 3 else np.zeros(0, dtype=bool)
    )
    indices = np.flatnonzero(support) + 1
    origin_velocity = (
        _central_derivative(positions[:, :2], times)[support]
        if count >= 3
        else np.empty((0, 2))
    )
    residual = velocities[indices, :2] - origin_velocity
    body_residual = np.einsum("nji,nj->ni", rotation[indices], residual)
    fitted_omega = np.where(np.abs(omega[indices]) > 1e-6, omega[indices], 0)
    j_matrix = np.array([[0.0, -1.0], [1.0, 0.0]])
    basis = fitted_omega[:, None, None] * (j_matrix @ rotation[indices])
    fit = _fit(basis, residual)
    yaw_pose_rate = (
        _central_derivative(yaw[:, None], times)[support, 0]
        if count >= 3
        else np.array([])
    )

    # Independent interval closure: integral(native_v) - delta(origin) = delta(R) r.
    # Different quadrature assumptions reveal sensitivity to native timing semantics.
    adjacent = flat[:-1] & flat[1:]
    dt = np.diff(times)[adjacent]
    delta_rotation = np.diff(rotation, axis=0)[adjacent]
    interval_excited = (
        np.maximum(np.abs(omega[:-1]), np.abs(omega[1:]))[adjacent] > 1e-6
    )
    delta_rotation[~interval_excited] = 0
    delta_position = np.diff(positions[:, :2], axis=0)[adjacent]
    closure = {}
    for name, velocity in (
        ("endpoint_trapezoid", (velocities[:-1, :2] + velocities[1:, :2]) / 2),
        ("right_endpoint", velocities[1:, :2]),
    ):
        displacement_residual = velocity[adjacent] * dt[:, None] - delta_position
        interval_fit = _fit(delta_rotation, displacement_residual)
        corrected = interval_fit.pop("corrected_rmse")
        offset = interval_fit["r_body_m"]
        corrected_velocity = (
            (displacement_residual - np.einsum("nij,j->ni", delta_rotation, offset))
            / dt[:, None]
            if offset is not None
            else np.empty((0, 2))
        )
        closure[name] = {
            **interval_fit,
            "interval_count": len(dt),
            "raw_displacement_rmse_m": _rmse(displacement_residual),
            "corrected_displacement_rmse_m": corrected,
            "raw_velocity_equivalent_rmse_mps": _rmse(
                displacement_residual / dt[:, None]
            ),
            "corrected_velocity_equivalent_rmse_mps": _rmse(corrected_velocity),
        }
    return {
        "analysis_role": "OFFLINE_OBSERVER_DIAGNOSTIC",
        "actual_velocity_point": "UNPROVEN",
        "runtime_correction_adopted": False,
        "status": fit["status"],
        "fit_rank": fit["fit_rank"],
        "r_body_m": fit["r_body_m"],
        "condition_number": fit["condition_number"],
        "raw_residual_rmse_mps": _rmse(residual),
        "corrected_residual_rmse_mps": fit["corrected_rmse"],
        "input_sample_count": count,
        "sample_count": len(indices),
        "excluded_endpoint_count": min(count, 2),
        "excluded_tilt_support_count": max(0, count - 2) - len(indices),
        "excitation": {
            "minimum_abs_yaw_rate_radps": 1e-6,
            "excited_sample_count": int(np.count_nonzero(fitted_omega)),
            "yaw_rate_rms_radps": float(np.sqrt(np.mean(omega[indices] ** 2)))
            if len(indices)
            else None,
            "pose_yaw_span_rad": float(np.ptp(yaw[indices])) if len(indices) else None,
        },
        "yaw_rate_comparison": {
            "rmse_radps": float(np.sqrt(np.mean((omega[indices] - yaw_pose_rate) ** 2)))
            if len(indices)
            else None,
            "meaning": "native z angular velocity minus aligned central pose yaw derivative",
        },
        "integrated_displacement_closure": closure,
        "samples": [
            {
                "timestamp_s": float(times[index]),
                "origin_velocity_carla_xy_mps": origin_velocity[k].tolist(),
                "native_velocity_carla_xy_mps": velocities[index, :2].tolist(),
                "residual_body_mps": body_residual[k].tolist(),
                "yaw_rate_native_radps": float(omega[index]),
                "yaw_rate_pose_radps": float(yaw_pose_rate[k]),
            }
            for k, index in enumerate(indices)
        ],
        "limitations": [
            "Actual native velocity reference point is unproven; a fitted offset is not COM identification.",
            "Offline observer fit only; no runtime correction is adopted or recommended.",
            "Central three-point derivatives exclude endpoints and require flat support within 3 degrees.",
            "Timing, finite-difference error, sideslip and unmodelled 3D motion may mimic an offset.",
            "Displacement closures compare quadrature assumptions; native instantaneous timing is unproven.",
            "Planar rank and nonzero yaw excitation alone do not prove a constant rigid-body offset.",
        ],
    }
