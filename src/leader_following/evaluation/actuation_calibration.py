"""Offline local pedal identification; never a runtime truth input or release."""

import math
import numpy as np


def _finite(*values):
    try:
        return all(not isinstance(v, bool) and math.isfinite(v) for v in values)
    except (TypeError, ValueError):
        return False


def summarize_pulse(rows, *, target_mps, role):
    """Use only matching native intervals in the predeclared straight/stable mask."""
    result = dict(target_mps=target_mps, role=role, status="REJECT", count=0)
    if len(rows) < 2 or role not in ("fit", "validation"):
        return result | {"reason": "missing pulse or invalid role"}

    def finite_row(row):
        try:
            return _finite(
                *(
                    row["timestamp_s"],
                    row["speed_mps"],
                    row["gear"],
                    row["frame"],
                    row["front_wheel_angle_rad"],
                    row["angular_velocity_carla_degps"][2],
                    row["throttle"],
                    row["brake"],
                    row["requested_control"].get("throttle", 0.0),
                    row["requested_control"].get("brake", 0.0),
                    row.get("pulse_elapsed_s", 0.0),
                )
            )
        except (KeyError, TypeError, IndexError):
            return False

    if not _finite(target_mps) or any(not finite_row(row) for row in rows):
        return result | {"reason": "nonfinite or missing native input"}
    times = np.array([r["timestamp_s"] for r in rows])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        return result | {"reason": "nonmonotone timestamp"}
    shifts = [
        times[i] for i in range(1, len(rows)) if rows[i]["gear"] != rows[i - 1]["gear"]
    ]
    accepted = []
    for previous, row, time in zip(rows[:-1], rows[1:], times[1:]):
        dt = time - previous["timestamp_s"]
        speed = row["speed_mps"]
        requested = row["requested_control"]
        if (
            row["phase"] != "pulse"
            or not 0.1 - 1e-7 <= row["pulse_elapsed_s"] <= 0.35 + 1e-7
            or row["frame"] != previous["frame"] + 1
            or abs(dt - 0.01) > 1e-6
            or row["gear"] <= 0
            or previous["gear"] != row["gear"]
            or any(abs(time - shift) <= 0.25 + 1e-7 for shift in shifts)
            or min(speed, previous["speed_mps"]) <= 0.3
            or abs(speed - target_mps) > 1.0
            or abs(row["front_wheel_angle_rad"]) > 0.002
            or abs(speed * math.radians(row["angular_velocity_carla_degps"][2])) > 0.2
            or any(
                abs(row[k] - requested.get(k, 0.0)) > 1e-6
                for k in ("throttle", "brake")
            )
        ):
            continue
        acceleration = (speed - previous["speed_mps"]) / dt
        if not math.isfinite(acceleration):
            continue
        accepted.append((time, acceleration, row))
    result["count"] = len(accepted)
    if len(accepted) < 10 or accepted[-1][0] - accepted[0][0] < 0.09 - 1e-7:
        return result | {
            "reason": "insufficient aligned straight moving stable-gear support"
        }
    if any(abs(b[0] - a[0] - 0.01) > 1e-6 for a, b in zip(accepted, accepted[1:])):
        return result | {"reason": "disconnected accepted window"}
    pedals = {(r["throttle"], r["brake"]) for _, _, r in accepted}
    gears = {r["gear"] for _, _, r in accepted}
    if len(pedals) != 1 or len(gears) != 1:
        return result | {"reason": "mixed pedal or transmission regime"}
    throttle, brake = next(iter(pedals))
    accelerations = [a for _, a, _ in accepted]
    return result | dict(
        status="PASS",
        reason=None,
        gear=gears.pop(),
        throttle=throttle,
        brake=brake,
        observed_speed_mean_mps=float(
            np.mean([r["speed_mps"] for _, _, r in accepted])
        ),
        acceleration_mean_mps2=float(np.mean(accelerations)),
        acceleration_std_mps2=float(np.std(accelerations)),
        support_start_s=accepted[0][0],
        support_stop_s=accepted[-1][0],
    )


def fit_models(summaries, *, expected_speeds=(2, 10, 25, 28)):
    """Fit all local models; independent validation errors must each be <=.2m/s2."""
    models = []
    for speed in expected_speeds:
        rows = [r for r in summaries if r["target_mps"] == speed]
        model = dict(target_mps=speed, status="REJECT")
        fit = [r for r in rows if r["role"] == "fit"]
        validation = [r for r in rows if r["role"] == "validation"]
        if (
            len(fit) != 6
            or len(validation) != 2
            or any(r.get("status") != "PASS" for r in rows)
            or len({r.get("gear") for r in rows}) != 1
            or any(
                not _finite(
                    *(
                        r.get(key)
                        for key in ("throttle", "brake", "acceleration_mean_mps2")
                    )
                )
                for r in rows
            )
        ):
            models.append(
                model
                | {"reason": "incomplete pulses or incompatible transmission/support"}
            )
            continue
        matrix = np.array([[r["throttle"], -r["brake"], -1.0] for r in fit])
        measured = np.array([r["acceleration_mean_mps2"] for r in fit])
        (gain, braking, drag), _, rank, _ = np.linalg.lstsq(
            matrix, measured, rcond=None
        )
        prediction = matrix @ np.array([gain, braking, drag])
        rmse = float(np.sqrt(np.mean((prediction - measured) ** 2)))
        errors = [
            float(
                gain * r["throttle"]
                - braking * r["brake"]
                - drag
                - r["acceleration_mean_mps2"]
            )
            for r in validation
        ]
        passed = (
            rank == 3
            and np.isfinite([gain, braking, drag]).all()
            and gain > 0
            and braking > 0
            and drag >= 0
            and rmse <= 0.2
            and max(abs(e) for e in errors) <= 0.2
        )
        models.append(
            model
            | dict(
                status="PASS" if passed else "REJECT",
                reason=None
                if passed
                else "physical constant, fit or independent validation gate failed",
                gear=rows[0]["gear"],
                throttle_gain_mps2=float(gain),
                brake_gain_mps2=float(braking),
                drag_mps2=float(drag),
                fit_rmse_mps2=rmse,
                validation_errors_mps2=errors,
            )
        )
    return dict(
        status="PASS"
        if models and all(m["status"] == "PASS" for m in models)
        else "REJECT",
        scope="Local entered-gear calibration only; not continuous-speed or closed-loop release",
        models=models,
    )
