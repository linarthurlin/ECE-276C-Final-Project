"""Observer-only physical validity helpers and scenario actuation."""

from math import (
    atan2,
    cos,
    sin,
    radians,
    atan,
    hypot,
    isfinite,
    remainder,
    tau,
)
import numpy as np


def control_stride(world_period_s, sample_period_s):
    if not all(isfinite(v) and v > 0 for v in (world_period_s, sample_period_s)):
        raise ValueError("Physics and sample periods must be finite and positive")
    stride = round(sample_period_s / world_period_s)
    if stride < 1 or abs(stride * world_period_s - sample_period_s) > 1e-9:
        raise ValueError(
            "Sample period must contain an integer number of physics ticks"
        )
    return stride


def tick_control_interval(session, stride, *, ego_id=None):
    """Hold actuation over physics ticks and average ego-only angular samples.

    No actor pose, leader state or map is used to construct the gyro sample.
    Intermediate physics ticks do not generate object measurements or advance
    a controller. The caller owns the single world ticker.
    """
    if type(stride) is not int or stride < 1:
        raise ValueError("Physics stride must be a positive integer")
    gyro = []
    for _ in range(stride):
        frame = session.tick()
        snapshot = session.world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError("Physics snapshot frame mismatch")
        if ego_id is not None:
            state = snapshot.find(ego_id)
            if state is None:
                raise RuntimeError("Ego missing during telemetry acquisition")
            gyro.append(-radians(state.get_angular_velocity().z))
    rate = float(np.mean(gyro)) if gyro else None
    return frame, snapshot, rate, tuple(gyro)


def validate_timestep(settings):
    if not settings["synchronous_mode"] or not settings["substepping"]:
        raise ValueError("Qualification requires synchronous physics substeps")
    if not 1 <= settings["max_substeps"] <= 16:
        raise ValueError("Installed CARLA requires 1 to 16 physics substeps")
    if (
        not 0
        < settings["fixed_delta_seconds"]
        <= settings["max_substep_delta_time"] * settings["max_substeps"] + 1e-12
    ):
        raise ValueError("World step exceeds physical substep capacity")


def select_road_height(hits, waypoint_z, tolerance):
    """Weight each vertical ray once, including coincident road-marking hits.

    Coordinate-free legacy fixtures retain their aggregate median. Real ray
    evidence carries x/y coordinates, so extra semantic hits on one side must
    not shift the estimate toward that side of a banked road.
    """
    candidates = [
        p
        for p in hits
        if p["label"].split(".")[-1] in {"Roads", "RoadLines"}
        and abs(p["z_m"] - waypoint_z) <= tolerance
    ]
    if not candidates:
        return None
    if not all("x_m" in p and "y_m" in p for p in candidates):
        return float(np.median([p["z_m"] for p in candidates]))
    rays = {}
    for point in candidates:
        rays.setdefault((point["x_m"], point["y_m"]), []).append(point["z_m"])
    return float(np.median([np.median(values) for values in rays.values()]))


def settled(rows, window, speed_limit, drift_limit, attitude_limit):
    rows = rows[-window:]
    return (
        len(rows) == window
        and all(
            r["active"]
            and abs(r["vertical_speed_mps"]) <= speed_limit
            and max(abs(r["pitch_deg"]), abs(r["roll_deg"])) <= attitude_limit
            for r in rows
        )
        and max(r["z_m"] for r in rows) - min(r["z_m"] for r in rows) <= drift_limit
    )


def ground_sample(world, actor, transform, tolerance):
    """Cast outside the body on both sides; select the nearby driving layer.

    Labelled road rays are geometric evidence, not wheel contact force. A
    missing or inconsistent road-layer hit remains unknown, never a zero gap.
    """
    import carla

    waypoint = world.get_map().get_waypoint(
        transform.location, project_to_road=True, lane_type=carla.LaneType.Driving
    )
    if waypoint is None:
        return {"height_m": None, "hits": [], "waypoint_z_m": None}
    yaw = radians(transform.rotation.yaw)
    half = actor.bounding_box.extent.y + 0.7
    hits = []
    for side in (-1, 1):
        x = transform.location.x - side * sin(yaw) * half
        y = transform.location.y + side * cos(yaw) * half
        a = carla.Location(x=x, y=y, z=transform.location.z + 2)
        b = carla.Location(x=x, y=y, z=transform.location.z - 5)
        for hit in world.cast_ray(a, b):
            hits.append(
                {
                    "label": str(hit.label),
                    "z_m": float(hit.location.z),
                    "x_m": float(hit.location.x),
                    "y_m": float(hit.location.y),
                }
            )
    z = float(waypoint.transform.location.z)
    return {
        "height_m": select_road_height(hits, z, tolerance),
        "waypoint_z_m": z,
        "hits": hits,
        "road_id": waypoint.road_id,
        "lane_id": waypoint.lane_id,
        "ray_policy": "outside both lateral body bounds; nearby labelled driving layer",
    }


_WHEEL_TELEMETRY_FIELDS = (
    "tire_friction",
    "lat_slip",
    "long_slip",
    "omega",
    "tire_load",
    "normalized_tire_load",
    "torque",
    "long_force",
    "lat_force",
    "normalized_long_force",
    "normalized_lat_force",
)


def wheel_telemetry(actor):
    """Return raw optional CARLA wheel fields with finite-value masks only."""
    method = getattr(actor, "get_telemetry_data", None)
    if not callable(method):
        return {
            "api_available": False,
            "raw_available": False,
            "reason": "api_method_unavailable",
            "wheel_count": 0,
            "wheels": [],
        }
    try:
        data = method()
        wheels = getattr(
            data, "wheels", data if isinstance(data, (list, tuple)) else None
        )
        if wheels is None:
            return {
                "api_available": True,
                "raw_available": False,
                "reason": "wheel_data_unavailable",
                "wheel_count": 0,
                "wheels": [],
            }
        wheels = tuple(wheels)
    except Exception as error:
        return {
            "api_available": True,
            "raw_available": False,
            "reason": "call_failed:{}".format(type(error).__name__),
            "wheel_count": 0,
            "wheels": [],
        }

    samples = []
    for index, wheel in enumerate(wheels):
        values, finite = {}, {}
        for name in _WHEEL_TELEMETRY_FIELDS:
            value = getattr(wheel, name, None)
            try:
                numeric = float(value)
                valid = isfinite(numeric)
            except (TypeError, ValueError, OverflowError):
                numeric, valid = None, False
            values[name] = numeric if valid else None
            finite[name] = valid
        samples.append({"wheel_index": index, "values_raw": values, "finite": finite})
    return {
        "api_available": True,
        "raw_available": True,
        "reason": None,
        "wheel_count": len(samples),
        "wheels": samples,
    }


def actor_telemetry(actor, snapshot_actor, ground):
    t = snapshot_actor.get_transform()
    v = snapshot_actor.get_velocity()
    w = snapshot_actor.get_angular_velocity()
    applied = actor.get_control()
    box = actor.bounding_box
    corners = box.get_world_vertices(t)
    return {
        "actor_id": actor.id,
        "blueprint": actor.type_id,
        "role": actor.attributes.get("role_name"),
        "active": bool(actor.is_active),
        "actor_state": str(actor.actor_state),
        "position_xyz_m": [t.location.x, t.location.y, t.location.z],
        "z_m": t.location.z,
        "yaw_deg": t.rotation.yaw,
        "pitch_deg": t.rotation.pitch,
        "roll_deg": t.rotation.roll,
        "velocity_xyz_mps": [v.x, v.y, v.z],
        "vertical_speed_mps": v.z,
        "speed_mps": v.length(),
        "angular_velocity_degps": [w.x, w.y, w.z],
        "applied_control": {
            k: getattr(applied, k)
            for k in ("throttle", "brake", "steer", "hand_brake", "reverse")
        },
        "bbox_center_local_m": [box.location.x, box.location.y, box.location.z],
        "bbox_extent_m": [box.extent.x, box.extent.y, box.extent.z],
        "body_bottom_z_m": min(p.z for p in corners),
        "ground": ground,
        "origin_above_road_m": None
        if ground["height_m"] is None
        else t.location.z - ground["height_m"],
        "wheel_telemetry": wheel_telemetry(actor),
    }


def physics_properties(actor):
    p = actor.get_physics_control()
    return {
        "mass_kg": p.mass,
        "drag_coefficient": p.drag_coefficient,
        "use_sweep_wheel_collision": p.use_sweep_wheel_collision,
        "wheels": [
            {
                "radius_cm": w.radius,
                "position_api_raw": [w.position.x, w.position.y, w.position.z],
                "tire_friction": w.tire_friction,
                "damping_rate": w.damping_rate,
                "max_steer_angle_deg": w.max_steer_angle,
            }
            for w in p.wheels
        ],
        "limits": "Wheel geometry is not contact telemetry; raw API position units must be checked against installed implementation.",
    }


def observer_geometry(world, ego, leader, snapshot, tolerance):
    """Archive body geometry and physical evidence outside the control boundary."""
    rectangles, physical = {}, {}
    for name, actor in (("ego", ego), ("leader", leader)):
        state = snapshot.find(actor.id)
        transform = state.get_transform()
        vertices = actor.bounding_box.get_world_vertices(transform)
        center_x = sum(p.x for p in vertices) / len(vertices)
        center_y = sum(p.y for p in vertices) / len(vertices)
        # Planar observer convention is right-handed, with CARLA y/yaw negated.
        yaw = radians(transform.rotation.yaw)
        longitudinal = [
            (p.x - center_x) * cos(yaw) + (p.y - center_y) * sin(yaw) for p in vertices
        ]
        lateral = [
            -(p.x - center_x) * sin(yaw) + (p.y - center_y) * cos(yaw) for p in vertices
        ]
        rectangles[name] = [
            center_x,
            -center_y,
            -yaw,
            max(abs(v) for v in longitudinal),
            max(abs(v) for v in lateral),
        ]
        physical[name] = actor_telemetry(
            actor, state, ground_sample(world, actor, transform, tolerance)
        )
    return {"body_rectangles": rectangles, "physical": physical}


class ScenarioDriver:
    """Privileged scenario-only PI driver; never an autonomous method input.

    Pedal gains and speed feedforward are provisional, not CARLA calibration.
    The PI rejects constant road load while conditional integration prevents
    integral accumulation when a requested speed exceeds available actuation.
    """

    def __init__(
        self,
        points,
        wheelbase_m,
        full_scale_steering_rad,
        *,
        speed_kp=0.35,
        speed_ki=0.08,
        velocity_feedforward_per_mps=0.01,
        maximum_throttle=0.65,
    ):
        self.points = np.asarray(points, float)
        if (
            self.points.ndim != 2
            or len(self.points) == 0
            or self.points.shape[1] < 2
            or not np.all(np.isfinite(self.points[:, :2]))
        ):
            raise ValueError("Scenario route requires finite XY points")
        if not all(
            isfinite(v) and v > 0
            for v in (wheelbase_m, full_scale_steering_rad, speed_kp)
        ) or not all(
            isfinite(v) and v >= 0 for v in (speed_ki, velocity_feedforward_per_mps)
        ):
            raise ValueError("Scenario geometry and speed gains must be finite and valid")
        if not isfinite(maximum_throttle) or not 0 < maximum_throttle <= 1:
            raise ValueError("Scenario maximum throttle must be in (0, 1]")
        self.maximum_throttle = maximum_throttle
        self.points = self.points[:, :2]
        self.wheelbase = wheelbase_m
        self.steer_scale = full_scale_steering_rad
        self.speed_kp = speed_kp
        self.speed_ki = speed_ki
        self.velocity_feedforward_per_mps = velocity_feedforward_per_mps
        self.reset()

    def reset(self):
        """Begin a new scenario without route progress or integral state."""
        self.index = 0
        self._speed_integral = 0.0

    def command(self, position, yaw_deg, speed, target_speed, dt_s=0.05):
        if not all(isfinite(v) for v in (*position, yaw_deg, speed, target_speed, dt_s)):
            raise ValueError("Scenario state and timestep must be finite")
        if speed < 0 or target_speed < 0 or dt_s <= 0:
            raise ValueError("Scenario speeds must be nonnegative and timestep positive")
        last = min(len(self.points), self.index + 30)
        self.index += int(
            np.argmin(np.linalg.norm(self.points[self.index : last] - position, axis=1))
        )
        target = min(len(self.points) - 1, self.index + 3)
        delta = self.points[target] - position
        distance = max(2.0, hypot(*delta))
        angle = remainder(atan2(delta[1], delta[0]) - radians(yaw_deg), tau)
        steering = atan(2 * self.wheelbase * sin(angle) / distance)
        error = target_speed - speed
        lower, upper = -0.7, self.maximum_throttle
        feedforward = self.velocity_feedforward_per_mps * target_speed
        if target_speed == 0:
            # A stop releases stored cruise throttle before proportional braking.
            self._speed_integral = 0.0
        else:
            candidate = float(
                np.clip(self._speed_integral + self.speed_ki * error * dt_s, lower, upper)
            )
            effort = self.speed_kp * error + feedforward + candidate
            if not ((effort > upper and error > 0) or (effort < lower and error < 0)):
                self._speed_integral = candidate
        effort = self.speed_kp * error + feedforward + self._speed_integral
        return {
            "throttle": float(np.clip(effort, 0, upper)),
            "brake": float(np.clip(-effort * (0.4 / 0.35), 0, 0.8)),
            "steer": float(np.clip(steering / self.steer_scale, -0.5, 0.5)),
        }


def apply_vehicle_controls(client, commands):
    """Acknowledge a complete actuation batch before the single world ticker."""
    import carla

    responses = client.apply_batch_sync(
        [
            carla.command.ApplyVehicleControl(actor, control)
            for actor, control in commands
        ],
        False,
    )
    errors = [r.error for r in responses if r.error]
    if len(responses) != len(commands) or errors:
        raise RuntimeError(f"Vehicle control batch failed: {errors}")
