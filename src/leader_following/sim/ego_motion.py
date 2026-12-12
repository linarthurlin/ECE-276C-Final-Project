"""Shared ego-only telemetry semantics at the simulator boundary."""

from math import atan, hypot, isfinite, pi, radians, tan


TELEMETRY_CONTRACT = {
    "version": "native-planar-actual-wheel-beta-v3",
    "speed": "horizontal native velocity magnitude; vertical component excluded",
    "speed_reference_point": "native velocity; actor-origin/COM identity unqualified",
    "gyro": "left-positive preceding-interval mean; integrate current mean once",
    "steering": "equivalent actual FL/FR encoder angle, radians/left; matching paused frame",
    "odometry_reference_point": "Eq15 at declared native speed point, rigidly converted to ego actor origin",
    "reference_alignment_status": "effective speed point calibrated; actual COM identity/3D approximation provisional; no truth-yaw input",
}


def planar_speed_mps(state):
    """Read no pose, yaw, map, leader state or vertical velocity."""
    velocity = state.get_velocity()
    speed = hypot(velocity.x, velocity.y)
    if not isfinite(speed):
        raise ValueError("planar ego speed must be finite")
    return speed


def equivalent_front_wheel_angle_rad(left_carla_deg, right_carla_deg):
    """Ackermann bicycle equivalent from actual FL/FR encoders, radians/left."""
    left, right = -radians(left_carla_deg), -radians(right_carla_deg)
    if not all(isfinite(v) and -pi / 2 < v < pi / 2 for v in (left, right)):
        raise ValueError("actual wheel angles must be finite and within 90 degrees")
    if left == 0 and right == 0:
        return 0.0
    if left * right < 0 or (left == 0) != (right == 0):
        raise ValueError("actual front wheel pair has inconsistent turn signs")
    a, b = tan(left), tan(right)
    return atan(2 * a * b / (a + b))


def front_wheel_angle_sample(actor, world, capture_frame):
    """Read encoder RPCs while synchronous physics remains at one capture frame."""
    import carla

    if world.get_snapshot().frame != capture_frame:
        raise RuntimeError("wheel-angle capture frame mismatch")
    left = actor.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)
    right = actor.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel)
    if world.get_snapshot().frame != capture_frame:
        raise RuntimeError("world advanced during wheel-angle sample")
    return {
        "steering": equivalent_front_wheel_angle_rad(left, right),
        "front_left_carla_deg": float(left),
        "front_right_carla_deg": float(right),
        "capture_frame": capture_frame,
    }
