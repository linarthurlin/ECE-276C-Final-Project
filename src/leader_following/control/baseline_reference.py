"""Offline object-sensor interface for checking Nestlinger equation (10)."""

import math


def step_object_sensor_reference(
    controller,
    *,
    ego_position,
    ego_yaw,
    ego_velocity,
    ego_yaw_rate,
    ego_acceleration,
    ego_steering,
    relative_xy,
    relative_velocity,
    dt,
):
    x, y = relative_xy
    forward, left = ego_velocity
    vx, vy = relative_velocity
    # Convert the derivative in the rotating ego frame before forming speed.
    leader_speed = math.hypot(
        forward + vx - ego_yaw_rate * y, left + vy + ego_yaw_rate * x
    )
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    return controller.step(
        ego_position=ego_position,
        ego_yaw=ego_yaw,
        ego_speed=math.hypot(*ego_velocity),
        ego_yaw_rate=ego_yaw_rate,
        ego_acceleration=ego_acceleration,
        ego_steering=ego_steering,
        leader_position=(
            ego_position[0] + c * x - s * y,
            ego_position[1] + s * x + c * y,
        ),
        leader_speed=leader_speed,
        leader_yaw=ego_yaw,
        measured=True,
        dt=dt,
    )
