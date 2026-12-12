"""Translate recorder values into an immutable observer-only dashboard snapshot."""

from leader_following.visualization.methods import METHOD_LABELS
from leader_following.visualization.snapshot import (
    BEVData,
    ControllerTelemetry,
    DashboardSnapshot,
    ObserverRecord,
    RunMetadata,
)


def object_snapshot(camera, ego, measurement, recorded, metadata):
    observer = recorded.get("observer")
    control = recorded.get("controller")
    bev = recorded.get("bev", {})
    observer_record = None
    if observer is not None:
        observer_record = ObserverRecord(
            ego.frame,
            ego.timestamp,
            observer["leader_position"],
            observer["follower_position"],
            observer["leader_heading_rad"],
            observer["follower_heading_rad"],
            observer["leader_speed_mps"],
            observer["center_distance_m"],
            observer.get("route_id", metadata["group"]),
            observer.get("traffic_light_state"),
        )
    control_record = None
    if control is not None:
        applied = control.get("applied", {})
        control_record = ControllerTelemetry(
            ego.frame,
            ego.timestamp,
            control["status"],
            used_fallback=control.get("used_fallback", False),
            deadline_missed=control.get("deadline_missed", False),
            solve_seconds=control.get("solve_seconds", 0.0),
            total_seconds=control.get("total_seconds", 0.0),
            acceleration_request_mps2=control.get("acceleration_request_mps2"),
            steering_request_rad=control.get("steering_request_rad"),
            throttle_request=applied.get("throttle"),
            brake_request=applied.get("brake"),
            steer_request=applied.get("steer"),
            diagnostics=control.get("diagnostics", ()),
        )
    method = metadata["method"]
    return DashboardSnapshot(
        camera,
        ego,
        RunMetadata(
            **(metadata | {"method": METHOD_LABELS.get(method, method)})
        ),
        measurement=measurement,
        observer=observer_record,
        controller=control_record,
        bev=BEVData(
            route=bev.get("route", ()),
            observed_leader_track=bev.get("historical", ()),
            leader_track=bev.get("leader_track", ()),
            follower_track=bev.get("follower_track", ()),
            road_left=bev.get("road_left", ()),
            road_right=bev.get("road_right", ()),
        ),
        estimated_leader_position_xy=recorded.get("estimated_leader_position_xy"),
        estimated_leader_speed_mps=recorded.get("estimated_leader_speed_mps"),
        cross_track_error_m=recorded.get("cross_track_error_m"),
    )
