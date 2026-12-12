from dataclasses import FrozenInstanceError

import pytest

from leader_following.visualization import snapshot


def test_observer_camera_detaches_mutable_rgb_storage():
    buffer = bytearray([1, 2, 3])
    frame = snapshot.CameraFrame(7, 0.7, buffer, 1, 1)

    buffer[0] = 99

    assert frame.rgb == bytes([1, 2, 3])
    assert type(frame.rgb) is bytes
    with pytest.raises(FrozenInstanceError):
        frame.rgb = b""


def test_object_dashboard_displays_noisy_measurement_and_shared_estimate(monkeypatch):
    from leader_following.runtime import EgoTelemetry
    from leader_following.sensors.virtual_mobileye import ObjectMeasurement
    from leader_following.visualization import live_adapter, live_dashboard

    camera = snapshot.CameraFrame(7, 0.7, bytes(3), 1, 1)
    ego = EgoTelemetry(7, 0.7, 2.0, 0.1, 0.05)
    measurement = ObjectMeasurement(0.6, 0.7, 1, (8, -1), True, capture_frame=6)
    history = [[1.0, 2.0]]
    current = live_adapter.object_snapshot(
        camera,
        ego,
        measurement,
        {
            "bev": {"historical": history},
            "estimated_leader_speed_mps": 3.0,
            "estimated_leader_position_xy": [10.0, -1.0],
        },
        dict(
            group="pilot",
            method="baseline",
            map="Town11",
            weather="clear",
            illumination="day",
            seed=1,
            configuration_hash="test",
            lifecycle="training",
        ),
    )
    history[0][0] = 99
    assert current.bev.observed_leader_track == ((1.0, 2.0),)
    assert current.metadata.method == "Method A"
    assert current.observation == ego
    assert not hasattr(current.observation, "rgb")
    lines = []
    monkeypatch.setattr(live_dashboard, "_text", lambda _, items, **kw: lines.extend(items))

    assert live_dashboard.compose_grid(current).shape == (600, 1440, 3)
    assert "Object measurement: valid  age: 0.10 s" in lines
    assert "Noisy ego-relative x/y: (8.00, -1.00) m" in lines
    assert "estimated leader speed: 3.000 m/s" in lines
    assert "observed history points: 1" in lines


def test_dashboard_rejects_measurement_unavailable_at_camera_frame():
    from leader_following.runtime import EgoTelemetry
    from leader_following.sensors.virtual_mobileye import ObjectMeasurement

    camera = snapshot.CameraFrame(7, 0.7, bytes(3), 1, 1)
    ego = EgoTelemetry(7, 0.7, 2.0, 0.1, 0.05)
    metadata = snapshot.RunMetadata(
        "pilot", "Method A", "Town11", "clear", "day", 1, "test", "training"
    )
    measurement = ObjectMeasurement(0.6, 0.8, 1, None, False, capture_frame=6)

    with pytest.raises(ValueError, match="must be available"):
        snapshot.DashboardSnapshot(camera, ego, metadata, measurement=measurement)
