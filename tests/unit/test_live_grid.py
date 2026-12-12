import threading

from leader_following.runtime import EgoTelemetry
from leader_following.visualization.live_dashboard import LiveDashboard, compose_grid
from leader_following.visualization.snapshot import CameraFrame, DashboardSnapshot, RunMetadata


class BlockingDisplay:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def open(self):
        pass

    def show(self, frame):
        assert frame.shape == (600, 1440, 3)
        self.entered.set()
        assert self.release.wait(2)
        return True

    def close(self):
        pass


def test_live_grid_replaces_the_pending_frame_without_blocking():
    display = BlockingDisplay()
    metadata = RunMetadata(
        "pilot", "Baseline", "Town11", "clear", "day", 1, "test", "training"
    )
    rgb = bytes(32 * 18 * 3)
    with LiveDashboard(
        mode="live-grid", display=display, render=compose_grid
    ) as dashboard:
        try:
            for i in range(1, 13):
                timestamp = i * 0.1
                camera = CameraFrame(i, timestamp, rgb, 32, 18)
                observation = EgoTelemetry(i, timestamp, 0, 0, 0)
                assert dashboard.publish(
                    DashboardSnapshot(camera, observation, metadata)
                )
                if i == 1:
                    assert display.entered.wait(2)
            assert dashboard.pending_count == 1
            assert dashboard.dropped_count == 10
        finally:
            display.release.set()
    assert dashboard.error is None
