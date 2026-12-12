"""OpenCV diagnostics with a single replaceable pending snapshot.

No controller handles, actuator mappers or simulator clients enter this module.
The worker never holds the mailbox lock while composing or displaying a frame.
"""

import math
import threading

import cv2
import numpy as np

from .snapshot import DashboardSnapshot


class OpenCVDisplay:
    def __init__(self, window_name="Leader following diagnostics", delay_ms=1):
        self.window_name = window_name
        self.delay_ms = max(1, int(delay_ms))

    def open(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

    def show(self, image):
        cv2.imshow(self.window_name, image)
        return self.poll()

    def poll(self):
        key = cv2.waitKey(self.delay_ms) & 0xFF
        return (
            key not in (27, ord("q"))
            and cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) >= 1
        )

    def close(self):
        cv2.destroyWindow(self.window_name)


def _text(tile, lines, *, top=24, color=(220, 220, 220)):
    y = top
    for line in lines:
        remaining = str(line)
        while remaining and y < tile.shape[0] - 4:
            end = len(remaining)
            while (
                end > 1
                and cv2.getTextSize(remaining[:end], cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[
                    0
                ][0]
                > tile.shape[1] - 20
            ):
                end -= 1
            if end < len(remaining):
                space = remaining.rfind(" ", 0, end)
                if space > 0:
                    end = space
            cv2.putText(
                tile,
                remaining[:end],
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                color,
                1,
                cv2.LINE_AA,
            )
            remaining = remaining[end:].lstrip()
            y += 20


def _fmt(value, unit=""):
    return "unavailable" if value is None else "{:.3f}{}".format(value, unit)


def _image_tile(camera, width, height):
    tile = np.zeros((height, width, 3), dtype=np.uint8)
    image = np.frombuffer(camera.rgb, dtype=np.uint8).reshape(
        camera.height, camera.width, 3
    )
    scale = min(width / camera.width, (height - 64) / camera.height)
    image_width, image_height = (
        max(1, int(camera.width * scale)),
        max(1, int(camera.height * scale)),
    )
    left, top = (width - image_width) // 2, 35
    tile[top : top + image_height, left : left + image_width] = cv2.resize(
        image[:, :, ::-1], (image_width, image_height)
    )
    return tile, scale, left, top


def _bev_tile(snapshot, width, height):
    tile = np.zeros((height, width, 3), dtype=np.uint8)
    bev = snapshot.bev
    paths = [
        bev.route,
        bev.observed_leader_track,
        bev.leader_track,
        bev.follower_track,
        bev.leader_forecast_world,
        bev.ego_plan_world,
    ]
    points = [point for path in paths for point in path]
    points += [(event[1], event[2]) for event in bev.event_markers]
    if bev.delayed_target is not None:
        points.append(bev.delayed_target)
    if snapshot.observer is not None:
        points.extend(
            (
                snapshot.observer.leader_position[:2],
                snapshot.observer.follower_position[:2],
            )
        )
    _text(
        tile,
        [
            "Bird's-eye view: world x/y [m]",
            "Observed lead history + target / GROUND TRUTH headings",
        ],
    )
    if not points:
        _text(tile, ["Route/tracks unavailable"], top=90)
        return tile
    low = np.min(points, axis=0)
    high = np.max(points, axis=0)
    span = np.maximum(high - low, 1.0)
    scale = min((width - 40) / span[0], (height - 130) / span[1])
    center = (low + high) / 2

    def pixel(point):
        return (
            int(width / 2 + (point[0] - center[0]) * scale),
            int((height + 30) / 2 - (point[1] - center[1]) * scale),
        )

    colors = [
        (130, 130, 130),
        (100, 210, 210),
        (60, 180, 255),
        (255, 180, 60),
        (80, 230, 80),
        (240, 100, 200),
    ]
    for index, (path, color) in enumerate(zip(paths, colors)):
        for step, (a, b) in enumerate(zip(path, path[1:])):
            if index < 4 or step % 2 == 0:
                cv2.line(tile, pixel(a), pixel(b), color, 2)
    if snapshot.observer is not None:
        for position, heading, color in (
            (
                snapshot.observer.leader_position,
                snapshot.observer.leader_heading_rad,
                colors[2],
            ),
            (
                snapshot.observer.follower_position,
                snapshot.observer.follower_heading_rad,
                colors[3],
            ),
        ):
            start = pixel(position)
            end = (
                int(start[0] + 18 * math.cos(heading)),
                int(start[1] - 18 * math.sin(heading)),
            )
            cv2.arrowedLine(tile, start, end, color, 2, tipLength=0.3)
            cv2.circle(tile, start, 4, color, -1)
    if bev.delayed_target is not None:
        cv2.drawMarker(
            tile,
            pixel(bev.delayed_target),
            (0, 255, 255),
            cv2.MARKER_DIAMOND,
            12,
            2,
            cv2.LINE_AA,
        )
    for label, x, y in bev.event_markers:
        location = pixel((x, y))
        cv2.circle(tile, location, 3, (0, 0, 255), -1)
        cv2.putText(
            tile, label, location, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 255), 1
        )
    _text(
        tile,
        [
            "route gray / history teal / delayed target yellow",
            "truth lead/ego orange/blue",
        ],
        top=height - 48,
    )
    return tile


def compose_grid(snapshot, *, tile_size=(480, 300)):
    """Compose an RGB-input/BGR-output 2-row by 3-column grid without a GUI.

    Positions: camera, BEV, vehicle; controller, metadata, observer. All six
    cells share size so the camera and BEV receive full usable image area.
    """
    width, height = tile_size
    if width < 240 or height < 180:
        raise ValueError("Tiles require at least 240 x 180 pixels")
    camera, _, _, _ = _image_tile(snapshot.camera, width, height)
    _text(
        camera,
        [f"Observer camera: frame {snapshot.frame}  t={snapshot.timestamp:.3f}s"],
    )
    measurement = snapshot.measurement
    if measurement is None:
        measurement_lines = ["Object measurement unavailable"]
        measurement_color = (170, 170, 170)
    else:
        age = max(0.0, snapshot.timestamp - measurement.measurement_timestamp)
        status = "valid" if measurement.valid else "invalid"
        measurement_lines = [f"Object measurement: {status}  age: {age:.2f} s"]
        if measurement.relative_position_xy is not None:
            x, y = measurement.relative_position_xy
            measurement_lines.append(f"Noisy ego-relative x/y: ({x:.2f}, {y:.2f}) m")
        elif measurement.reason:
            measurement_lines.append(measurement.reason)
        measurement_color = (100, 220, 100) if measurement.valid else (80, 80, 230)
    _text(camera, measurement_lines, top=height - 48, color=measurement_color)
    ego, control = snapshot.observation, snapshot.controller
    vehicle = np.zeros_like(camera)
    _text(
        vehicle,
        [
            "Vehicle state",
            "ego speed: " + _fmt(ego.follower_speed_mps, " m/s"),
            "long. acceleration: "
            + _fmt(ego.follower_acceleration_mps2, " m/s2"),
            "ego yaw rate: " + _fmt(ego.follower_yaw_rate_rps, " rad/s"),
            "ego steering (rad): " + _fmt(ego.steering),
            "steer request: " + _fmt(control.steer_request if control else None),
            "throttle/brake request: {}/{}".format(
                _fmt(control.throttle_request if control else None),
                _fmt(control.brake_request if control else None),
            ),
            "estimated leader speed: " + _fmt(snapshot.estimated_leader_speed_mps, " m/s"),
            "cross-track error: " + _fmt(snapshot.cross_track_error_m, " m"),
        ],
    )
    controller = np.zeros_like(camera)
    lines = [
        "Controller: " + snapshot.metadata.method,
        f"observed history points: {len(snapshot.bev.observed_leader_track)}",
    ]
    if snapshot.estimated_leader_position_xy is not None:
        x, y = snapshot.estimated_leader_position_xy
        lines.append(f"estimated odometry x/y: ({x:.2f}, {y:.2f}) m")
    if control is None:
        lines.append("Controller telemetry unavailable")
    else:
        lines += [
            "solver: " + control.status,
            "solve / total: {:.2f} / {:.2f} ms".format(
                control.solve_seconds * 1000, control.total_seconds * 1000
            ),
            "fallback: {}  MISSED DEADLINE: {}".format(
                control.used_fallback, control.deadline_missed
            ),
            "steering request: " + _fmt(control.steering_request_rad, " rad"),
            "acceleration request: " + _fmt(control.acceleration_request_mps2, " m/s2"),
        ]
        lines += [
            "{}: {}".format(key, _fmt(value)) for key, value in control.diagnostics[:2]
        ]
    _text(controller, lines)
    metadata = np.zeros_like(camera)
    run = snapshot.metadata
    _text(
        metadata,
        [
            "Run metadata / lifecycle: " + run.lifecycle,
            "group: {}  method: {}".format(run.group, run.method),
            "map: " + run.map,
            "weather: " + run.weather,
            "illumination: " + run.illumination,
            "seed: " + str(run.seed),
            "frame: {}  time: {:.3f} s".format(snapshot.frame, snapshot.timestamp),
            "configuration hash: " + run.configuration_hash,
            "UE viewport: off by default (external debug only)",
        ],
    )
    observer = np.zeros_like(camera)
    if snapshot.observer_image is not None:
        observer, _, _, _ = _image_tile(snapshot.observer_image, width, height)
    _text(observer, ["CARLA observer: GROUND TRUTH / DIAGNOSTIC"])
    if snapshot.observer_image is None:
        _text(observer, ["Observer image disabled / off-screen"], top=80)
    if snapshot.observer is None:
        _text(observer, ["Ground truth record unavailable"], top=height - 48)
    else:
        truth = snapshot.observer
        _text(
            observer,
            [
                "GROUND TRUTH gap: {:.2f} m  lead: {:.2f} m/s".format(
                    truth.center_distance_m, truth.leader_speed_mps
                ),
                "route: {}  light: {}".format(
                    truth.route_id, truth.traffic_light_state
                ),
            ],
            top=height - 48,
        )
    return np.vstack(
        (
            np.hstack((camera, _bev_tile(snapshot, width, height), vehicle)),
            np.hstack((controller, metadata, observer)),
        )
    )


def _detached_error(exc):
    # Tracebacks and chained exceptions otherwise retain rendered RGB buffers.
    exc.__context__ = None
    exc.__cause__ = None
    return exc.with_traceback(None)


class LiveDashboard:
    """Publish already immutable snapshots; replacement never waits for rendering.

    Use as a context manager or close in the episode's finally block. Close
    signals shutdown, clears the mailbox, and joins the worker. OpenCV operations
    live entirely on that worker. A backend must return from show() for close()
    to finish; the production backend polls input every millisecond.
    """

    def __init__(self, *, mode="off", display=None, render=compose_grid):
        if mode not in ("off", "live-grid"):
            raise ValueError(
                "Live dashboard mode must be off or live-grid"
            )
        self.mode = mode
        self._display = display if display is not None else OpenCVDisplay()
        self._render = render
        self._condition = threading.Condition()
        self._pending = None
        self._closed = False
        self._dropped = 0
        self.error = None
        self._thread = None
        if mode == "live-grid":
            self._thread = threading.Thread(
                target=self._run, name="diagnostic-dashboard", daemon=True
            )
            self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @property
    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def pending_count(self):
        with self._condition:
            return int(self._pending is not None)

    @property
    def dropped_count(self):
        with self._condition:
            return self._dropped

    def publish(self, snapshot):
        if type(snapshot) is not DashboardSnapshot:
            raise TypeError("Publish requires an immutable DashboardSnapshot")
        with self._condition:
            if self.mode == "off" or self._closed:
                return False
            if self._pending is not None:
                self._dropped += 1
            self._pending = snapshot
            self._condition.notify()
            return True

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()
        if self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join()

    def _run(self):
        snapshot = None
        try:
            self._display.open()
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._closed or self._pending is not None, timeout=0.05
                    )
                    if self._closed:
                        break
                    snapshot, self._pending = self._pending, None
                if snapshot is None:
                    poll = getattr(self._display, "poll", None)
                    if poll is not None and not poll():
                        break
                    continue
                image = self._render(snapshot)
                snapshot = None
                if not self._display.show(image):
                    break
                del image
        except Exception as exc:
            self.error = _detached_error(exc)
        finally:
            snapshot = None
            with self._condition:
                self._closed = True
                self._pending = None
                self._condition.notify_all()
            try:
                self._display.close()
            except Exception as exc:
                if self.error is None:
                    self.error = _detached_error(exc)
