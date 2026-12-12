"""Value-only diagnostic records detached from producer memory."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Optional, Tuple

import numpy as np

from leader_following.runtime import EgoTelemetry
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


@dataclass(frozen=True)
class CameraFrame:
    frame: int
    timestamp: float
    rgb: bytes
    width: int
    height: int

    def __post_init__(self):
        if not isinstance(self.rgb, (bytes, bytearray, memoryview)):
            raise TypeError("Camera RGB must be bytes-like")
        object.__setattr__(self, "rgb", bytes(self.rgb))
        if type(self.frame) is not int or self.frame < 0:
            raise ValueError("Camera frame must be a nonnegative integer")
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("Camera timestamp must be finite and nonnegative")
        if (
            type(self.width) is not int
            or type(self.height) is not int
            or self.width < 1
            or self.height < 1
            or len(self.rgb) != self.width * self.height * 3
        ):
            raise ValueError("RGB byte count must match positive image dimensions")


@dataclass(frozen=True)
class ObserverRecord:
    frame: int
    timestamp: float
    leader_position: Tuple[float, float, float]
    follower_position: Tuple[float, float, float]
    leader_heading_rad: float
    follower_heading_rad: float
    leader_speed_mps: float
    center_distance_m: float
    route_id: str
    traffic_light_state: Optional[str] = None


def _freeze(value):
    if value is None or type(value) in (str, bool, int, float, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, np.generic):
        return _freeze(value.item())
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if is_dataclass(value) and type(value) in _VALUE_TYPES:
        return type(value)(
            **{
                field.name: _freeze(getattr(value, field.name))
                for field in fields(value)
            }
        )
    raise TypeError("Dashboard values must contain only immutable diagnostic data")


def _freeze_fields(record):
    for field in fields(record):
        object.__setattr__(record, field.name, _freeze(getattr(record, field.name)))


@dataclass(frozen=True)
class RunMetadata:
    group: str
    method: str
    map: str
    weather: str
    illumination: str
    seed: int
    configuration_hash: str
    lifecycle: str

    def __post_init__(self):
        if any(
            not isinstance(getattr(self, name), str)
            for name in (
                "group",
                "method",
                "map",
                "weather",
                "illumination",
                "configuration_hash",
                "lifecycle",
            )
        ):
            raise TypeError("Run metadata labels must be strings")
        if type(self.seed) is not int:
            raise TypeError("Run seed must be an integer")


@dataclass(frozen=True)
class BEVData:
    """World x/y diagnostics. Predictions must be transformed by the producer.

    Markers are (label, x, y). Truth tracks and predictor paths have separate
    fields so the renderer can label their origin unambiguously.
    """

    route: Tuple[Tuple[float, float], ...] = ()
    leader_track: Tuple[Tuple[float, float], ...] = ()
    follower_track: Tuple[Tuple[float, float], ...] = ()
    leader_forecast_world: Tuple[Tuple[float, float], ...] = ()
    ego_plan_world: Tuple[Tuple[float, float], ...] = ()
    event_markers: Tuple[Tuple[str, float, float], ...] = ()
    road_left: Tuple[Tuple[float, float], ...] = ()
    road_right: Tuple[Tuple[float, float], ...] = ()
    observed_leader_track: Tuple[Tuple[float, float], ...] = ()
    delayed_target: Optional[Tuple[float, float]] = None
    predicted_lane: Tuple[Tuple[float, float], ...] = ()
    lead_uncertainty_xy: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self):
        _freeze_fields(self)
        for name in (
            "route",
            "leader_track",
            "follower_track",
            "leader_forecast_world",
            "ego_plan_world",
            "road_left",
            "road_right",
            "observed_leader_track",
            "predicted_lane",
            "lead_uncertainty_xy",
        ):
            for point in getattr(self, name):
                if len(point) != 2 or not all(math.isfinite(v) for v in point):
                    raise ValueError("BEV paths require finite world x/y pairs")
        if self.delayed_target is not None and (
            len(self.delayed_target) != 2
            or not all(math.isfinite(v) for v in self.delayed_target)
        ):
            raise ValueError("BEV delayed target requires finite world x/y")
        if bool(self.road_left) != bool(self.road_right) or (
            self.road_left and len(self.road_left) != len(self.road_right)
        ):
            raise ValueError("Road corridor boundaries must be present as a pair")
        for label, x, y in self.event_markers:
            if not isinstance(label, str) or not all(math.isfinite(v) for v in (x, y)):
                raise ValueError("BEV event markers require label and finite world x/y")


@dataclass(frozen=True)
class ControllerTelemetry:
    frame: int
    timestamp: float
    status: str
    used_fallback: bool = False
    deadline_missed: bool = False
    solve_seconds: float = 0.0
    total_seconds: float = 0.0
    acceleration_request_mps2: Optional[float] = None
    steering_request_rad: Optional[float] = None
    throttle_request: Optional[float] = None
    brake_request: Optional[float] = None
    steer_request: Optional[float] = None
    diagnostics: Tuple[Tuple[str, float], ...] = ()
    def __post_init__(self):
        _freeze_fields(self)


@dataclass(frozen=True)
class DashboardSnapshot:
    camera: CameraFrame
    observation: EgoTelemetry
    metadata: RunMetadata
    measurement: Optional[ObjectMeasurement] = None
    controller: Optional[ControllerTelemetry] = None
    observer: Optional[ObserverRecord] = None
    observer_image: Optional[CameraFrame] = None
    bev: BEVData = BEVData()
    estimated_leader_position_xy: Optional[Tuple[float, float]] = None
    estimated_leader_speed_mps: Optional[float] = None
    cross_track_error_m: Optional[float] = None

    def __post_init__(self):
        expected = {
            "camera": CameraFrame,
            "observation": EgoTelemetry,
            "metadata": RunMetadata,
            "measurement": ObjectMeasurement,
            "controller": ControllerTelemetry,
            "observer": ObserverRecord,
            "observer_image": CameraFrame,
            "bev": BEVData,
        }
        for name, kind in expected.items():
            value = getattr(self, name)
            if value is None and name not in ("camera", "observation", "metadata", "bev"):
                continue
            if type(value) is not kind:
                raise TypeError(f"{name} must be {kind.__name__}")
        _freeze_fields(self)
        for name in ("observation", "controller", "observer", "observer_image"):
            record = getattr(self, name)
            if record is not None and (
                record.frame != self.frame
                or not math.isfinite(record.timestamp)
                or abs(record.timestamp - self.timestamp) > 1e-6
            ):
                raise ValueError(f"{name} frame/timestamp must align with camera")
        if self.measurement is not None and (
            self.measurement.capture_frame > self.frame
            or self.measurement.available_timestamp > self.timestamp + 1e-6
        ):
            raise ValueError("Object measurement must be available at the dashboard frame")

    @property
    def frame(self):
        return self.camera.frame

    @property
    def timestamp(self):
        return self.camera.timestamp


_VALUE_TYPES = (
    CameraFrame,
    EgoTelemetry,
    ObjectMeasurement,
    ObserverRecord,
    RunMetadata,
    BEVData,
    ControllerTelemetry,
)
