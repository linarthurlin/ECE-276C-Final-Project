"""Centralized visualization configuration loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomli
from leader_following.visualization.layout import LAYOUT, LayoutTokens

from leader_following.visualization.themes import (
    DEFAULT_APPEARANCE,
    DEFAULT_FAMILY,
    ThemeColors,
    ThemeConfig,
    ThemeRegistry,
)


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "visualization.toml"
)


@dataclass(frozen=True)
class VideoConfig:
    default_resolution: str = "2560x1440"
    default_fps: int = 10
    codec: str = "libx264"
    pixel_format: str = "yuv420p"
    crf: int = 18
    preset: str = "medium"


@dataclass(frozen=True)
class BEVConfig:
    forward_range_m: float = 46.0
    backward_range_m: float = 10.0
    lateral_half_range_m: float = 18.0
    grid_spacing_m: float = 10.0
    vehicle_length_m: float = 4.10
    vehicle_width_m: float = 1.80
    wheelbase_m: float = 2.875


@dataclass(frozen=True)
class ThirdPersonCameraConfig:
    enabled: bool = True
    relative_x: float = -9.5
    relative_y: float = 0.0
    relative_z: float = 5.5
    pitch: float = -20.0
    yaw: float = 0.0
    roll: float = 0.0
    fov: float = 90.0
    image_width: int = 1280
    image_height: int = 720
    jpeg_quality: int = 92


@dataclass(frozen=True)
class FontsConfig:
    sans: tuple[str, ...] = ("Segoe UI", "Arial", "sans-serif")
    mono: tuple[str, ...] = ("Consolas", "DejaVu Sans Mono", "monospace")


@dataclass(frozen=True)
class VisConfig:
    video: VideoConfig = VideoConfig()
    bev: BEVConfig = BEVConfig()
    third_person_camera: ThirdPersonCameraConfig = ThirdPersonCameraConfig()
    fonts: FontsConfig = FontsConfig()
    theme: ThemeConfig = field(default_factory=ThemeRegistry().resolve)
    profile: str = "presentation"
    show_layers: tuple[str, ...] = ()
    hide_layers: tuple[str, ...] = ()
    camera_views: tuple[str, ...] = ("front", "chase")
    camera_views_explicit: bool = False
    plot_metrics: tuple[str, ...] = ()
    playback_speed: float = 1.0
    layout: LayoutTokens = LAYOUT

    def shows(self, layer: str, *, research: bool = False) -> bool:
        if layer in self.hide_layers:
            return False
        if layer in self.show_layers:
            return True
        return not research or self.profile == "research"

    @property
    def colors(self) -> ThemeColors:
        return self.theme.colors


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse 'WIDTHxHEIGHT' resolution string."""
    parts = value.lower().strip().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{value}'; expected WIDTHxHEIGHT")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Resolution must be positive: {value}")
    return w, h


def load_vis_config(
    path: Path | None = None,
    *,
    family: str = DEFAULT_FAMILY,
    appearance: str = DEFAULT_APPEARANCE,
) -> VisConfig:
    """Load visualization configuration from TOML, falling back to defaults."""
    target = path or DEFAULT_CONFIG_PATH
    data = tomli.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    video_raw = data.get("video", {})
    bev_raw = data.get("bev", {})
    tp_raw = data.get("third_person_camera", {})
    fonts_raw = data.get("fonts", {})
    return VisConfig(
        video=VideoConfig(**{k: v for k, v in video_raw.items() if hasattr(VideoConfig, k)}),
        bev=BEVConfig(**{k: v for k, v in bev_raw.items() if hasattr(BEVConfig, k)}),
        third_person_camera=ThirdPersonCameraConfig(
            **{k: v for k, v in tp_raw.items() if hasattr(ThirdPersonCameraConfig, k)}
        ),
        fonts=FontsConfig(
            sans=tuple(fonts_raw.get("sans", FontsConfig.sans)),
            mono=tuple(fonts_raw.get("mono", FontsConfig.mono)),
        ),
        theme=ThemeRegistry().resolve(family, appearance),
    )
