"""Shared layout, typography and materials, independent of all color presets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LayoutTokens:
    canvas_width: float = 2560.0
    canvas_height: float = 1440.0
    outer_margin: float = 32.0
    method_gap: float = 24.0
    card_gap: float = 16.0
    card_padding: float = 20.0
    scene_radius: float = 16.0
    card_radius: float = 12.0
    border_width: float = 1.0
    title_size: float = 36.0
    method_title_size: float = 28.0
    card_title_size: float = 19.0
    metadata_size: float = 16.0
    camera_hud_size: float = 17.0
    camera_header_height: float = 0.0
    camera_footer_height: float = 0.0
    view_top: float = 88.0
    view_height: float = 860.0
    telemetry_top: float = 964.0
    telemetry_height: float = 200.0
    plots_top: float = 1180.0
    plots_height: float = 188.0
    timeline_top: float = 1384.0
    timeline_height: float = 40.0


LAYOUT = LayoutTokens()
