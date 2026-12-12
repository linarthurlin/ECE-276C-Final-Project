"""Validated, immutable palettes for offline visualization."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import re

import yaml


DEFAULT_FAMILY = "solar"
DEFAULT_APPEARANCE = "light"
THEME_FAMILIES = ("solar",)
APPEARANCES = ("light", "dark")
PRESET_DIR = Path(__file__).resolve().parents[3] / "configs" / "themes"
_HEX = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True)
class ThemeColors:
    background: str
    panel: str
    panel_secondary: str
    panel_elevated: str
    border: str
    text_primary: str
    text_secondary: str
    text_muted: str
    baseline: str
    proposed_method: str
    accent_strong: str
    accent_soft: str
    lead_forecast: str
    forecast_ghost: str
    environment: str
    road_surface: str
    road_boundary: str
    lane_marking: str
    sidewalk: str
    buildings: str
    lead_vehicle: str
    vehicle_outline: str
    vehicle_glass: str
    vehicle_wheels: str
    ground_truth: str
    success: str
    warning: str
    failure: str
    collision: str
    unavailable: str
    turn_signal: str
    brake_light: str
    plot_grid: str
    plot_axis: str
    plot_reference: str
    plot_cursor: str

    # Shared overlays on top of arbitrary camera imagery.
    camera_scrim = "#101318"
    camera_text = "#FFFFFF"
    shadow = "#000000"

    def method_color(self, method: str) -> str:
        return {
            "baseline": self.baseline,
            "classical_rts": self.success,
            "proposed_method": self.proposed_method,
            "rtsnet_history": self.proposed_method,
            "raw_ltv_mpc": self.warning,
            "classical_rts_ltv_mpc": self.accent_strong,
            "rtsnet_ltv_mpc": self.lead_forecast,
        }.get(method, self.text_secondary)


@dataclass(frozen=True)
class ThemeStyle:
    method_line_width: float = 2.5
    forecast_dash: tuple[float, float] = (7.0, 5.0)
    ground_truth_dash: tuple[float, float] = (2.0, 4.0)
    reference_dash: tuple[float, float] = (5.0, 4.0)
    ghost_alpha: int = 135
    ribbon_alpha: int = 45
    panel_radius: float = 8.0
    panel_spacing: float = 16.0
    history_alpha: int = 170
    camera_scrim_alpha: int = 235


@dataclass(frozen=True)
class ThemeConfig:
    family: str
    appearance: str
    display_name: str
    colors: ThemeColors
    style: ThemeStyle = ThemeStyle()


class ThemeRegistry:
    def __init__(self, preset_dir: Path = PRESET_DIR) -> None:
        self.preset_dir = preset_dir

    def resolve(
        self, family: str = DEFAULT_FAMILY, appearance: str = DEFAULT_APPEARANCE
    ) -> ThemeConfig:
        if family not in THEME_FAMILIES or appearance not in APPEARANCES:
            raise ValueError(f"Unknown visualization theme {family}/{appearance}")
        path = self.preset_dir / f"{family}-{appearance}.yaml"
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

        if not isinstance(data, dict) or data.keys() != {"display_name", "colors"}:
            raise ValueError(f"{path}: expected display_name and colors")
        name = data["display_name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path}: display_name must be a non-empty string")
        colors = data["colors"]
        if not isinstance(colors, dict):
            raise ValueError(f"{path}: colors must be a mapping")
        expected = {field.name for field in fields(ThemeColors)}
        if colors.keys() != expected:
            missing = sorted(expected - colors.keys())
            unknown = sorted(map(str, colors.keys() - expected))
            raise ValueError(f"{path}: invalid colors (missing: {missing}, unknown: {unknown})")
        for key, value in colors.items():
            if not isinstance(value, str) or not _HEX.fullmatch(value):
                raise ValueError(f"{path}: {key} must be a #RRGGBB color")
        return ThemeConfig(family, appearance, name, ThemeColors(**colors))

    def list_themes(self) -> tuple[ThemeConfig, ...]:
        return tuple(
            self.resolve(family, appearance)
            for family in THEME_FAMILIES
            for appearance in APPEARANCES
        )
