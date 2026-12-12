"""Skia-Python surface, paint, typography, and image conversion utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import skia

from leader_following.visualization.vis_config import ThemeColors


def hex_to_skia(hex_color: str, alpha: int = 255) -> int:
    """Convert '#RRGGBB' hex string to Skia ARGB int."""
    s = hex_color.strip().lstrip("#")
    if len(s) != 6:
        return skia.ColorSetARGB(alpha, 255, 255, 255)
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    return skia.ColorSetARGB(max(0, min(255, alpha)), r, g, b)


def make_fill(color_hex: str, alpha: int = 255) -> skia.Paint:
    return skia.Paint(
        AntiAlias=True,
        Style=skia.Paint.kFill_Style,
        Color=hex_to_skia(color_hex, alpha),
    )


def make_stroke(
    color_hex: str,
    width: float = 1.5,
    alpha: int = 255,
    dash: Sequence[float] | None = None,
) -> skia.Paint:
    paint = skia.Paint(
        AntiAlias=True,
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=width,
        StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join,
        Color=hex_to_skia(color_hex, alpha),
    )
    if dash:
        paint.setPathEffect(skia.DashPathEffect.Make(list(dash), 0.0))
    return paint


class FontBank:
    """Cached Skia typefaces with graceful fallback."""

    def __init__(self, sans_names: Sequence[str], mono_names: Sequence[str]) -> None:
        self.sans = self._resolve(sans_names, bold=False)
        self.sans_bold = self._resolve(sans_names, bold=True)
        self.mono = self._resolve(mono_names, bold=False)
        self.mono_bold = self._resolve(mono_names, bold=True)

    @staticmethod
    def _resolve(names: Sequence[str], *, bold: bool) -> skia.Typeface:
        style = skia.FontStyle.Bold() if bold else skia.FontStyle.Normal()
        for name in names:
            tf = skia.Typeface.MakeFromName(name, style)
            if tf is not None:
                return tf
        return skia.Typeface.MakeDefault()

    def font(self, size: float, *, mono: bool = False, bold: bool = False) -> skia.Font:
        tf = (
            (self.mono_bold if bold else self.mono)
            if mono
            else (self.sans_bold if bold else self.sans)
        )
        f = skia.Font(tf, size)
        f.setEdging(skia.Font.Edging.kAntiAlias)
        f.setSubpixel(True)
        return f


def rgb_numpy_to_skia_image(rgb: np.ndarray) -> skia.Image:
    """Convert (H, W, 3) uint8 RGB array to Skia RGBA Image."""
    h, w, _ = rgb.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = 255
    return skia.Image.fromarray(rgba, skia.ColorType.kRGBA_8888_ColorType)


def draw_text(
    canvas: skia.Canvas,
    text: str,
    x: float,
    y: float,
    font: skia.Font,
    color_hex: str,
    *,
    alpha: int = 255,
    align: str = "left",
) -> None:
    """Draw anti-aliased text with horizontal alignment ('left', 'center', 'right')."""
    paint = make_fill(color_hex, alpha)
    if align != "left":
        w = font.measureText(text)
        if align == "center":
            x -= w * 0.5
        elif align == "right":
            x -= w
    canvas.drawString(text, x, y, font, paint)


def draw_pill(
    canvas: skia.Canvas,
    text: str,
    x: float,
    y: float,
    font: skia.Font,
    bg_hex: str,
    fg_hex: str,
    *,
    pad_x: float = 10.0,
    pad_y: float = 4.0,
    bg_alpha: int = 42,
    border_alpha: int = 160,
    border_hex: str | None = None,
    align_right: bool = False,
) -> float:
    """Draw a rounded status pill and return its total width."""
    text_w = font.measureText(text)
    pill_w = text_w + 2.0 * pad_x
    pill_h = font.getSize() + 2.0 * pad_y
    left = x - pill_w if align_right else x
    rect = skia.Rect.MakeXYWH(left, y, pill_w, pill_h)
    rrect = skia.RRect.MakeRectXY(rect, pill_h * 0.5, pill_h * 0.5)
    canvas.drawRRect(rrect, make_fill(bg_hex, bg_alpha))
    canvas.drawRRect(rrect, make_stroke(border_hex or bg_hex, 1.0, border_alpha))
    baseline_y = y + pill_h * 0.5 + font.getSize() * 0.35
    draw_text(canvas, text, left + pad_x, baseline_y, font, fg_hex)
    return pill_w


def draw_panel_box(
    canvas: skia.Canvas,
    rect: skia.Rect,
    colors: ThemeColors,
    *,
    radius: float = 10.0,
    bg_hex: str | None = None,
    border_hex: str | None = None,
    border_width: float = 1.0,
) -> None:
    rrect = skia.RRect.MakeRectXY(rect, radius, radius)
    canvas.drawRRect(rrect, make_fill(bg_hex or colors.panel))
    canvas.drawRRect(
        rrect, make_stroke(border_hex or colors.border, border_width)
    )


def surface_to_rgba_bytes(surface: skia.Surface) -> bytes:
    """Extract raw RGBA bytes from a Skia surface for streaming video encoding."""
    img = surface.makeImageSnapshot()
    arr = img.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    return arr.tobytes()


def save_surface_png(surface: skia.Surface, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = surface.makeImageSnapshot()
    data = img.encodeToData(skia.EncodedImageFormat.kPNG, 100)
    path.write_bytes(bytes(data))
