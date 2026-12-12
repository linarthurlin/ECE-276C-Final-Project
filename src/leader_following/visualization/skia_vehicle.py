"""Procedural Waymo-style vector vehicle models for Skia BEV rendering."""

from __future__ import annotations

import math

import skia

from leader_following.visualization.skia_canvas import (
    FontBank,
    draw_text,
    make_fill,
    make_stroke,
)
from leader_following.visualization.vis_config import ThemeColors


def draw_procedural_vehicle(
    canvas: skia.Canvas,
    *,
    cx: float,
    cy: float,
    heading_up_rad: float,
    scale_px_per_m: float,
    length_m: float,
    width_m: float,
    body_hex: str,
    accent_hex: str,
    colors: ThemeColors,
    steer_rad: float = 0.0,
    is_ego: bool = False,
    ghost_alpha: int | None = None,
) -> None:
    """Render a detailed top-down vector vehicle centered at (cx, cy).

    ``heading_up_rad`` is CCW angle relative to screen-up (-Y axis), so 0.0
    points straight up on the BEV canvas.
    """
    L = length_m * scale_px_per_m
    W = width_m * scale_px_per_m
    half_L = L * 0.5
    half_W = W * 0.5

    canvas.save()
    canvas.translate(cx, cy)
    # Skia rotate is clockwise in screen coords (x-right, y-down);
    # CCW heading_up_rad -> rotate by -degrees(heading_up_rad)
    canvas.rotate(-math.degrees(heading_up_rad))

    body_rect = skia.RRect.MakeRectXY(
        skia.Rect.MakeLTRB(-half_W, -half_L, half_W, half_L),
        W * 0.28,
        W * 0.28,
    )
    if ghost_alpha is not None:
        canvas.drawRRect(body_rect, make_fill(body_hex, ghost_alpha))
        canvas.drawRRect(body_rect, make_stroke(accent_hex, 1.4))
        canvas.restore()
        return

    # 1. Drop shadow
    shadow_rect = skia.RRect.MakeRectXY(
        skia.Rect.MakeLTRB(-half_W + 1.5, -half_L + 2.0, half_W + 1.5, half_L + 2.0),
        W * 0.28,
        W * 0.28,
    )
    canvas.drawRRect(shadow_rect, make_fill(colors.shadow, 90))

    # 2. Four wheels (front wheels rotated by steer_rad)
    wheel_L = L * 0.18
    wheel_W = W * 0.14
    axle_front = -L * 0.29
    axle_rear = L * 0.29
    wheel_x = half_W - wheel_W * 0.25
    wheel_paint = make_fill(colors.vehicle_wheels)
    for wy, angle_deg in (
        (axle_rear, 0.0),
        (axle_front, -math.degrees(steer_rad)),
    ):
        for wx in (-wheel_x, wheel_x):
            canvas.save()
            canvas.translate(wx, wy)
            if abs(angle_deg) > 0.1:
                canvas.rotate(angle_deg)
            w_rect = skia.RRect.MakeRectXY(
                skia.Rect.MakeXYWH(
                    -wheel_W * 0.5, -wheel_L * 0.5, wheel_W, wheel_L
                ),
                1.5,
                1.5,
            )
            canvas.drawRRect(w_rect, wheel_paint)
            canvas.restore()

    # 3. Main body
    canvas.drawRRect(body_rect, make_fill(body_hex))
    canvas.drawRRect(body_rect, make_stroke(colors.vehicle_outline, 1.6))

    # 4. Windshield & rear glass cabin
    cabin_w = W * 0.72
    windshield = skia.RRect.MakeRectXY(
        skia.Rect.MakeLTRB(-cabin_w * 0.5, -L * 0.22, cabin_w * 0.5, L * 0.24),
        W * 0.16,
        W * 0.16,
    )
    canvas.drawRRect(windshield, make_fill(colors.vehicle_glass))

    # 5. Roof panel
    roof = skia.RRect.MakeRectXY(
        skia.Rect.MakeLTRB(-cabin_w * 0.42, -L * 0.06, cabin_w * 0.42, L * 0.15),
        W * 0.10,
        W * 0.10,
    )
    canvas.drawRRect(roof, make_fill(body_hex))

    # 6. Front heading chevron / headlights accent
    headlight_y = -half_L + 1.5
    headlight_paint = make_stroke(colors.lead_vehicle if is_ego else colors.vehicle_glass, 1.8)
    canvas.drawLine(
        -half_W * 0.55,
        headlight_y,
        -half_W * 0.22,
        headlight_y,
        headlight_paint,
    )
    canvas.drawLine(
        half_W * 0.22,
        headlight_y,
        half_W * 0.55,
        headlight_y,
        headlight_paint,
    )
    if is_ego:
        path = skia.Path()
        path.moveTo(0.0, -half_L - 5.0)
        path.lineTo(-4.0, -half_L + 1.0)
        path.lineTo(4.0, -half_L + 1.0)
        path.close()
        canvas.drawPath(path, make_fill(accent_hex))

    canvas.restore()


def draw_orientation_free_marker(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    color_hex: str,
    *,
    radius: float = 8.0,
    dashed: bool = False,
) -> None:
    """Render a position marker when the heading is unavailable."""
    dash = (3.0, 3.0) if dashed else None
    canvas.drawCircle(cx, cy, radius, make_stroke(color_hex, 1.8, 220, dash=dash))
    canvas.drawCircle(cx, cy, 2.5, make_fill(color_hex, 230))


def draw_offscreen_lead_indicator(
    canvas: skia.Canvas,
    rect: skia.Rect,
    target_u: float,
    target_v: float,
    distance_m: float,
    fonts: FontBank,
    color_hex: str,
) -> None:
    """Draw edge-clamped directional indicator when Lead is outside BEV viewport."""
    cx = (rect.left() + rect.right()) * 0.5
    cy = (rect.top() + rect.bottom()) * 0.5
    dx = target_u - cx
    dy = target_v - cy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return
    pad = 26.0
    max_x = rect.width() * 0.5 - pad
    max_y = rect.height() * 0.5 - pad
    sx = max_x / abs(dx) if abs(dx) > 1e-6 else 1e9
    sy = max_y / abs(dy) if abs(dy) > 1e-6 else 1e9
    t = min(sx, sy, 1.0)
    px = cx + dx * t
    py = cy + dy * t
    angle = math.atan2(dy, dx)

    canvas.save()
    canvas.translate(px, py)
    canvas.rotate(math.degrees(angle))
    tri = skia.Path()
    tri.moveTo(8.0, 0.0)
    tri.lineTo(-5.0, -5.0)
    tri.lineTo(-5.0, 5.0)
    tri.close()
    canvas.drawPath(tri, make_fill(color_hex, 235))
    canvas.restore()

    label = f"LEAD {distance_m:.1f}m"
    f = fonts.font(12.0, mono=True, bold=True)
    lx = max(rect.left() + 36.0, min(rect.right() - 36.0, px))
    ly = max(rect.top() + 18.0, min(rect.bottom() - 10.0, py - 10.0))
    draw_text(canvas, label, lx, ly, f, color_hex, align="center")
