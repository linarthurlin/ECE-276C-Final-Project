"""Compact telemetry, synchronized comparative plots and replay timeline."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from operator import attrgetter
from pathlib import Path

import skia
import tomli

from leader_following.visualization.data_loader import FrameRecord, LoadedEpisode
from leader_following.visualization.skia_canvas import (
    FontBank,
    draw_panel_box,
    draw_text,
    make_fill,
    make_stroke,
)
from leader_following.visualization.synchronization import TimelineEvent
from leader_following.visualization.vis_config import VisConfig


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _fmt_num(val: float | None, fmt: str, suffix: str = "") -> str:
    if not _finite(val):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def tracking_badge(
    record: FrameRecord | None, state: str, cfg: VisConfig
) -> tuple[str, str]:
    """Label the recorded tracking state consistently across camera and BEV."""
    c = cfg.colors
    if state == "not_started" or (record and record.controller_status == "scoring_not_started"):
        return "SCORING NOT STARTED", c.failure
    if state == "terminated":
        return "TERMINATED", c.failure
    if state in ("missing", "stale"):
        return "STALE FRAME", c.warning
    if state == "unavailable" or record is None:
        return "UNAVAILABLE", c.unavailable
    mode = f"{record.controller_mode or ''} {record.controller_status or ''}".upper()
    mode = mode.replace("_", " ")
    if "LOST" in mode or "TRACKING LOSS" in mode:
        return "TARGET LOST", c.failure
    if record.used_fallback or "FALLBACK" in mode:
        return "FALLBACK", c.warning
    if record.history_source == "fallback":
        return "CV HISTORY", c.warning
    if "PRE ROLL" in mode or "ACQUIR" in mode:
        return "ACQUIRING", c.warning
    if "COAST" in mode:
        return "COASTING", c.warning
    if mode.strip() in ("", "UNKNOWN"):
        return "STATUS UNAVAILABLE", c.unavailable
    return "TRACKING", c.success


def _route_offset(record: FrameRecord) -> float | None:
    offset = record.cross_track_error_m
    return abs(offset) if offset is not None else None


def _gap_error(record: FrameRecord) -> float | None:
    gap, target = record.bumper_gap_m, record.nominal_bumper_gap_m
    if gap is None or target is None:
        return None
    return gap - target


def _step_time(record: FrameRecord) -> float | None:
    return record.total_ms if record.total_ms > 0.0 else None


def _following_gap_error(record: FrameRecord) -> float | None:
    gap = getattr(record, "controller_following_gap_m", None)
    target = record.nominal_bumper_gap_m
    return gap - target if _finite(gap) and _finite(target) else None


def _unrecorded(record: FrameRecord) -> None:
    # The current archive schema lacks the paired history or signed-route data.
    return None


@dataclass(frozen=True)
class PlotMetric:
    title: str
    unit: str
    source: str
    signed: bool
    value: Callable[[FrameRecord], float | None]
    reference: Callable[[FrameRecord], float | None] | None = None


PLOT_METRICS = {
    "leader-path-error": PlotMetric(
        "Leader path tracking error", "m", "eval · actor origin", False,
        lambda record: getattr(record, "leader_path_tracking_error_m", None)
    ),
    "historical-position-error": PlotMetric(
        "Historical position error", "m", "eval", False, _unrecorded
    ),
    "historical-x-residual": PlotMetric(
        "Historical longitudinal residual", "m", "eval", True, _unrecorded
    ),
    "route-offset-signed": PlotMetric("Signed route offset", "m", "eval", True, _unrecorded),
    "route-offset": PlotMetric("Route offset", "m", "eval", False, _route_offset),
    "gap-error": PlotMetric("Bumper gap error", "m", "eval", True, _gap_error),
    "following-gap-error": PlotMetric(
        "Following gap error", "m", "controller estimate", True, _following_gap_error
    ),
    "ego-speed": PlotMetric("Ego speed", "m/s", "ego telemetry", False, attrgetter("ego_speed_mps")),
    "steering-command": PlotMetric(
        "Steering command", "rad", "controller command", True, attrgetter("steer_cmd_rad")
    ),
    "acceleration-command": PlotMetric(
        "Acceleration command", "m/s²", "controller command", True, attrgetter("accel_cmd_mps2")
    ),
    "body-clearance": PlotMetric(
        "Body clearance", "m", "eval", True, attrgetter("observed_body_clearance_m")
    ),
    "bumper-gap": PlotMetric(
        "Bumper gap", "m", "eval", True, attrgetter("bumper_gap_m"), attrgetter("nominal_bumper_gap_m")
    ),
    "step-time": PlotMetric("Step time", "ms", "controller timing", False, _step_time),
}
DEFAULT_PLOT_METRICS = ("leader-path-error", "steering-command", "following-gap-error")


@lru_cache(maxsize=32)
def _archive_limits(config_path: Path) -> tuple[float | None, float | None, float | None]:
    """Read immutable archived limits once, never the current benchmark config."""
    if not config_path.is_file():
        return None, None, None
    data = tomli.loads(config_path.read_text(encoding="utf-8"))
    speed = data.get("limits", {}).get("speed_max_mps")
    deadline = data.get("controller", {}).get("deadline_seconds")
    steer_max = data.get("limits", {}).get("steering_max_rad")
    return (
        speed if _finite(speed) and speed > 0 else None,
        deadline * 1000 if _finite(deadline) and deadline > 0 else None,
        steer_max if _finite(steer_max) and steer_max > 0 else None,
    )


def _draw_bar(canvas, x, y, width, value, scale, color, colors, *, centered=False, target=None):
    canvas.drawLine(x, y, x + width, y, make_stroke(colors.border, 4))
    if not _finite(scale) or scale <= 0:
        return
    if centered:
        canvas.drawLine(x + width / 2, y - 5, x + width / 2, y + 5,
                        make_stroke(colors.text_muted, 1))
    if _finite(target):
        marker = x + width * max(0, min(1, target / scale))
        canvas.drawLine(marker, y - 5, marker, y + 5, make_stroke(colors.text_primary, 1.5))
    if not _finite(value):
        return
    fraction = max(0, min(1, (value / scale + 1) / 2 if centered else value / scale))
    if centered:
        canvas.drawCircle(x + width * fraction, y, 4, make_fill(color))
    else:
        canvas.drawLine(x, y, x + width * fraction, y, make_stroke(color, 4))


def draw_arc_gauge(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    radius: float,
    *,
    fraction: float | None,
    centered: bool = False,
    color: str,
    colors,
    val_str: str,
    unit_str: str,
    title: str,
    fonts: FontBank,
    stroke_w: float = 12.0,
    val_size: float = 30.0,
    unit_size: float = 13.0,
    title_size: float = 15.0,
) -> None:
    """Draw a 270-degree Apple-Bento circular arc gauge with centered readout."""
    oval = skia.Rect.MakeLTRB(cx - radius, cy - radius, cx + radius, cy + radius)
    track = make_stroke(colors.border, stroke_w)
    track.setStrokeCap(skia.Paint.kRound_Cap)
    canvas.drawArc(oval, 135.0, 270.0, False, track)

    if fraction is not None and math.isfinite(fraction):
        fill_paint = make_stroke(color, stroke_w)
        fill_paint.setStrokeCap(skia.Paint.kRound_Cap)
        if centered:
            clamped = max(-1.0, min(1.0, fraction))
            sweep = clamped * 135.0
            if abs(sweep) >= 0.5:
                canvas.drawArc(oval, 270.0, sweep, False, fill_paint)
            else:
                canvas.drawCircle(cx, cy - radius, max(2.5, stroke_w * 0.25), make_fill(color))
        else:
            clamped = max(0.0, min(1.0, fraction))
            if clamped * 270.0 >= 0.5:
                canvas.drawArc(oval, 135.0, clamped * 270.0, False, fill_paint)

    val_font = fonts.font(val_size, mono=True, bold=True)
    unit_font = fonts.font(unit_size)
    draw_text(canvas, val_str, cx, cy + val_size * 0.17, val_font, colors.text_primary, align="center")
    if unit_str:
        draw_text(canvas, unit_str, cx, cy + val_size * 0.17 + unit_size + 5.0,
                  unit_font, colors.text_secondary, align="center")
    draw_text(canvas, title, cx, cy + radius + title_size + 7.0,
              fonts.font(title_size, bold=True), colors.text_secondary, align="center")


def _draw_side_car_icon(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    *,
    stroke_hex: str,
    fill_hex: str | None = None,
    alpha: int = 255,
) -> None:
    """Draw a sleek minimal side-profile sedan icon facing right."""
    body = skia.Path()
    body.moveTo(cx - 24.0, cy + 6.0)
    body.lineTo(cx - 25.0, cy + 1.0)
    body.lineTo(cx - 17.0, cy - 2.0)
    body.lineTo(cx - 9.0, cy - 10.0)
    body.lineTo(cx + 6.0, cy - 10.0)
    body.lineTo(cx + 15.0, cy - 2.0)
    body.lineTo(cx + 24.0, cy + 0.0)
    body.lineTo(cx + 25.0, cy + 6.0)
    body.close()
    if fill_hex:
        canvas.drawPath(body, make_fill(fill_hex, alpha))
    paint = make_stroke(stroke_hex, 2.0, alpha)
    paint.setStrokeJoin(skia.Paint.kRound_Join)
    canvas.drawPath(body, paint)
    for wx in (cx - 14.0, cx + 14.0):
        canvas.drawCircle(wx, cy + 7.0, 4.0, make_fill(stroke_hex, alpha))


def _render_graphical_telemetry(canvas, rect, *, method, record, episode, cfg, fonts, show_gauges=True):
    """Apple-Bento telemetry: Speed gauge, Throttle/Brake bars, Steering gauge, and Gap widget."""
    colors = cfg.colors
    color = colors.method_color(method)
    speed_max, _, steer_max = _archive_limits(episode.episode_dir / "config.toml") if episode else (None, None, None)
    steer_max = steer_max or 0.38
    speed_frac = (record.ego_speed_mps / speed_max) if (_finite(record.ego_speed_mps) and speed_max) else None
    steer_rad = record.steer_cmd_rad
    steer_deg = math.degrees(steer_rad) if _finite(steer_rad) else None
    steer_frac = (steer_rad / steer_max) if _finite(steer_rad) else None
    gap_val = getattr(record, "controller_following_gap_m", None)

    if not show_gauges:
        # Single-Method telemetry card when Speed & Steering gauges live inside BEV.
        pad = 28.0
        bar_w = rect.width() - 2.0 * pad
        label_font = fonts.font(14.0, bold=True)
        pct_font = fonts.font(19.0, mono=True, bold=True)
        for i, (plabel, pval, pcol) in enumerate((
            ("THROTTLE", record.applied_throttle, color),
            ("BRAKE", record.applied_brake, colors.brake_light),
        )):
            by = rect.top() + 50.0 + i * 66.0
            draw_text(canvas, plabel, rect.left() + pad, by, label_font, colors.text_secondary)
            pct_txt = f"{pval:.0%}" if _finite(pval) else "—"
            draw_text(canvas, pct_txt, rect.right() - pad, by, pct_font, colors.text_primary, align="right")
            track_y = by + 16.0
            track_p = make_stroke(colors.border, 8.0)
            track_p.setStrokeCap(skia.Paint.kRound_Cap)
            canvas.drawLine(rect.left() + pad, track_y, rect.left() + pad + bar_w, track_y, track_p)
            if _finite(pval) and pval > 0.0:
                fill_p = make_stroke(pcol, 8.0)
                fill_p.setStrokeCap(skia.Paint.kRound_Cap)
                canvas.drawLine(rect.left() + pad, track_y,
                                rect.left() + pad + bar_w * max(0.0, min(1.0, pval)), track_y, fill_p)

        gap_cx = rect.centerX()
        ego_ix = rect.left() + pad + 44.0
        lead_ix = rect.right() - pad - 44.0
        car_y = rect.bottom() - 64.0
        _draw_side_car_icon(canvas, ego_ix, car_y, stroke_hex=color, fill_hex=color, alpha=45)
        _draw_side_car_icon(canvas, lead_ix, car_y, stroke_hex=colors.text_secondary, alpha=170)
        bar_l, bar_r, bar_y = ego_ix + 38.0, lead_ix - 38.0, car_y + 2.0
        draw_text(canvas, _fmt_num(gap_val, ".1f", " m"), gap_cx, bar_y - 16.0,
                  fonts.font(28.0, mono=True, bold=True), colors.text_primary, align="center")
        line_paint = make_stroke(colors.text_primary, 2.2)
        canvas.drawLine(bar_l, bar_y, bar_r, bar_y, line_paint)
        canvas.drawLine(bar_l, bar_y - 6.0, bar_l, bar_y + 6.0, line_paint)
        canvas.drawLine(bar_r, bar_y - 6.0, bar_r, bar_y + 6.0, line_paint)
        draw_text(canvas, "Following Gap", gap_cx, rect.bottom() - 20.0,
                  fonts.font(15.0, bold=True), colors.text_secondary, align="center")
        return

    if rect.width() < 950.0:
        # 2x2 Bento layout for narrower telemetry cards.
        pad = 24.0
        half_w = (rect.width() - 2.0 * pad - 24.0) * 0.5
        left_cx = rect.left() + pad + half_w * 0.5
        right_cx = rect.right() - pad - half_w * 0.5
        top_cy = rect.top() + rect.height() * 0.25
        gauge_r = 46.0

        draw_arc_gauge(
            canvas, left_cx, top_cy, gauge_r,
            fraction=speed_frac, centered=False, color=color, colors=colors,
            val_str=_fmt_num(record.ego_speed_mps, ".1f"), unit_str="m/s",
            title="Vehicle Speed", fonts=fonts,
        )
        draw_arc_gauge(
            canvas, right_cx, top_cy, gauge_r,
            fraction=steer_frac, centered=True, color=color, colors=colors,
            val_str=_fmt_num(steer_deg, "+.1f"), unit_str="deg",
            title="Steering Angle", fonts=fonts,
        )

        bar_x = rect.left() + pad
        bar_w = half_w
        label_font = fonts.font(13.0, bold=True)
        pct_font = fonts.font(17.0, mono=True, bold=True)
        for i, (plabel, pval, pcol) in enumerate((
            ("THROTTLE", record.applied_throttle, color),
            ("BRAKE", record.applied_brake, colors.brake_light),
        )):
            by = rect.top() + rect.height() * 0.62 + i * 52.0
            draw_text(canvas, plabel, bar_x, by, label_font, colors.text_secondary)
            pct_txt = f"{pval:.0%}" if _finite(pval) else "—"
            draw_text(canvas, pct_txt, bar_x + bar_w, by, pct_font, colors.text_primary, align="right")
            track_y = by + 13.0
            track_p = make_stroke(colors.border, 7.0)
            track_p.setStrokeCap(skia.Paint.kRound_Cap)
            canvas.drawLine(bar_x, track_y, bar_x + bar_w, track_y, track_p)
            if _finite(pval) and pval > 0.0:
                fill_p = make_stroke(pcol, 7.0)
                fill_p.setStrokeCap(skia.Paint.kRound_Cap)
                canvas.drawLine(bar_x, track_y, bar_x + bar_w * max(0.0, min(1.0, pval)), track_y, fill_p)

        gap_left = rect.right() - pad - half_w
        gap_right = rect.right() - pad
        gap_cx = (gap_left + gap_right) * 0.5
        ego_ix = gap_left + 28.0
        lead_ix = gap_right - 28.0
        car_y = rect.top() + rect.height() * 0.74
        _draw_side_car_icon(canvas, ego_ix, car_y, stroke_hex=color, fill_hex=color, alpha=45)
        _draw_side_car_icon(canvas, lead_ix, car_y, stroke_hex=colors.text_secondary, alpha=170)
        bar_l, bar_r, bar_y = ego_ix + 34.0, lead_ix - 34.0, car_y + 2.0
        draw_text(canvas, _fmt_num(gap_val, ".1f", " m"), gap_cx, bar_y - 16.0,
                  fonts.font(26.0, mono=True, bold=True), colors.text_primary, align="center")
        line_paint = make_stroke(colors.text_primary, 2.2)
        canvas.drawLine(bar_l, bar_y, bar_r, bar_y, line_paint)
        canvas.drawLine(bar_l, bar_y - 6.0, bar_l, bar_y + 6.0, line_paint)
        canvas.drawLine(bar_r, bar_y - 6.0, bar_r, bar_y + 6.0, line_paint)
        draw_text(canvas, "Following Gap", gap_cx, rect.bottom() - 18.0,
                  fonts.font(14.0, bold=True), colors.text_secondary, align="center")
        return

    pad = 24.0
    inner_w = rect.width() - 2.0 * pad
    cy = rect.top() + rect.height() * 0.43
    gauge_r = 56.0

    # 1. Vehicle Speed gauge (left)
    speed_x = rect.left() + pad + inner_w * 0.11
    draw_arc_gauge(
        canvas, speed_x, cy, gauge_r,
        fraction=speed_frac, centered=False, color=color, colors=colors,
        val_str=_fmt_num(record.ego_speed_mps, ".1f"), unit_str="m/s",
        title="Vehicle Speed", fonts=fonts,
    )

    # 2. THROTTLE / BRAKE horizontal bars (center-left)
    bar_x = rect.left() + pad + inner_w * 0.24
    bar_w = inner_w * 0.24
    label_font = fonts.font(14.0, bold=True)
    pct_font = fonts.font(19.0, mono=True, bold=True)
    for i, (plabel, pval, pcol) in enumerate((
        ("THROTTLE", record.applied_throttle, color),
        ("BRAKE", record.applied_brake, colors.brake_light),
    )):
        by = rect.top() + 56.0 + i * 68.0
        draw_text(canvas, plabel, bar_x, by, label_font, colors.text_secondary)
        pct_txt = f"{pval:.0%}" if _finite(pval) else "—"
        draw_text(canvas, pct_txt, bar_x + bar_w, by, pct_font, colors.text_primary, align="right")
        track_y = by + 16.0
        track_p = make_stroke(colors.border, 8.0)
        track_p.setStrokeCap(skia.Paint.kRound_Cap)
        canvas.drawLine(bar_x, track_y, bar_x + bar_w, track_y, track_p)
        if _finite(pval) and pval > 0.0:
            fill_p = make_stroke(pcol, 8.0)
            fill_p.setStrokeCap(skia.Paint.kRound_Cap)
            canvas.drawLine(bar_x, track_y, bar_x + bar_w * max(0.0, min(1.0, pval)), track_y, fill_p)

    # 3. Steering Angle gauge (center-right)
    steer_x = rect.left() + pad + inner_w * 0.60
    draw_arc_gauge(
        canvas, steer_x, cy, gauge_r,
        fraction=steer_frac, centered=True, color=color, colors=colors,
        val_str=_fmt_num(steer_deg, "+.1f"), unit_str="deg",
        title="Steering Angle", fonts=fonts,
    )

    # 4. Following Gap widget with two car icons and centered value (right)
    gap_left = rect.left() + pad + inner_w * 0.74
    gap_right = rect.right() - pad
    gap_cx = (gap_left + gap_right) * 0.5
    ego_ix = gap_left + 28.0
    lead_ix = gap_right - 28.0
    car_y = cy + 6.0
    _draw_side_car_icon(canvas, ego_ix, car_y, stroke_hex=color, fill_hex=color, alpha=45)
    _draw_side_car_icon(canvas, lead_ix, car_y, stroke_hex=colors.text_secondary, alpha=170)

    bar_l = ego_ix + 34.0
    bar_r = lead_ix - 34.0
    bar_y = car_y + 2.0
    gap_str = _fmt_num(gap_val, ".1f", " m")
    gap_font = fonts.font(30.0, mono=True, bold=True)
    draw_text(canvas, gap_str, gap_cx, bar_y - 16.0, gap_font, colors.text_primary, align="center")
    line_paint = make_stroke(colors.text_primary, 2.2)
    canvas.drawLine(bar_l, bar_y, bar_r, bar_y, line_paint)
    canvas.drawLine(bar_l, bar_y - 6.0, bar_l, bar_y + 6.0, line_paint)
    canvas.drawLine(bar_r, bar_y - 6.0, bar_r, bar_y + 6.0, line_paint)
    draw_text(canvas, "Following Gap", gap_cx, cy + gauge_r + 24.0,
              fonts.font(15.0, bold=True), colors.text_secondary, align="center")


def round1_telemetry_lines(record):
    """Keep estimates, applied actions and offline metrics distinct."""
    fmt = _fmt_num
    return (
        (f"Ego {fmt(record.ego_speed_mps, '.1f')} · Lead est {fmt(record.estimated_leader_speed_mps, '.1f')} m/s",
         f"Gap eval {fmt(record.bumper_gap_m, '.1f')} · Target {fmt(record.nominal_bumper_gap_m, '.1f')} m",
         f"Body clearance · eval {fmt(record.observed_body_clearance_m, '.2f')} m",
         "True path error · unavailable"),
        (f"Applied steer (norm) {fmt(record.applied_steer, '+.3f')}",
         f"Throttle {fmt(record.applied_throttle, '.2f')} · Brake {fmt(record.applied_brake, '.2f')}",
         f"Lag nominal/effective {fmt(record.nominal_history_lag_s, '.2f')}/{fmt(record.effective_history_lag_s, '.2f')} s",
         "Neural coverage · unavailable"),
        (f"Controller {fmt(_step_time(record), '.1f')} ms" + (" · deadline missed" if record.deadline_missed else ""),
         f"Fallback · {record.fallback_reason or ('reason unavailable' if record.used_fallback or record.history_source == 'fallback' else 'inactive')}",
         f"State · {record.controller_status}",
         "Collision status · unavailable"),
    )


def render_telemetry_strip(
    canvas: skia.Canvas,
    rect: skia.Rect,
    *,
    method: str,
    record: FrameRecord | None,
    state: str,
    cfg: VisConfig,
    fonts: FontBank,
    episode: LoadedEpisode | None = None,
    show_gauges: bool = True,
) -> None:
    """Show sampled ego speed, observer metrics and recorded controller commands."""
    colors = cfg.colors
    draw_panel_box(canvas, rect, colors, radius=cfg.layout.card_radius)

    if record is None or state in ("unavailable", "missing", "stale"):
        draw_text(
            canvas,
            "Telemetry unavailable",
            rect.centerX(),
            rect.centerY() + 6.0,
            fonts.font(20.0),
            colors.text_secondary,
            align="center",
        )
        return

    if record.round1_bindings:
        _render_graphical_telemetry(canvas, rect, method=method, record=record,
                                    episode=episode, cfg=cfg, fonts=fonts,
                                    show_gauges=show_gauges)
        return

    compact_width = rect.width() < 1000.0
    roomy_height = rect.height() >= 180.0
    top = rect.top() + (rect.height() - 128.0) * (0.4 if roomy_height else 0.0)
    pad = 20.0
    cell_w = (rect.width() - 2.0 * pad) / 3.0
    kpis = (
        ("Ego speed", _fmt_num(record.ego_speed_mps, ".1f", " m/s")),
        ("Route offset · eval", _fmt_num(_route_offset(record), ".2f", " m")),
        ("Body clearance · eval", _fmt_num(record.observed_body_clearance_m, ".2f", " m")),
    )
    control_top = top + 85.0
    lines = make_stroke(colors.border, 1.0)
    canvas.drawLine(rect.left() + pad, control_top, rect.right() - pad, control_top, lines)
    label_font = fonts.font(17.0 if compact_width else 19.0)
    value_font = fonts.font(29.0 if compact_width else 36.0, mono=True, bold=True)
    control_font = fonts.font(15.0 if compact_width else 18.0)
    controls = (
        f"Steer cmd  {_fmt_num(record.steer_cmd_rad, '+.3f', ' rad')}",
        f"Accel cmd  {_fmt_num(record.accel_cmd_mps2, '+.2f', ' m/s²')}",
        f"Step time  {_fmt_num(_step_time(record), '.1f', ' ms')}",
    )
    for index, ((label, value), control) in enumerate(zip(kpis, controls)):
        x = rect.left() + pad + index * cell_w
        if index:
            canvas.drawLine(x - 12.0, top + 17.0, x - 12.0, top + 70.0, lines)
        draw_text(canvas, label, x, top + 29.0, label_font, colors.text_secondary)
        draw_text(canvas, value, x, top + 67.0, value_font, colors.text_primary)
        if index == 2 and record.deadline_missed:
            control += " · deadline missed"
        draw_text(canvas, control, x, control_top + 25.0, control_font, colors.text_primary)


def render_comparative_plots(
    canvas: skia.Canvas,
    rect: skia.Rect,
    *,
    episodes: dict[str, LoadedEpisode],
    elapsed_s: float,
    max_duration_s: float,
    cfg: VisConfig,
    fonts: FontBank,
) -> None:
    """Plot metric samples up to the shared replay cursor on fixed episode scales."""
    metrics = getattr(cfg, "plot_metrics", ()) or DEFAULT_PLOT_METRICS
    gap = 16.0
    plot_w = (rect.width() - (len(metrics) - 1) * gap) / len(metrics)
    for index, key in enumerate(metrics):
        _draw_single_time_series(
            canvas,
            skia.Rect.MakeXYWH(rect.left() + index * (plot_w + gap), rect.top(), plot_w, rect.height()),
            metric=PLOT_METRICS[key],
            episodes=episodes,
            elapsed_s=elapsed_s,
            max_duration_s=max_duration_s,
            cfg=cfg,
            fonts=fonts,
        )


def _draw_curve(
    canvas: skia.Canvas,
    samples: list[tuple[float, float | None]],
    elapsed_s: float,
    to_px: Callable[[float, float], tuple[float, float]],
    paint: skia.Paint,
) -> None:
    path = skia.Path()
    started = False
    for time, value in samples:
        if time > elapsed_s:
            break
        if value is None or not math.isfinite(value):
            started = False
            continue
        x, y = to_px(time, value)
        if started:
            path.lineTo(x, y)
        else:
            path.moveTo(x, y)
            # Show isolated valid samples, including the first replay frame.
            canvas.drawPoint(x, y, paint)
            started = True
    canvas.drawPath(path, paint)


def _draw_single_time_series(
    canvas: skia.Canvas,
    rect: skia.Rect,
    *,
    metric: PlotMetric,
    episodes: dict[str, LoadedEpisode],
    elapsed_s: float,
    max_duration_s: float,
    cfg: VisConfig,
    fonts: FontBank,
) -> None:
    colors = cfg.colors
    style = cfg.theme.style
    draw_panel_box(canvas, rect, colors, radius=cfg.layout.card_radius)
    title = f"{metric.title} [{metric.unit}]"
    title_font = fonts.font(19.0, bold=True)
    legend_font = fonts.font(16.0)
    title_y = rect.top() + 29.0

    legend_x = rect.right() - 16.0
    for method, ep in reversed(episodes.items()):
        label = ep.method_label
        draw_text(canvas, label, legend_x, title_y, legend_font, colors.text_primary, align="right")
        legend_x -= legend_font.measureText(label) + 7.0
        y = title_y - 6.0
        canvas.drawLine(
            legend_x - 16.0, y, legend_x, y, make_stroke(colors.method_color(method), 3.0)
        )
        legend_x -= 36.0

    canvas.save()
    canvas.clipRect(skia.Rect.MakeLTRB(rect.left(), rect.top(), legend_x, rect.top() + 40.0))
    draw_text(canvas, title, rect.left() + 16.0, title_y, title_font, colors.text_primary)
    canvas.restore()

    series = {
        method: [(frame.elapsed_s, metric.value(frame)) for frame in ep.frames]
        for method, ep in episodes.items()
    }
    references = (
        {
            method: [(frame.elapsed_s, metric.reference(frame)) for frame in ep.frames]
            for method, ep in episodes.items()
        }
        if metric.reference is not None
        else {}
    )
    values = [value for samples in series.values() for _, value in samples if _finite(value)]
    if not values:
        draw_text(
            canvas, "Not recorded", rect.centerX(), rect.centerY() + 12.0,
            fonts.font(18.0), colors.text_secondary, align="center",
        )
        return
    values.extend(value for samples in references.values() for _, value in samples if _finite(value))
    y_min, y_max = min(0.0, min(values)), max(0.0, max(values))
    if y_min == y_max:
        y_max = 0.1
        if metric.signed:
            y_min = -y_max
    else:
        padding = (y_max - y_min) * 0.06
        y_min -= padding if y_min < 0.0 else 0.0
        y_max += padding if y_max > 0.0 else 0.0

    plot = skia.Rect.MakeLTRB(rect.left() + 60.0, rect.top() + 48.0,
                              rect.right() - 16.0, rect.bottom() - 28.0)
    time_end = max(0.0, max_duration_s)

    def to_px(time: float, value: float) -> tuple[float, float]:
        return (
            plot.left() + (time / time_end) * plot.width() if time_end else plot.left(),
            plot.bottom() - ((value - y_min) / (y_max - y_min)) * plot.height(),
        )

    tick_font = fonts.font(14.0, mono=True)
    tick_step = (y_max - y_min) / 2.0
    precision = max(0, min(6, -int(math.floor(math.log10(tick_step))) + 1))
    for value in (y_min, y_min + tick_step, y_max):
        _, y = to_px(0.0, value)
        canvas.drawLine(plot.left(), y, plot.right(), y, make_stroke(colors.plot_grid, 1.0))
        draw_text(
            canvas, f"{value:.{precision}f}", plot.left() - 7.0, y + 5.0,
            tick_font, colors.text_secondary, align="right",
        )
    if y_min < 0.0 < y_max:
        _, zero_y = to_px(0.0, 0.0)
        canvas.drawLine(
            plot.left(), zero_y, plot.right(), zero_y, make_stroke(colors.plot_axis, 1.0)
        )

    canvas.save()
    canvas.clipRect(plot)
    for method, samples in references.items():
        _draw_curve(
            canvas, samples, elapsed_s, to_px,
            make_stroke(colors.method_color(method), 1.5, dash=style.reference_dash),
        )
    for method, samples in series.items():
        _draw_curve(
            canvas, samples, elapsed_s, to_px,
            make_stroke(colors.method_color(method), style.method_line_width),
        )
    canvas.restore()

    cursor_x, _ = to_px(max(0.0, min(elapsed_s, time_end)), y_min)
    canvas.drawLine(cursor_x, plot.top(), cursor_x, plot.bottom(), make_stroke(colors.plot_cursor, 1.5))
    draw_text(canvas, "0 s", plot.left(), rect.bottom() - 8.0, tick_font, colors.text_secondary)
    draw_text(
        canvas, f"{time_end:.3g} s", plot.right(), rect.bottom() - 8.0,
        tick_font, colors.text_secondary, align="right",
    )
    if any(_finite(value) for samples in references.values() for _, value in samples):
        draw_text(
            canvas, "Dashed · recorded target", plot.centerX(), rect.bottom() - 8.0,
            fonts.font(14.0), colors.text_secondary, align="center",
        )


def _fmt_clock(seconds: float) -> str:
    mins = int(max(0.0, seconds) // 60.0)
    rem = max(0.0, seconds) - mins * 60.0
    return f"{mins:02d}:{rem:05.2f}"


def render_timeline_bar(
    canvas: skia.Canvas,
    rect: skia.Rect,
    *,
    elapsed_s: float,
    max_duration_s: float,
    events: tuple[TimelineEvent, ...],
    cfg: VisConfig,
    fonts: FontBank,
) -> None:
    """Render an Apple-style borderless embedded scrubber with integrated timestamps."""
    colors = cfg.colors
    time_font = fonts.font(16.0, mono=True, bold=True)
    label_y = rect.centerY() + 5.0
    left_str = _fmt_clock(elapsed_s)
    right_str = _fmt_clock(max_duration_s)
    draw_text(canvas, left_str, rect.left(), label_y, time_font, colors.text_primary)
    draw_text(canvas, right_str, rect.right(), label_y, time_font, colors.text_secondary, align="right")

    bar_left = rect.left() + time_font.measureText(left_str) + 20.0
    bar_right = rect.right() - time_font.measureText(right_str) - 20.0
    bar_y = rect.centerY()

    def track_x(time: float) -> float:
        frac = max(0.0, min(1.0, time / max_duration_s)) if max_duration_s else 0.0
        return bar_left + frac * (bar_right - bar_left)

    current_x = track_x(elapsed_s)
    track_paint = make_stroke(colors.border, 5.0)
    track_paint.setStrokeCap(skia.Paint.kRound_Cap)
    canvas.drawLine(bar_left, bar_y, bar_right, bar_y, track_paint)

    fill_paint = make_stroke(colors.text_primary, 5.0)
    fill_paint.setStrokeCap(skia.Paint.kRound_Cap)
    canvas.drawLine(bar_left, bar_y, current_x, bar_y, fill_paint)

    for event in events:
        x = track_x(event.elapsed_s)
        method = getattr(event, "method", None)
        color = colors.method_color(method) if method else colors.text_secondary
        canvas.drawCircle(x, bar_y, 3.0, make_fill(color, 190))

    canvas.drawCircle(current_x, bar_y, 7.5, make_fill(colors.panel))
    canvas.drawCircle(current_x, bar_y, 7.5, make_stroke(colors.text_primary, 2.5))
