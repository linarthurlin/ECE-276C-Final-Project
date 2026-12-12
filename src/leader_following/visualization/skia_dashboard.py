"""Skia-Python Dashboard Composer (Comparison, BEV-Comparison, Single-Method)."""

from __future__ import annotations

import numpy as np
import skia

from leader_following.visualization.data_loader import LoadedEpisode, StaticMapGeometry
from leader_following.visualization.methods import METHOD_LABELS
from leader_following.visualization.skia_bev import render_bev_panel
from leader_following.visualization.skia_camera import (
    chase_mount_from_manifest,
    render_front_camera_panel,
    render_third_person_panel,
)
from leader_following.visualization.skia_canvas import (
    FontBank,
    draw_pill,
    draw_text,
    hex_to_skia,
    make_fill,
)
from leader_following.visualization.skia_telemetry import (
    _archive_limits,
    render_comparative_plots,
    render_telemetry_strip,
    render_timeline_bar,
    tracking_badge,
)
from leader_following.visualization.synchronization import SyncedFrame, SyncedSlot, TimelineEvent
from leader_following.visualization.vis_config import VisConfig
from leader_following.visualization.layout import LAYOUT


LOGICAL_W = LAYOUT.canvas_width
LOGICAL_H = LAYOUT.canvas_height
OUTER_MARGIN = LAYOUT.outer_margin
METHOD_GAP = LAYOUT.method_gap
CARD_GAP = LAYOUT.card_gap
CONTENT_W = LOGICAL_W - 2 * OUTER_MARGIN
VIEW_TOP = LAYOUT.view_top
VIEW_H = LAYOUT.view_height
TELEMETRY_TOP = LAYOUT.telemetry_top
TELEMETRY_H = LAYOUT.telemetry_height
PLOTS_TOP = LAYOUT.plots_top
PLOTS_H = LAYOUT.plots_height
TIMELINE_TOP = LAYOUT.timeline_top
TIMELINE_H = LAYOUT.timeline_height


def _start_canvas(surface: skia.Surface, cfg: VisConfig) -> skia.Canvas:
    canvas = surface.getCanvas()
    canvas.save()
    canvas.clear(hex_to_skia(cfg.colors.background))
    scale = min(surface.width() / LOGICAL_W, surface.height() / LOGICAL_H)
    canvas.translate(
        (surface.width() - LOGICAL_W * scale) * 0.5,
        (surface.height() - LOGICAL_H * scale) * 0.5,
    )
    canvas.scale(scale, scale)
    return canvas


def _method_columns(synced: SyncedFrame) -> tuple[tuple[str, float, float], ...]:
    count = len(synced.slots)
    if not count:
        return ()
    width = (CONTENT_W - (count - 1) * METHOD_GAP) / count
    return tuple(
        (method, OUTER_MARGIN + index * (width + METHOD_GAP), width)
        for index, method in enumerate(synced.slots)
    )


def _format_clock(seconds: float) -> str:
    mins = int(seconds // 60.0)
    rem = seconds - mins * 60.0
    return f"{mins:02d}:{rem:05.2f}"


def _draw_top_header(
    canvas: skia.Canvas,
    *,
    episodes: dict[str, LoadedEpisode],
    elapsed_s: float,
    max_duration_s: float,
    title: str,
    cfg: VisConfig,
    fonts: FontBank,
) -> None:
    colors = cfg.colors
    draw_text(
        canvas, title, OUTER_MARGIN, 56.0, fonts.font(34.0, bold=True), colors.text_primary
    )


def _contrast_text_hex(bg_hex: str) -> str:
    """Choose dark or light text for WCAG contrast against a solid accent pill."""
    h = bg_hex.lstrip("#")
    r, g, b = ((int(h[i : i + 2], 16) / 255.0) ** 2.2 for i in (0, 2, 4))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#101318" if luminance > 0.32 else "#FFFFFF"


def _draw_method_badge(
    canvas: skia.Canvas,
    x: float,
    y: float,
    *,
    method: str,
    slot: SyncedSlot,
    cfg: VisConfig,
    fonts: FontBank,
) -> None:
    """Draw a compact Apple-Bento floating method pill with solid method color."""
    colors = cfg.colors
    mcol = colors.method_color(method)
    title = slot.episode.method_label if slot.episode else METHOD_LABELS.get(method, method)
    title_font = fonts.font(16.0, bold=True)
    tw = title_font.measureText(title)
    pill_w = tw + 28.0
    pill_h = 32.0
    pill_rect = skia.Rect.MakeXYWH(x, y, pill_w, pill_h)
    canvas.drawRRect(skia.RRect.MakeRectXY(pill_rect, 16.0, 16.0), make_fill(mcol))
    draw_text(canvas, title, x + 14.0, y + 22.0, title_font, _contrast_text_hex(mcol))

    status, status_color = tracking_badge(slot.record, slot.state, cfg)
    if status != "TRACKING":
        draw_pill(
            canvas,
            status,
            x + pill_w + 8.0,
            y + 2.0,
            fonts.font(13.0, bold=True),
            colors.panel,
            colors.text_primary,
            bg_alpha=255,
            border_hex=status_color,
            border_alpha=255,
        )


def render_comparison_dashboard(
    surface: skia.Surface,
    *,
    synced: SyncedFrame,
    episodes: dict[str, LoadedEpisode],
    front_rgbs: dict[str, np.ndarray | None],
    third_person_rgbs: dict[str, np.ndarray | None],
    events: tuple[TimelineEvent, ...],
    max_duration_s: float,
    cfg: VisConfig,
    fonts: FontBank,
    map_cache: StaticMapGeometry | None = None,
    camera_only: bool = False,
    third_person_only: bool = False,
) -> None:
    """Arrange the requested methods in a symmetric, camera-first comparison."""
    canvas = _start_canvas(surface, cfg)
    camera_detail = camera_only or third_person_only
    camera_views = getattr(cfg, "camera_views", ("front", "chase"))
    show_front = camera_only or (not camera_detail and "front" in camera_views)
    show_chase = third_person_only or (
        not camera_detail
        and "chase" in camera_views
        and (
            not show_front
            or getattr(cfg, "camera_views_explicit", False)
            or getattr(cfg, "profile", "presentation") == "research"
            or all(slot.episode and slot.episode.has_third_person for slot in synced.slots.values())
        )
    )
    visible_episodes = {method: episodes[method] for method in synced.slots if method in episodes}

    _draw_top_header(
        canvas,
        episodes=visible_episodes,
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        title=("Chase camera comparison" if third_person_only else
               "Front camera comparison" if camera_only else "Vehicle Following Dashboard"),
        cfg=cfg,
        fonts=fonts,
    )

    for method, col_x, col_w in _method_columns(synced):
        slot = synced.slots[method]
        camera_w = col_w if camera_detail else round(col_w * 0.56)
        camera_h = (VIEW_H - CARD_GAP) / 2.0 if show_front and show_chase else VIEW_H
        if show_front:
            render_front_camera_panel(
                canvas,
                skia.Rect.MakeXYWH(col_x, VIEW_TOP, camera_w, camera_h),
                method=method,
                rgb=front_rgbs.get(method),
                record=slot.record,
                intrinsics=slot.episode.intrinsics if slot.episode else None,
                state=slot.state,
                cfg=cfg,
                fonts=fonts,
            )
        if show_chase:
            chase_y = VIEW_TOP + camera_h + CARD_GAP if show_front else VIEW_TOP
            render_third_person_panel(
                canvas,
                skia.Rect.MakeXYWH(col_x, chase_y, camera_w, camera_h),
                method=method,
                rgb=third_person_rgbs.get(method),
                record=slot.record,
                state=slot.state,
                cfg=cfg,
                fonts=fonts,
                mount=chase_mount_from_manifest(slot.episode.manifest) if slot.episode else None,
            )
        if not camera_detail:
            bev_offset = camera_w + CARD_GAP if show_front or show_chase else 0.0
            bev_x = col_x + bev_offset
            render_bev_panel(
                canvas,
                skia.Rect.MakeXYWH(bev_x, VIEW_TOP, col_w - bev_offset, VIEW_H),
                method=method,
                record=slot.record,
                state=slot.state,
                cfg=cfg,
                fonts=fonts,
                map_cache=map_cache,
            )
            _draw_method_badge(
                canvas,
                bev_x + 12.0,
                VIEW_TOP + 12.0,
                method=method,
                slot=slot,
                cfg=cfg,
                fonts=fonts,
            )
        else:
            _draw_method_badge(
                canvas,
                col_x + 14.0,
                VIEW_TOP + 46.0,
                method=method,
                slot=slot,
                cfg=cfg,
                fonts=fonts,
            )
        render_telemetry_strip(
            canvas,
            skia.Rect.MakeXYWH(col_x, TELEMETRY_TOP, col_w, TELEMETRY_H),
            method=method,
            record=slot.record,
            state=slot.state,
            cfg=cfg,
            fonts=fonts,
            episode=slot.episode,
        )

    if not camera_detail:
        render_comparative_plots(
            canvas,
            skia.Rect.MakeXYWH(OUTER_MARGIN, PLOTS_TOP, CONTENT_W, PLOTS_H),
            episodes=visible_episodes,
            elapsed_s=synced.elapsed_s,
            max_duration_s=max_duration_s,
            cfg=cfg,
            fonts=fonts,
        )
    render_timeline_bar(
        canvas,
        skia.Rect.MakeXYWH(OUTER_MARGIN, TIMELINE_TOP, CONTENT_W, TIMELINE_H),
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        events=events,
        cfg=cfg,
        fonts=fonts,
    )
    canvas.restore()


def render_bev_comparison(
    surface: skia.Surface,
    *,
    synced: SyncedFrame,
    episodes: dict[str, LoadedEpisode],
    events: tuple[TimelineEvent, ...],
    max_duration_s: float,
    cfg: VisConfig,
    fonts: FontBank,
    map_cache: StaticMapGeometry | None = None,
) -> None:
    """Render a focused BEV comparison in the requested method order."""
    canvas = _start_canvas(surface, cfg)

    _draw_top_header(
        canvas,
        episodes=episodes,
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        title="Bird’s-eye comparison",
        cfg=cfg,
        fonts=fonts,
    )

    for method, col_x, col_w in _method_columns(synced):
        slot = synced.slots[method]
        render_bev_panel(
            canvas,
            skia.Rect.MakeXYWH(col_x, VIEW_TOP, col_w, VIEW_H),
            method=method,
            record=slot.record,
            state=slot.state,
            cfg=cfg,
            fonts=fonts,
            map_cache=map_cache,
        )
        _draw_method_badge(
            canvas,
            col_x + 14.0,
            VIEW_TOP + 14.0,
            method=method,
            slot=slot,
            cfg=cfg,
            fonts=fonts,
        )
        render_telemetry_strip(
            canvas,
            skia.Rect.MakeXYWH(col_x, TELEMETRY_TOP, col_w, TELEMETRY_H),
            method=method,
            record=slot.record,
            state=slot.state,
            cfg=cfg,
            fonts=fonts,
            episode=slot.episode,
        )

    render_timeline_bar(
        canvas,
        skia.Rect.MakeXYWH(OUTER_MARGIN, TIMELINE_TOP, CONTENT_W, TIMELINE_H),
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        events=events,
        cfg=cfg,
        fonts=fonts,
    )
    canvas.restore()


def render_single_method_dashboard(
    surface: skia.Surface,
    *,
    method: str,
    synced: SyncedFrame,
    episodes: dict[str, LoadedEpisode],
    front_rgb: np.ndarray | None,
    third_person_rgb: np.ndarray | None,
    events: tuple[TimelineEvent, ...],
    max_duration_s: float,
    cfg: VisConfig,
    fonts: FontBank,
    map_cache: StaticMapGeometry | None = None,
) -> None:
    """Render single-method detailed analysis layout."""
    canvas = _start_canvas(surface, cfg)
    slot = synced.slots[method]

    _draw_top_header(
        canvas,
        episodes=episodes,
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        title="Vehicle Following Dashboard",
        cfg=cfg,
        fonts=fonts,
    )
    bev_h = 946.0
    cam_h = (bev_h - CARD_GAP) / 2.0
    cam_w = round(cam_h * 16.0 / 9.0)
    right_x = OUTER_MARGIN + cam_w + CARD_GAP
    right_w = LOGICAL_W - OUTER_MARGIN - right_x
    plots_y = VIEW_TOP + bev_h + CARD_GAP
    plots_h = TIMELINE_TOP - CARD_GAP - plots_y

    render_front_camera_panel(
        canvas,
        skia.Rect.MakeXYWH(OUTER_MARGIN, VIEW_TOP, cam_w, cam_h),
        method=method,
        rgb=front_rgb,
        record=slot.record,
        intrinsics=slot.episode.intrinsics if slot.episode else None,
        state=slot.state,
        cfg=cfg,
        fonts=fonts,
    )
    render_third_person_panel(
        canvas,
        skia.Rect.MakeXYWH(OUTER_MARGIN, VIEW_TOP + cam_h + CARD_GAP, cam_w, cam_h),
        method=method,
        rgb=third_person_rgb,
        record=slot.record,
        state=slot.state,
        cfg=cfg,
        fonts=fonts,
        mount=chase_mount_from_manifest(slot.episode.manifest) if slot.episode else None,
    )
    ep_speed_max, _, ep_steer_max = (
        _archive_limits(slot.episode.episode_dir / "config.toml") if slot.episode else (None, None, None)
    )
    render_bev_panel(
        canvas,
        skia.Rect.MakeXYWH(right_x, VIEW_TOP, right_w, bev_h),
        method=method,
        record=slot.record,
        state=slot.state,
        cfg=cfg,
        fonts=fonts,
        map_cache=map_cache,
        show_hud=True,
        speed_max_mps=ep_speed_max or 30.0,
        steer_max_rad=ep_steer_max or 0.38,
    )
    _draw_method_badge(
        canvas,
        right_x + 14.0,
        VIEW_TOP + 14.0,
        method=method,
        slot=slot,
        cfg=cfg,
        fonts=fonts,
    )
    render_comparative_plots(
        canvas,
        skia.Rect.MakeXYWH(OUTER_MARGIN, plots_y, CONTENT_W, plots_h),
        episodes={method: episodes[method]} if method in episodes else {},
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        cfg=cfg,
        fonts=fonts,
    )
    render_timeline_bar(
        canvas,
        skia.Rect.MakeXYWH(OUTER_MARGIN, TIMELINE_TOP, CONTENT_W, TIMELINE_H),
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        events=events,
        cfg=cfg,
        fonts=fonts,
    )
    canvas.restore()


def render_quad_dashboard(
    surface: skia.Surface,
    *,
    synced: SyncedFrame,
    episodes: dict[str, LoadedEpisode],
    front_rgbs: dict[str, np.ndarray | None],
    third_person_rgbs: dict[str, np.ndarray | None],
    events: tuple[TimelineEvent, ...],
    max_duration_s: float,
    cfg: VisConfig,
    fonts: FontBank,
    map_cache: StaticMapGeometry | None = None,
) -> None:
    """Render 4-Method 2x2 Clean View Mode: Front/Chase/BEV + Apple BEV HUD, no telemetry/plots."""
    canvas = _start_canvas(surface, cfg)
    visible_episodes = {method: episodes[method] for method in synced.slots if method in episodes}
    _draw_top_header(
        canvas,
        episodes=visible_episodes,
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        title="Vehicle Following Dashboard",
        cfg=cfg,
        fonts=fonts,
    )

    row_gap = 20.0
    cell_w = (CONTENT_W - METHOD_GAP) / 2.0
    total_h = TIMELINE_TOP - CARD_GAP - VIEW_TOP
    cell_h = (total_h - row_gap) / 2.0
    cam_gap = 12.0
    cam_h = (cell_h - cam_gap) / 2.0
    cam_w = round(cam_h * 16.0 / 9.0)
    bev_offset = cam_w + CARD_GAP
    bev_w = cell_w - bev_offset

    for idx, method in enumerate(tuple(synced.slots)[:4]):
        slot = synced.slots[method]
        col = idx % 2
        row = idx // 2
        cx = OUTER_MARGIN + col * (cell_w + METHOD_GAP)
        cy = VIEW_TOP + row * (cell_h + row_gap)
        render_front_camera_panel(
            canvas,
            skia.Rect.MakeXYWH(cx, cy, cam_w, cam_h),
            method=method,
            rgb=front_rgbs.get(method),
            record=slot.record,
            intrinsics=slot.episode.intrinsics if slot.episode else None,
            state=slot.state,
            cfg=cfg,
            fonts=fonts,
        )
        render_third_person_panel(
            canvas,
            skia.Rect.MakeXYWH(cx, cy + cam_h + cam_gap, cam_w, cam_h),
            method=method,
            rgb=third_person_rgbs.get(method),
            record=slot.record,
            state=slot.state,
            cfg=cfg,
            fonts=fonts,
            mount=chase_mount_from_manifest(slot.episode.manifest) if slot.episode else None,
        )
        bev_x = cx + bev_offset
        ep_speed_max, _, ep_steer_max = (
            _archive_limits(slot.episode.episode_dir / "config.toml") if slot.episode else (None, None, None)
        )
        render_bev_panel(
            canvas,
            skia.Rect.MakeXYWH(bev_x, cy, bev_w, cell_h),
            method=method,
            record=slot.record,
            state=slot.state,
            cfg=cfg,
            fonts=fonts,
            map_cache=map_cache,
            show_hud=True,
            speed_max_mps=ep_speed_max or 30.0,
            steer_max_rad=ep_steer_max or 0.38,
        )
        _draw_method_badge(
            canvas,
            bev_x + 12.0,
            cy + 12.0,
            method=method,
            slot=slot,
            cfg=cfg,
            fonts=fonts,
        )

    render_timeline_bar(
        canvas,
        skia.Rect.MakeXYWH(OUTER_MARGIN, TIMELINE_TOP, CONTENT_W, TIMELINE_H),
        elapsed_s=synced.elapsed_s,
        max_duration_s=max_duration_s,
        events=events,
        cfg=cfg,
        fonts=fonts,
    )
    canvas.restore()
