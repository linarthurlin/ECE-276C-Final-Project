"""Waymo-inspired Skia BEV / World Model renderer."""

from __future__ import annotations

import math

import skia

from leader_following.visualization.data_loader import FrameRecord, StaticMapGeometry
from leader_following.visualization.methods import METHOD_LABELS
from leader_following.visualization.skia_canvas import (
    FontBank,
    draw_pill,
    draw_text,
    hex_to_skia,
    make_fill,
    make_stroke,
)
from leader_following.visualization.skia_telemetry import draw_arc_gauge, tracking_badge
from leader_following.visualization.skia_vehicle import (
    draw_offscreen_lead_indicator,
    draw_orientation_free_marker,
    draw_procedural_vehicle,
)
from leader_following.visualization.transforms import (
    BEVViewport,
    relative_heading_ccw,
    world_points_to_ego_planar,
    world_to_ego_planar,
)
from leader_following.visualization.vis_config import VisConfig
from leader_following.visualization.trajectory_ribbon import draw_ribbon, reference_layers, reference_trajectory, ribbon_mesh


def _draw_polyline(
    canvas: skia.Canvas,
    pts_px: list[tuple[float, float]],
    paint: skia.Paint,
    *,
    closed: bool = False,
) -> None:
    if len(pts_px) < 2:
        return
    path = skia.Path()
    path.moveTo(pts_px[0][0], pts_px[0][1])
    for x, y in pts_px[1:]:
        path.lineTo(x, y)
    if closed:
        path.close()
    canvas.drawPath(path, paint)


def _world_to_px_list(
    pts_world: tuple[tuple[float, float], ...],
    vp: BEVViewport,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> list[tuple[float, float]]:
    ego_pts = world_points_to_ego_planar(pts_world, ego_x, ego_y, ego_yaw)
    return [vp.ego_to_pixel(x, y) for x, y in ego_pts]


def render_bev_panel(
    canvas: skia.Canvas,
    rect: skia.Rect,
    *,
    method: str,
    record: FrameRecord | None,
    state: str,
    cfg: VisConfig,
    fonts: FontBank,
    map_cache: StaticMapGeometry | None = None,
    show_hud: bool = False,
    speed_max_mps: float = 30.0,
    steer_max_rad: float = 0.38,
) -> None:
    """Render Waymo-style heading-up ego-centric BEV inside ``rect``."""
    colors = cfg.colors
    style = cfg.theme.style
    method_color = colors.method_color(method)
    canvas.drawRect(rect, make_fill(colors.background))

    if record is None or state == "unavailable":
        f = fonts.font(14.0, bold=True)
        draw_text(
            canvas,
            f"{METHOD_LABELS.get(method, method)} BEV unavailable",
            (rect.left() + rect.right()) * 0.5,
            (rect.top() + rect.bottom()) * 0.5,
            f,
            colors.text_secondary,
            align="center",
        )
        return

    vp = BEVViewport(
        width=rect.width(),
        height=rect.height(),
        forward_range_m=cfg.bev.forward_range_m,
        backward_range_m=cfg.bev.backward_range_m,
        lateral_half_range_m=cfg.bev.lateral_half_range_m,
    )
    scale = vp.scale_px_per_m
    ex, ey = record.ego_xy
    eyaw = record.ego_yaw_cw_rad

    canvas.save()
    canvas.clipRRect(skia.RRect.MakeRectXY(rect, cfg.layout.scene_radius, cfg.layout.scene_radius))
    canvas.translate(rect.left(), rect.top())

    # 2. Static Road Geometry (map_cache if available, else road_left/road_right corridor)
    if map_cache is not None and cfg.shows("map-context"):
        for poly in map_cache.junction_polygons:
            px = _world_to_px_list(poly, vp, ex, ey, eyaw)
            _draw_polyline(canvas, px, make_fill(colors.road_surface), closed=True)
        for line in map_cache.road_polylines:
            px = _world_to_px_list(line, vp, ex, ey, eyaw)
            _draw_polyline(canvas, px, make_stroke(colors.road_boundary, 1.4))
        for line in map_cache.lane_markings:
            px = _world_to_px_list(line, vp, ex, ey, eyaw)
            _draw_polyline(
                canvas, px, make_stroke(colors.lane_marking, 1.0, dash=(6.0, 6.0))
            )
        for line in map_cache.lane_centerlines:
            px = _world_to_px_list(line, vp, ex, ey, eyaw)
            _draw_polyline(canvas, px, make_stroke(colors.road_boundary, 1.0))

    if record.road_left_world and record.road_right_world and cfg.shows("map-context"):
        left_px = _world_to_px_list(record.road_left_world, vp, ex, ey, eyaw)
        right_px = _world_to_px_list(record.road_right_world, vp, ex, ey, eyaw)
        if len(left_px) >= 2 and len(right_px) >= 2:
            corridor = left_px + list(reversed(right_px))
            _draw_polyline(
                canvas, corridor, make_fill(colors.road_surface), closed=True
            )
            _draw_polyline(canvas, left_px, make_stroke(colors.road_boundary, 1.4))
            _draw_polyline(canvas, right_px, make_stroke(colors.road_boundary, 1.4))

    if record.route_world and cfg.shows('map-context'):
        route_px = _world_to_px_list(record.route_world, vp, ex, ey, eyaw)
        _draw_polyline(
            canvas,
            route_px,
            make_stroke(colors.road_boundary, 1.2, dash=style.reference_dash),
        )

    if (record.object_fov_degrees is not None and record.object_sensor_xy is not None
            and record.object_sensor_yaw_rad is not None):
        sx, sy = record.object_sensor_xy
        half = math.radians(record.object_fov_degrees / 2)
        radius = min(cfg.bev.forward_range_m, 35.0)
        wedge = [(sx, sy)] + [(sx + radius * math.cos(record.object_sensor_yaw_rad - half + 2 * half * i / 32),
                              sy + radius * math.sin(record.object_sensor_yaw_rad - half + 2 * half * i / 32)) for i in range(33)]
        _draw_polyline(canvas, [vp.ego_to_pixel(x, y) for x, y in wedge],
                       make_fill(colors.text_secondary, 18), closed=True)

    gt_paint = make_stroke(colors.ground_truth, 1.8, dash=style.ground_truth_dash)
    if cfg.shows("observer-gt", research=True):
        for track in (record.lead_track_world, record.ego_track_world):
            _draw_polyline(canvas, _world_to_px_list(track[-80:], vp, ex, ey, eyaw), gt_paint)

    is_research = cfg.profile == "research"
    observed_px = ([vp.ego_to_pixel(x, y) for x, y in record.raw_observations_ego_xy]
                   if cfg.shows("bev-raw") else [])
    if is_research:
        for x, y in record.committed_history_ego_xy:
            px, py = vp.ego_to_pixel(x, y)
            canvas.drawCircle(px, py, 2.7, make_stroke(method_color, 1.0, 145))
    if record.association_ego_xy is not None:
        px, py = vp.ego_to_pixel(*record.association_ego_xy)
        canvas.drawCircle(px, py, 5.5, make_stroke(method_color, 1.8, 160))
    segment_count = len(observed_px) - 1
    if segment_count > 0 and cfg.shows("bev-raw", research=True):
        step = max(1, math.ceil(segment_count / 8))
        for i in range(0, segment_count, step):
            end = min(i + step, segment_count)
            alpha = round(style.history_alpha * (0.15 + 0.85 * end / segment_count))
            _draw_polyline(
                canvas, observed_px[i : end + 1], make_stroke(colors.ground_truth, 2.0, alpha)
            )

    # 4. Method-Specific Truthful Layers
    if record.predicted_lane_world and (
        record.lane_confidence is None or record.lane_confidence >= 0.3
    ):
        lane_px = _world_to_px_list(record.predicted_lane_world, vp, ex, ey, eyaw)
        _draw_polyline(
            canvas, lane_px, make_stroke(colors.accent_strong, 2.2, 180)
        )

    reference, reference_label = reference_trajectory(record)
    vehicle_width = record.vehicle_width_m or cfg.bev.vehicle_width_m
    vehicle_length = record.vehicle_length_m or cfg.bev.vehicle_length_m
    if reference and cfg.shows("controller-reference"):
        for points, _, extrapolated in reference_layers(record):
            if extrapolated:
                continue
            if method == "classical_rts":
                draw_ribbon(canvas, ribbon_mesh(points, vehicle_width * 1.45),
                            lambda polygon: tuple(vp.ego_to_pixel(x, y) for x, y in polygon),
                            method_color, 20)
            draw_ribbon(canvas, ribbon_mesh(points, vehicle_width),
                        lambda polygon: tuple(vp.ego_to_pixel(x, y) for x, y in polygon),
                        method_color, max(24, style.ribbon_alpha - 10))
        for points, _, extrapolated in reference_layers(record):
            if extrapolated:
                continue
            plan_px = [vp.ego_to_pixel(x, y) for x, y in points]
            if method in ("rtsnet_history", "rtsnet_ltv_mpc"):
                glow = make_stroke(method_color, 13.0, 58)
                glow.setStrokeCap(skia.Paint.kRound_Cap)
                glow.setStrokeJoin(skia.Paint.kRound_Join)
                _draw_polyline(canvas, plan_px, glow)
            core_w = 5.0 if method == "baseline" else 6.5
            core = make_stroke(method_color, core_w, 255)
            core.setStrokeCap(skia.Paint.kRound_Cap)
            core.setStrokeJoin(skia.Paint.kRound_Join)
            _draw_polyline(canvas, plan_px, core)
        if method in ("raw_ltv_mpc", "classical_rts_ltv_mpc", "rtsnet_ltv_mpc") and record.lookahead_ego_xy is not None:
            lx_m, ly_m = record.lookahead_ego_xy
            if lx_m > 0.2:
                mpc_pts = [vp.ego_to_pixel(0.0, 0.0), vp.ego_to_pixel(lx_m * 0.5, ly_m * 0.45), vp.ego_to_pixel(lx_m, ly_m)]
                mpc_paint = make_stroke(colors.accent_strong, 3.0, 215, dash=(8.0, 6.0))
                mpc_paint.setStrokeCap(skia.Paint.kRound_Cap)
                _draw_polyline(canvas, mpc_pts, mpc_paint)
    if record.ego_plan_ego_xy and cfg.shows("controller-reference"):
        ego_plan_px = [vp.ego_to_pixel(x, y) for x, y in record.ego_plan_ego_xy]
        _draw_polyline(canvas, ego_plan_px, make_stroke(method_color, 1.8, 230))
        for px, py in ego_plan_px[::3]:
            canvas.drawCircle(px, py, 2.2, make_fill(method_color, 230))
    if is_research and cfg.shows("bev-selected"):
        for x, y in record.breadcrumb_ego_xy:
            px, py = vp.ego_to_pixel(x, y)
            canvas.drawRect(skia.Rect.MakeXYWH(px - 2, py - 2, 4, 4), make_fill(method_color))
    for px, py in observed_px:
        canvas.drawCircle(px, py, 2.2, make_fill(colors.text_primary, 175))
        canvas.drawCircle(px, py, 1.1, make_fill(colors.panel, 235))
    if record.refined_history_ego_xy and cfg.shows("bev-refined"):
        for x, y in record.refined_history_ego_xy:
            px, py = vp.ego_to_pixel(x, y)
            canvas.drawCircle(px, py, 3.0, make_fill(method_color))

    if record.lead_forecast_ego:
        fc_px = [vp.ego_to_pixel(p[1], p[2]) for p in record.lead_forecast_ego]
        # Uncertainty ellipses (ego-local sigma_x, sigma_y around lead_forecast[k])
        if record.lead_uncertainty_ego:
            n_u = min(len(record.lead_forecast_ego), len(record.lead_uncertainty_ego))
            for k in range(0, n_u, 2):
                _, fx_m, fy_m, _ = record.lead_forecast_ego[k]
                sx_m, sy_m = record.lead_uncertainty_ego[k]
                cu, cv = vp.ego_to_pixel(fx_m, fy_m)
                rx = max(2.0, sy_m * scale)
                ry = max(2.0, sx_m * scale)
                oval = skia.Rect.MakeXYWH(cu - rx, cv - ry, 2.0 * rx, 2.0 * ry)
                canvas.drawOval(oval, make_fill(colors.forecast_ghost, style.ribbon_alpha))
                canvas.drawOval(oval, make_stroke(colors.lead_forecast, 0.8, 95))
        _draw_forecast_ghosts(canvas, fc_px, cfg, scale)
        _draw_polyline(
            canvas, fc_px,
            make_stroke(colors.lead_forecast, style.method_line_width, dash=style.forecast_dash),
        )

    if record.lookahead_ego_xy is not None and method in ("raw_ltv_mpc", "classical_rts_ltv_mpc", "rtsnet_ltv_mpc") and cfg.shows('bev-selected'):
        lu, lv = vp.ego_to_pixel(*record.lookahead_ego_xy)
        canvas.drawCircle(lu, lv, 6.0, make_stroke(colors.accent_strong, 2.0))
        canvas.drawCircle(lu, lv, 2.5, make_fill(colors.accent_strong))

    badge_txt, badge_col = tracking_badge(record, state, cfg)
    # 5. Ground-Truth Vehicles (Lead & Ego)
    lx_ego, ly_ego = world_to_ego_planar(
        record.lead_xy[0], record.lead_xy[1], ex, ey, eyaw
    )
    lu, lv = vp.ego_to_pixel(lx_ego, ly_ego)
    if record.has_observer_geometry and cfg.shows('observer-gt') and vp.in_bounds(lx_ego, ly_ego, margin_m=1.0):
        lead_rel_yaw = relative_heading_ccw(eyaw, record.lead_yaw_cw_rad)
        draw_procedural_vehicle(
            canvas,
            cx=lu,
            cy=lv,
            heading_up_rad=lead_rel_yaw,
            scale_px_per_m=scale,
            length_m=record.lead_vehicle_length_m or cfg.bev.vehicle_length_m,
            width_m=record.lead_vehicle_width_m or cfg.bev.vehicle_width_m,
            body_hex=colors.lead_vehicle,
            accent_hex=colors.vehicle_outline,
            colors=colors,
        )
    elif record.has_observer_geometry and cfg.shows('observer-gt'):
        dist = math.hypot(lx_ego, ly_ego)
        local_rect = skia.Rect.MakeWH(rect.width(), rect.height())
        draw_offscreen_lead_indicator(
            canvas, local_rect, lu, lv, dist, fonts, colors.text_primary
        )

    ego_u, ego_v = vp.ego_to_pixel(0.0, 0.0)
    draw_procedural_vehicle(
        canvas,
        cx=ego_u,
        cy=ego_v,
        heading_up_rad=0.0,
        scale_px_per_m=scale,
        length_m=vehicle_length,
        width_m=vehicle_width,
        body_hex=method_color,
        accent_hex=method_color,
        colors=colors,
        steer_rad=record.steer_cmd_rad if record.steer_cmd_rad is not None and math.isfinite(record.steer_cmd_rad) else 0.0,
        is_ego=True,
    )

    # Estimated lead pose marker (honest to method capability)
    if record.lead_pose_ego is not None:
        est_x, est_y, est_yaw = record.lead_pose_ego
        eu, ev = vp.ego_to_pixel(est_x, est_y)
        is_degraded = badge_txt in ("COASTING", "FALLBACK", "TARGET LOST")
        est_col = badge_col if is_degraded else method_color
        if est_yaw is None:
            draw_orientation_free_marker(
                canvas, eu, ev, est_col, radius=7.5, dashed=is_degraded
            )
        else:
            canvas.save()
            canvas.translate(eu, ev)
            canvas.rotate(-math.degrees(est_yaw))
            gl = (record.lead_vehicle_length_m or cfg.bev.vehicle_length_m) * scale * 0.5
            gw = (record.lead_vehicle_width_m or cfg.bev.vehicle_width_m) * scale * 0.5
            grect = skia.RRect.MakeRectXY(
                skia.Rect.MakeLTRB(-gw, -gl, gw, gl), gw * 0.25, gw * 0.25
            )
            canvas.drawRRect(
                grect,
                make_stroke(
                    est_col, 1.5, 210, dash=(4.0, 3.0) if is_degraded else None
                ),
            )
            canvas.restore()


    if state == "terminated":
        canvas.drawRect(
            skia.Rect.MakeWH(rect.width(), rect.height()),
            make_fill(colors.background, 120),
        )

    # Soft edge fade-out gradients blending seamlessly into Dashboard background
    w, h = rect.width(), rect.height()
    edge_solid = hex_to_skia(colors.background, 255)
    edge_clear = hex_to_skia(colors.background, 0)
    for pts, box in (
        ([(0.0, 0.0), (0.0, 96.0)], skia.Rect.MakeXYWH(0.0, 0.0, w, 96.0)),
        ([(0.0, h), (0.0, h - 88.0)], skia.Rect.MakeXYWH(0.0, h - 88.0, w, 88.0)),
        ([(0.0, 0.0), (72.0, 0.0)], skia.Rect.MakeXYWH(0.0, 0.0, 72.0, h)),
        ([(w, 0.0), (w - 72.0, 0.0)], skia.Rect.MakeXYWH(w - 72.0, 0.0, 72.0, h)),
    ):
        fade_paint = skia.Paint(
            Shader=skia.GradientShader.MakeLinear(pts, [edge_solid, edge_clear]),
            AntiAlias=True,
        )
        canvas.drawRect(box, fade_paint)

    if show_hud:
        compact = w < 780.0
        gauge_r = 35.0 if compact else 44.0
        stroke_w = 7.5 if compact else 9.5
        val_sz = 19.0 if compact else 24.0
        unit_sz = 10.5 if compact else 12.0
        title_sz = 11.5 if compact else 13.0
        cy = h - gauge_r - 28.0
        cx1 = 18.0 + gauge_r
        cx2 = cx1 + gauge_r * 2.0 + (22.0 if compact else 28.0)

        spd = record.ego_speed_mps
        spd_valid = spd is not None and math.isfinite(spd)
        spd_frac = (spd / speed_max_mps) if (spd_valid and speed_max_mps > 0) else None
        draw_arc_gauge(
            canvas, cx1, cy, gauge_r,
            fraction=spd_frac, centered=False, color=method_color, colors=colors,
            val_str=f"{spd:.1f}" if spd_valid else "N/A",
            unit_str="m/s" if spd_valid else "",
            title="Vehicle Speed", fonts=fonts,
            stroke_w=stroke_w, val_size=val_sz, unit_size=unit_sz, title_size=title_sz,
        )

        steer = record.steer_cmd_rad
        steer_valid = steer is not None and math.isfinite(steer)
        steer_deg = math.degrees(steer) if steer_valid else None
        steer_frac = (steer / steer_max_rad) if (steer_valid and steer_max_rad > 0) else None
        draw_arc_gauge(
            canvas, cx2, cy, gauge_r,
            fraction=steer_frac, centered=True, color=method_color, colors=colors,
            val_str=f"{steer_deg:+.1f}" if steer_valid else "N/A",
            unit_str="deg" if steer_valid else "",
            title="Steering Angle", fonts=fonts,
            stroke_w=stroke_w, val_size=val_sz, unit_size=unit_sz, title_size=title_sz,
        )

    if badge_txt != "TRACKING":
        draw_pill(
            canvas,
            badge_txt,
            rect.width() - 8.0,
            8.0,
            fonts.font(11.5, bold=True),
            colors.panel,
            colors.text_primary,
            bg_alpha=255,
            border_hex=badge_col,
            border_alpha=255,
            align_right=True,
        )

    canvas.restore()


def _draw_forecast_ghosts(
    canvas: skia.Canvas,
    points: list[tuple[float, float]],
    cfg: VisConfig,
    scale: float,
) -> None:
    """Use archived forecast samples, inferring displayed heading from adjacent positions."""
    last_center = None
    last_idx = len(points) - 1
    for i in sorted({last_idx // 2, last_idx}, reverse=True):
        if i < 1:
            continue
        x, y = points[i]
        if last_center and math.dist((x, y), last_center) < cfg.bev.vehicle_length_m * scale:
            continue
        for px, py in reversed(points[:i]):
            if math.hypot(x - px, y - py) > 0.01:
                break
        else:
            continue
        draw_procedural_vehicle(
            canvas,
            cx=x,
            cy=y,
            heading_up_rad=math.atan2(px - x, py - y),
            scale_px_per_m=scale,
            length_m=cfg.bev.vehicle_length_m,
            width_m=cfg.bev.vehicle_width_m,
            body_hex=cfg.colors.forecast_ghost,
            accent_hex=cfg.colors.lead_forecast,
            colors=cfg.colors,
            ghost_alpha=cfg.theme.style.ghost_alpha,
        )
        last_center = (x, y)
