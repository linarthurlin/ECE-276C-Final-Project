"""Skia-Python camera panels (Third-Person Chase & Front Camera with Overlays)."""

from __future__ import annotations

import math
import numpy as np
import skia

from leader_following.visualization.data_loader import CameraIntrinsics, FrameRecord
from leader_following.visualization.camera_clipping import (
    clip_path_ahead, clip_polygon_ahead,
)
from leader_following.visualization.skia_canvas import (
    FontBank,
    draw_panel_box,
    draw_pill,
    draw_text,
    make_fill,
    make_stroke,
    rgb_numpy_to_skia_image,
)
from leader_following.visualization.skia_telemetry import tracking_badge
from leader_following.visualization.transforms import (
    project_chase_ego_points,
    project_ego_ground_points,
)
from leader_following.visualization.vis_config import ThirdPersonCameraConfig, VisConfig
from leader_following.visualization.trajectory_ribbon import (
    draw_ribbon, project_centerline, project_ribbon_polygon,
    reference_layers, ribbon_mesh,
)


def _fit_rect_cover(
    bounds: skia.Rect, img_w: int, img_h: int
) -> tuple[skia.Rect, float, float]:
    """Compute centered aspect-ratio-preserving cover rect filling ``bounds``."""
    if img_w <= 0 or img_h <= 0:
        return bounds, 1.0, 1.0
    scale = max(bounds.width() / img_w, bounds.height() / img_h)
    w = img_w * scale
    h = img_h * scale
    left = bounds.left() + (bounds.width() - w) * 0.5
    top = bounds.top() + (bounds.height() - h) * 0.5
    return skia.Rect.MakeXYWH(left, top, w, h), scale, scale


def chase_mount_from_manifest(manifest):
    chase = manifest.get("third_person") or {}
    settings = chase.get("settings")
    if chase.get("attachment") != "Rigid" or not isinstance(settings, dict):
        return None
    keys = ("relative_x", "relative_y", "relative_z", "pitch", "yaw", "roll",
            "fov", "image_width", "image_height")
    values = {key: settings.get(key) for key in keys}
    if any(type(value) not in (float, int) or not math.isfinite(value)
           for value in values.values()):
        return None
    if not (0 < values["fov"] < 180 and values["image_width"] > 0 and values["image_height"] > 0):
        return None
    return ThirdPersonCameraConfig(**values)


def _projected_layers(canvas, record, project, dst, sx, sy, method, cfg, mount=None):
    colors, style = cfg.colors, cfg.theme.style
    legend = []
    ox, oy = dst.left(), dst.top()
    canvas.save()
    front_x = None
    if mount is not None:
        front_x = (record.front_bumper_ego_x_m if record.front_bumper_ego_x_m is not None
                   else (record.vehicle_length_m or cfg.bev.vehicle_length_m) / 2)
    width = record.vehicle_width_m or cfg.bev.vehicle_width_m
    if mount is not None and cfg.shows("controller-reference"):
        mcol = colors.method_color(method)
        for reference, label, is_extrapolated in reference_layers(record):
            if not reference or is_extrapolated:
                continue
            def project_polygon(polygon):
                if front_x is not None:
                    polygon = clip_polygon_ahead(polygon, front_x)
                return tuple((ox + u * sx, oy + v * sy)
                             for u, v in project_ribbon_polygon(polygon, mount))
            draw_ribbon(canvas, ribbon_mesh(reference, width), project_polygon,
                        mcol, 55)
            centerline = skia.Path()
            sections = clip_path_ahead(reference, front_x) if front_x is not None else (reference,)
            for section in sections:
                for start, end in project_centerline(section, mount):
                    centerline.moveTo(ox + start[0] * sx, oy + start[1] * sy)
                    centerline.lineTo(ox + end[0] * sx, oy + end[1] * sy)
            glow = make_stroke(mcol, 8.5, 65)
            glow.setStrokeCap(skia.Paint.kRound_Cap)
            glow.setStrokeJoin(skia.Paint.kRound_Join)
            canvas.drawPath(centerline, glow)
            core = make_stroke(mcol, 4.0, 245)
            core.setStrokeCap(skia.Paint.kRound_Cap)
            core.setStrokeJoin(skia.Paint.kRound_Join)
            canvas.drawPath(centerline, core)
            content = label
            if cfg.profile == 'research':
                origin = 'ARCHIVE' if record.vehicle_width_m else 'CONFIG'
                content += f' · {width:.2f} m ({origin})'
            if content not in [item[0] for item in legend]:
                legend.append((content, mcol))
    layers = (
        ("LEAD FORECAST", tuple((p[1], p[2]) for p in record.lead_forecast_ego),
         colors.lead_forecast, style.forecast_dash),
    ) if cfg.profile == "research" else ()
    for label, points, color, dash in layers:
        if len(points) < 2:
            continue
        pixels = project(points)
        if len(pixels) < 2:
            continue
        path = skia.Path()
        path.moveTo(ox + pixels[0][0] * sx, oy + pixels[0][1] * sy)
        for u, v in pixels[1:]:
            path.lineTo(ox + u * sx, oy + v * sy)
        canvas.drawPath(path, make_stroke(colors.camera_scrim, style.method_line_width + 2.0, dash=dash))
        canvas.drawPath(path, make_stroke(color, style.method_line_width, dash=dash))
        legend.append((label, color))

    if (record.lookahead_ego_xy is not None and method == "rtsnet_ltv_mpc"
            and cfg.shows('virtual-reference')
            and (front_x is None or record.lookahead_ego_xy[0] >= front_x)):
        target = project([record.lookahead_ego_xy])
        if target:
            x, y = ox + target[0][0] * sx, oy + target[0][1] * sy
            marker = skia.Path()
            marker.moveTo(x, y - 7)
            for point in ((x + 7, y), (x, y + 7), (x - 7, y)):
                marker.lineTo(*point)
            marker.close()
            canvas.drawPath(marker, make_stroke(colors.method_color(method), 2.2))

    if record.lead_pose_ego is not None:
        pixels = project([record.lead_pose_ego[:2]], height_m=0.0)
        if pixels:
            u, v = pixels[0]
            x, y = ox + u * sx, oy + v * sy
            if dst.contains(x, y):
                color = colors.method_color(method)
                canvas.drawCircle(x, y, 11.0, make_fill(color, 65))
                canvas.drawCircle(x, y, 6.5, make_stroke(colors.camera_text, 2.0, 235))
                canvas.drawCircle(x, y, 3.5, make_fill(color, 255))
                if not legend:
                    legend.append(("LEAD EST", color))
    canvas.restore()
    return legend


def _camera_readout(canvas, dst, record, state, legend, cfg, fonts, *, chase=False):
    colors, style = cfg.colors, cfg.theme.style
    if cfg.profile == 'presentation':
        summary = legend[0][0] if legend else 'Reference not recorded'
        if not chase and record.lead_pose_ego:
            summary = f'Range {math.hypot(*record.lead_pose_ego[:2]):.1f} m · {summary}'
        lines = (summary,) + tuple(label for label, _ in legend[1:])
    elif chase:
        clearance = record.observed_body_clearance_m
        summary = f"EGO {record.ego_speed_mps:.1f} m/s · OBSERVER"
        secondary = (f"Body clearance {clearance:.2f} m · GT"
                     if clearance is not None else "Body clearance not recorded") if cfg.shows('chase-distance') else 'Projected reference · observer only'
        lines = (summary, secondary)
    else:
        pose = record.lead_pose_ego
        summary = f"EST range {math.hypot(*pose[:2]):.2f} m" if pose else "Object estimate unavailable"
        secondary = legend[0][0] if legend else "Reference not recorded"
        if not legend and pose:
            secondary = "RGB is observer only"
        lines = (summary, secondary)
    for row, content in enumerate(lines):
        font = fonts.font(cfg.layout.camera_hud_size, bold=True)
        while font.measureText(content) > dst.width() - 44 and font.getSize() > 11:
            font = fonts.font(font.getSize() - 1, bold=True)
        draw_pill(
            canvas, content, dst.left() + 10, dst.bottom() - len(lines) * 27 - 10 + row * 27, font,
            colors.camera_scrim, colors.camera_text, border_hex=colors.camera_scrim,
            bg_alpha=style.camera_scrim_alpha,
        )


def render_third_person_panel(
    canvas: skia.Canvas,
    rect: skia.Rect,
    *,
    method: str,
    rgb: np.ndarray | None,
    record: FrameRecord | None,
    state: str,
    cfg: VisConfig,
    fonts: FontBank,
    mount: ThirdPersonCameraConfig | None = None,
) -> None:
    """Render Third-Person Chase Camera view (or honest unavailable placeholder)."""
    colors = cfg.colors
    style = cfg.theme.style
    has_image = rgb is not None and state != "unavailable"
    draw_panel_box(
        canvas, rect, colors, radius=cfg.layout.scene_radius,
        bg_hex=colors.panel if has_image else colors.panel_secondary,
    )

    canvas.save()
    canvas.clipRRect(skia.RRect.MakeRectXY(rect, cfg.layout.scene_radius, cfg.layout.scene_radius))

    if has_image:
        img = rgb_numpy_to_skia_image(rgb)
        dst, sx, sy = _fit_rect_cover(rect, img.width(), img.height())
        canvas.drawImageRect(img, dst, skia.SamplingOptions(skia.FilterMode.kLinear))
        if record is not None and mount and (img.width(), img.height()) == (mount.image_width, mount.image_height):
            canvas.save()
            canvas.clipRect(dst)
            _projected_layers(
                canvas, record, lambda points, **kwargs: project_chase_ego_points(points, mount, **kwargs),
                dst, sx, sy, method, cfg, mount=mount,
            )
            canvas.restore()
    else:
        cx = (rect.left() + rect.right()) * 0.5
        cy = (rect.top() + rect.bottom()) * 0.5
        msg = (
            f"METHOD {method} UNAVAILABLE"
            if state == "unavailable"
            else "CHASE CAMERA UNAVAILABLE"
        )
        sub = (
            "Archived dataset does not include this method."
            if state == "unavailable"
            else "Requires capture with [third_person_camera]."
        )
        draw_text(
            canvas,
            msg,
            cx,
            cy - 4.0,
            fonts.font(14.0, bold=True),
            colors.text_secondary,
            align="center",
        )
        draw_text(
            canvas,
            sub,
            cx,
            cy + 18.0,
            fonts.font(12.0),
            colors.text_secondary,
            align="center",
        )

    if state == "terminated":
        canvas.drawRect(rect, make_fill(colors.camera_scrim, 120))

    draw_pill(
        canvas, "CHASE CAMERA", rect.left() + 14.0, rect.top() + 12.0,
        fonts.font(14.0, bold=True), colors.camera_scrim, colors.camera_text,
        bg_alpha=155,
    )

    if state == "terminated":
        draw_pill(
            canvas,
            f"ENDED AT {record.elapsed_s:.1f}s" if record else "TERMINATED",
            rect.right() - 10.0,
            rect.top() + 10.0,
            fonts.font(12.0, bold=True),
            colors.camera_scrim,
            colors.camera_text,
            bg_alpha=style.camera_scrim_alpha,
            border_hex=colors.failure,
            border_alpha=255,
            align_right=True,
        )

    canvas.restore()


def render_front_camera_panel(
    canvas: skia.Canvas,
    rect: skia.Rect,
    *,
    method: str,
    rgb: np.ndarray | None,
    record: FrameRecord | None,
    intrinsics: CameraIntrinsics | None,
    state: str,
    cfg: VisConfig,
    fonts: FontBank,
) -> None:
    """Render aspect-preserved Front Camera with synchronized overlays."""
    colors = cfg.colors
    style = cfg.theme.style
    has_image = rgb is not None and record is not None and state != "unavailable"
    draw_panel_box(
        canvas, rect, colors, radius=cfg.layout.scene_radius,
        bg_hex=colors.panel if has_image else colors.panel_secondary,
    )

    canvas.save()
    canvas.clipRRect(skia.RRect.MakeRectXY(rect, cfg.layout.scene_radius, cfg.layout.scene_radius))

    if rgb is None or record is None or state == "unavailable":
        draw_text(
            canvas,
            "FRONT CAMERA UNAVAILABLE",
            (rect.left() + rect.right()) * 0.5,
            (rect.top() + rect.bottom()) * 0.5,
            fonts.font(14.0, bold=True),
            colors.text_secondary,
            align="center",
        )
        canvas.restore()
        return

    img = rgb_numpy_to_skia_image(rgb)
    dst, sx, sy = _fit_rect_cover(rect, img.width(), img.height())
    canvas.drawImageRect(img, dst, skia.SamplingOptions(skia.FilterMode.kLinear))

    ox, oy = dst.left(), dst.top()
    canvas.save()
    canvas.clipRect(dst)
    legend = []
    if intrinsics is not None and (img.width(), img.height()) == (intrinsics.width, intrinsics.height):
        def project(points, *, height_m=0.0):
            return project_ego_ground_points(
                points, width=intrinsics.width, height=intrinsics.height,
                fov_degrees=intrinsics.fov_degrees,
                camera_height_m=intrinsics.camera_height_m,
                camera_forward_m=intrinsics.camera_forward_m, z_world_m=height_m,
            )
        front_mount = ThirdPersonCameraConfig(
            relative_x=intrinsics.camera_forward_m, relative_z=intrinsics.camera_height_m,
            pitch=0.0, yaw=0.0, roll=0.0, fov=intrinsics.fov_degrees,
            image_width=intrinsics.width, image_height=intrinsics.height,
        )
        legend = _projected_layers(canvas, record, project, dst, sx, sy, method, cfg, mount=front_mount)

    if record.detection_box_xyxy is not None and cfg.shows("front-detection"):
        x1, y1, x2, y2 = record.detection_box_xyxy
        detection = skia.Rect.MakeLTRB(ox + x1 * sx, oy + y1 * sy,
                                       ox + x2 * sx, oy + y2 * sy)
        box_color = colors.warning
        canvas.drawRect(detection, make_stroke(colors.camera_scrim, 4.0))
        canvas.drawRect(detection, make_stroke(box_color, 2.0))
        if legend and legend[-1][0] == "LEAD ESTIMATE":
            legend[-1] = ("DETECTION / POSE", box_color)
        else:
            legend.append(("DETECTION", box_color))
    canvas.restore()

    if state == "terminated":
        canvas.drawRect(rect, make_fill(colors.camera_scrim, 120))

    draw_pill(
        canvas, "FRONT CAMERA", rect.left() + 14.0, rect.top() + 12.0,
        fonts.font(14.0, bold=True), colors.camera_scrim, colors.camera_text,
        bg_alpha=155,
    )
    badge, badge_color = tracking_badge(record, state, cfg)
    if badge != "TRACKING":
        draw_pill(canvas, badge, rect.right() - 12, rect.top() + 12,
                  fonts.font(13, bold=True), colors.panel, colors.text_primary,
                  bg_alpha=255, border_hex=badge_color, align_right=True)
    scores = record.diagnostics
    badge_x = dst.left() + 10.0
    for label, key, color in (
        ("BRAKE", "brake_light_probability", colors.brake_light),
        ("LEFT", "left_turn_probability", colors.turn_signal),
        ("RIGHT", "right_turn_probability", colors.turn_signal),
    ):
        if key not in scores:
            continue
        badge_x += 6.0 + draw_pill(
            canvas,
            f"{label} {scores[key]:.0%}",
            badge_x,
            dst.top() + 36.0,
            fonts.font(11.0, bold=True),
            colors.camera_scrim,
            colors.camera_text,
            bg_alpha=style.camera_scrim_alpha,
            border_alpha=255,
            border_hex=color,
        )

    canvas.restore()
