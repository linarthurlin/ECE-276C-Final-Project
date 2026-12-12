"""Canonical SE(2) coordinate transforms and pinhole camera projections.

CARLA world uses left-handed (x, y-right, CW-yaw) coordinates.
Ego-planar uses right-handed (x-forward, y-left, CCW-yaw) coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class BEVViewport:
    """Ego-centric heading-up BEV viewport mapping."""

    width: float
    height: float
    forward_range_m: float
    backward_range_m: float
    lateral_half_range_m: float

    @property
    def scale_px_per_m(self) -> float:
        sx = self.width / (2.0 * self.lateral_half_range_m)
        sy = self.height / (self.forward_range_m + self.backward_range_m)
        return min(sx, sy)

    @property
    def ego_origin_px(self) -> tuple[float, float]:
        scale = self.scale_px_per_m
        cx = self.width * 0.5
        cy = self.height - self.backward_range_m * scale
        return cx, cy

    def ego_to_pixel(self, x_fwd_m: float, y_left_m: float) -> tuple[float, float]:
        scale = self.scale_px_per_m
        cx, cy = self.ego_origin_px
        return cx - y_left_m * scale, cy - x_fwd_m * scale

    def world_to_pixel(
        self,
        wx: float,
        wy: float,
        ego_x: float,
        ego_y: float,
        ego_yaw_cw_rad: float,
    ) -> tuple[float, float]:
        ex, ey = world_to_ego_planar(wx, wy, ego_x, ego_y, ego_yaw_cw_rad)
        return self.ego_to_pixel(ex, ey)

    def in_bounds(self, x_fwd_m: float, y_left_m: float, margin_m: float = 0.0) -> bool:
        return (
            -self.backward_range_m + margin_m <= x_fwd_m <= self.forward_range_m - margin_m
            and -self.lateral_half_range_m + margin_m
            <= y_left_m
            <= self.lateral_half_range_m - margin_m
        )


def world_to_ego_planar(
    wx: float,
    wy: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_cw_rad: float,
) -> tuple[float, float]:
    """Convert CARLA world (x, y-right) to ego-planar (x-forward, y-left)."""
    dx = wx - ego_x
    dy = wy - ego_y
    c = math.cos(ego_yaw_cw_rad)
    s = math.sin(ego_yaw_cw_rad)
    return dx * c + dy * s, dx * s - dy * c


def world_points_to_ego_planar(
    points: Iterable[tuple[float, float]],
    ego_x: float,
    ego_y: float,
    ego_yaw_cw_rad: float,
) -> list[tuple[float, float]]:
    """Batch convert CARLA world points to ego-planar (x-forward, y-left)."""
    c = math.cos(ego_yaw_cw_rad)
    s = math.sin(ego_yaw_cw_rad)
    out: list[tuple[float, float]] = []
    for wx, wy in points:
        dx = wx - ego_x
        dy = wy - ego_y
        out.append((dx * c + dy * s, dx * s - dy * c))
    return out


def ego_planar_to_world(
    x_fwd: float,
    y_left: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_cw_rad: float,
) -> tuple[float, float]:
    """Convert ego-planar (x-forward, y-left) to CARLA world (x, y-right)."""
    c = math.cos(ego_yaw_cw_rad)
    s = math.sin(ego_yaw_cw_rad)
    return ego_x + x_fwd * c + y_left * s, ego_y + x_fwd * s - y_left * c


def relative_heading_ccw(ego_yaw_cw_rad: float, target_yaw_cw_rad: float) -> float:
    """Compute target heading in ego-planar CCW frame (radians, wrapped to [-pi, pi])."""
    diff = ego_yaw_cw_rad - target_yaw_cw_rad
    return (diff + math.pi) % (2.0 * math.pi) - math.pi


def project_ego_ground_points(
    points_ego_xy: Iterable[tuple[float, float]],
    *,
    width: int,
    height: int,
    fov_degrees: float,
    camera_height_m: float,
    camera_forward_m: float = 1.0,
    z_world_m: float = 0.0,
) -> list[tuple[float, float]]:
    """Project ego-planar (x-fwd, y-left) points at height z_world_m onto camera pixels."""
    if fov_degrees <= 1e-3 or width <= 0 or height <= 0:
        return []
    fx = width / (2.0 * math.tan(math.radians(fov_degrees) * 0.5))
    fy = fx
    cx = width * 0.5
    cy = height * 0.5
    z_cam = z_world_m - camera_height_m
    out: list[tuple[float, float]] = []
    for x_m, y_m in points_ego_xy:
        x_cam = x_m - camera_forward_m
        if x_cam <= 0.25:
            continue
        u = cx - fx * (y_m / x_cam)
        v = cy - fy * (z_cam / x_cam)
        out.append((u, v))
    return out


def camera_coordinates(points, mount, *, height_m=0.0):
    """Ego-planar points to archived camera right/up/depth coordinates."""
    return camera_coordinates_xyz(((x, left, height_m) for x, left in points), mount)


def camera_coordinates_xyz(points, mount):
    """Rigid ego 3D coordinates to the archived camera right/up/depth frame."""
    pitch, yaw, roll = map(math.radians, (mount.pitch, mount.yaw, mount.roll))
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    coordinates = []
    for x, left, height in points:
        dx, dy, dz = x - mount.relative_x, -left - mount.relative_y, height - mount.relative_z
        depth = cp * (cy * dx + sy * dy) + sp * dz
        right = (cy * sp * sr - sy * cr) * dx + (sy * sp * sr + cy * cr) * dy - cp * sr * dz
        up = (-cy * sp * cr - sy * sr) * dx + (-sy * sp * cr + cy * sr) * dy + cp * cr * dz
        coordinates.append((right, up, depth))
    return coordinates


def project_chase_ego_points(points, mount, *, height_m=0.0):
    """Project ego-planar points using the archived CARLA rigid camera mount."""
    focal = mount.image_width / (2.0 * math.tan(math.radians(mount.fov) / 2.0))
    return [(mount.image_width / 2 + focal * right / depth,
             mount.image_height / 2 - focal * up / depth)
            for right, up, depth in camera_coordinates(points, mount, height_m=height_m)
            if math.isfinite(depth) and depth > 0.25]
