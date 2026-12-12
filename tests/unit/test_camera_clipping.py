"""The display starts ahead of the physical bumper without modifying control."""

import math
from types import SimpleNamespace

import numpy as np
import skia

from leader_following.visualization.camera_clipping import (
    clip_path_ahead, clip_polygon_ahead, front_bumper_x,
)
from leader_following.visualization.vis_config import ThirdPersonCameraConfig, load_vis_config


def test_front_bumper_comes_from_recorded_body_geometry():
    observer = {"physical": {"ego": {"bbox_center_local_m": [0.1, 0, 0.8],
                                    "bbox_extent_m": [2, 0.9, 0.7]}}}
    assert front_bumper_x(observer) == 2.1
    assert front_bumper_x({}) is None


def test_straight_turn_stop_and_missing_path_clip_at_bumper_without_bridging():
    points = ((0, 0), (4, 0), (0, 4), (4, 4), (math.nan, 0), (5, 5), (6, 6))
    assert clip_path_ahead(points, 2) == (
        ((2, 0), (4, 0), (2, 2)), ((2, 4), (4, 4)), ((5, 5), (6, 6)),
    )
    assert clip_path_ahead(((0, 0), (0, 0)), 2) == ()
    polygon = clip_polygon_ahead(((-3, -1), (4, -1), (4, 1), (-3, 1)), 2)
    assert min(point[0] for point in polygon) == 2
    assert max(point[0] for point in polygon) == 4


def test_camera_keeps_supported_fill_and_unfilled_dashed_tangent_without_mask():
    from leader_following.visualization.skia_camera import _projected_layers
    from leader_following.visualization.transforms import project_chase_ego_points

    mount = ThirdPersonCameraConfig(relative_x=0, relative_z=2, pitch=0,
                                   image_width=640, image_height=360)
    record = SimpleNamespace(
        supported_reference_ego_xy=((4, 0), (10, 0)),
        extrapolated_reference_ego_xy=(((10, 0), (30, 0)),),
        predicted_horizon_ego_xy=((4, 0), (10, 0), (30, 0)),
        breadcrumb_ego_xy=(), front_bumper_ego_x_m=2,
        vehicle_width_m=1.8, vehicle_length_m=4,
        lookahead_ego_xy=None, lead_pose_ego=None,
    )
    surface = skia.Surface(640, 360)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(128, 128, 128))
    legend = _projected_layers(
        canvas, record, lambda p, **k: project_chase_ego_points(p, mount, **k),
        skia.Rect.MakeWH(640, 360), 1, 1, 'baseline', load_vis_config(), mount,
    )
    pixels = surface.makeImageSnapshot().toarray()[:, :, :3]
    assert np.any(pixels[286, 293] != 128)
    assert np.all(pixels[212, 312] == 128)
    assert np.all(pixels[202:232, 318:323] == 128)
    assert [label for label, _ in legend] == ['CONTROL REF']
    assert record.predicted_horizon_ego_xy[-1] == (30, 0)
