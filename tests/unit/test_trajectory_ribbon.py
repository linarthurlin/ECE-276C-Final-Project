"""Metric trajectory footprint and its observer-only projections."""

from importlib import import_module
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from leader_following.visualization.data_loader import load_episode_streaming
from leader_following.visualization.vis_config import ThirdPersonCameraConfig


def ribbon_module():
    return import_module("leader_following.visualization.trajectory_ribbon")


def test_straight_ribbon_extends_half_vehicle_width_each_side():
    polygons = ribbon_module().ribbon_mesh([(0, 0), (10, 0)], 2.0)
    assert len(polygons) == 1
    assert set(polygons[0]) == {(0.0, 1.0), (0.0, -1.0), (10.0, 1.0), (10.0, -1.0)}


def test_turn_duplicate_and_missing_samples_have_bounded_no_bridge_geometry():
    module = ribbon_module()
    points = [(0, 0), (0, 0), (2, 0), (2, 2), (math.nan, 0), (20, 0), (22, 0)]
    polys = module.ribbon_mesh(points, 2.0)
    assert len(polys) >= 3
    for poly in polys:
        assert all(math.isfinite(v) for point in poly for v in point)
        assert max(p[0] for p in poly) - min(p[0] for p in poly) < 5.0
    assert module.ribbon_mesh([(0, 0), (0, 0)], 2.0) == ()
    for bad_width in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="width"):
            module.ribbon_mesh([(0, 0), (1, 0)], bad_width)


def test_camera_ribbon_is_perspective_projected_and_near_plane_clipped():
    m = ribbon_module()
    mount = ThirdPersonCameraConfig(
        relative_x=-5, relative_z=5, pitch=-45, image_width=640, image_height=360
    )
    polygon = ((0.0, 1.0), (10.0, 1.0), (10.0, -1.0), (0.0, -1.0))
    projected = m.project_ribbon_polygon(polygon, mount)
    assert len(projected) >= 3
    assert all(math.isfinite(v) for p in projected for v in p)
    # A near-plane crossing is clipped geometrically, rather than dropping vertices.
    front = ThirdPersonCameraConfig(
        relative_x=1, relative_z=1.6, pitch=0, image_width=640, image_height=360
    )
    crossing = m.project_ribbon_polygon(polygon, front)
    assert len(crossing) == 4
    assert m.project_ribbon_polygon(((-10, 1), (-9, 1), (-9, -1)), front) == ()
    near = m.project_ribbon_polygon(((5, 1), (5.1, 1), (5.1, -1), (5, -1)), front)
    far = m.project_ribbon_polygon(((15, 1), (15.1, 1), (15.1, -1), (15, -1)), front)
    assert max(p[0] for p in near) - min(p[0] for p in near) > max(
        p[0] for p in far
    ) - min(p[0] for p in far)


def test_reference_selector_never_uses_observer_route_as_control():
    m = ribbon_module()
    history = ((0, 0), (5, 1))
    plan = ((0, 0), (4, 0))
    record = SimpleNamespace(
        predicted_horizon_ego_xy=(),
        breadcrumb_ego_xy=history,
        route_world=((0, 0), (100, 0)),
        vehicle_width_m=1.9,
    )
    pts, label = m.reference_trajectory(record)
    assert pts == history and "HISTORY" in label
    record.predicted_horizon_ego_xy = plan
    assert m.reference_trajectory(record)[0] == plan
    record.predicted_horizon_ego_xy = record.breadcrumb_ego_xy = ()
    assert m.reference_trajectory(record)[0] == ()


def test_schema2_loader_binds_actual_history_and_observed_vehicle_width(tmp_path):
    ep = tmp_path / "baseline"
    ep.mkdir()
    (ep / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "method": "baseline",
                "sensor_model_version": "virtual-object",
            }
        )
    )
    s = dict(
        camera=dict(frame=1, timestamp=1.0, width=2, height=2, rgb=None),
        observation=dict(frame=1, timestamp=1.0, follower_speed_mps=1.0),
        observer=dict(
            follower_position=[10, 20, 0],
            leader_position=[20, 20, 0],
            follower_heading_rad=0.0,
            body_rectangles=dict(
                ego=[10, -20, 0, 2.0, 0.95], leader=[20, -20, 0, 2.5, 1.0]
            ),
        ),
        controller=dict(status="tracking"),
        bev=dict(historical=[[11, 19], [14, 18]], route=[[100, 100], [200, 200]]),
        lead_pose=[10, 0, 0],
    )
    (ep / "snapshots.jsonl").write_text(
        json.dumps(dict(schema_version=2, snapshot=s)) + "\n"
    )
    r = load_episode_streaming(ep, "baseline").frames[0]
    np.testing.assert_allclose(r.breadcrumb_ego_xy, [(1, 1), (4, 2)])
    assert r.vehicle_width_m == pytest.approx(1.9)
    assert r.vehicle_length_m == 4.0
    assert r.lead_vehicle_width_m == 2.0
    assert r.lead_pose_ego[2] is None


@pytest.mark.parametrize(
    # The front camera now fills the panel. The ground point (5 m, 0.25 m)
    # projects to u=320-320*.25/(5-1)=300, v=180+320*1.6/(5-1)=308.
    # It is inside the 2 m footprint and 20 px away from its centerline.
    "view,pixel", [("front", (300, 308)), ("chase", (300, 90)), ("bev", (340, 150))]
)
def test_all_views_draw_translucent_metric_width_beyond_centerline(
    tmp_path, view, pixel
):
    from dataclasses import replace
    import skia
    from leader_following.visualization.skia_camera import (
        render_front_camera_panel,
        render_third_person_panel,
    )
    from leader_following.visualization.skia_bev import render_bev_panel
    from leader_following.visualization.skia_canvas import FontBank
    from leader_following.visualization.data_loader import CameraIntrinsics
    from leader_following.visualization.vis_config import load_vis_config

    ep = tmp_path / "baseline"
    ep.mkdir()
    (ep / "snapshots.jsonl").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "snapshot": {
                    "camera": dict(
                        frame=1, timestamp=1.0, width=640, height=360, rgb=None
                    ),
                    "observation": dict(frame=1, timestamp=1.0, follower_speed_mps=1.0),
                    "observer": dict(
                        follower_position=[0, 0, 0], leader_position=[10, 0, 0]
                    ),
                    "controller": dict(status="tracking"),
                    "bev": {},
                    "predicted_horizon_ego_xy": [[2, 0], [7, 0]],
                },
            }
        )
        + "\n"
    )
    record = replace(
        load_episode_streaming(ep, "baseline").frames[0], vehicle_width_m=2.0
    )
    cfg = load_vis_config()
    cfg = replace(
        cfg,
        bev=replace(
            cfg.bev,
            forward_range_m=10.0,
            backward_range_m=5.0,
            lateral_half_range_m=10.0,
        ),
    )
    fonts = FontBank(cfg.fonts.sans, cfg.fonts.mono)
    rgb = np.full((360, 640, 3), 120, dtype=np.uint8)

    def render(config):
        surf = skia.Surface(640, 360)
        canvas = surf.getCanvas()
        kwargs = dict(
            method="baseline", record=record, state="active", cfg=config, fonts=fonts
        )
        rect = skia.Rect.MakeWH(640, 360)
        if view == "front":
            render_front_camera_panel(
                canvas,
                rect,
                rgb=rgb,
                intrinsics=CameraIntrinsics(640, 360, 90.0, 1.6, 1.0),
                **kwargs,
            )
        elif view == "chase":
            render_third_person_panel(
                canvas,
                rect,
                rgb=rgb,
                mount=ThirdPersonCameraConfig(
                    relative_x=-5,
                    relative_z=5,
                    pitch=-45,
                    image_width=640,
                    image_height=360,
                ),
                **kwargs,
            )
        else:
            render_bev_panel(canvas, rect, **kwargs)
        return surf.makeImageSnapshot().toarray(
            colorType=skia.ColorType.kRGBA_8888_ColorType
        )

    enabled = render(cfg)
    disabled = render(replace(cfg, hide_layers=("controller-reference",)))
    x, y = pixel
    assert (
        np.max(np.abs(enabled[y, x, :3].astype(int) - disabled[y, x, :3].astype(int)))
        >= 3
    )
    # Alpha must preserve the underlying camera scene rather than replace it.
    if view != "bev":
        assert all(70 < int(v) < 170 for v in enabled[y, x, :3])
    else:
        record = replace(record, lead_xy=(5.0, 0.0), lead_pose_ego=None)
        truth_only = render(cfg)
        record = replace(record, lead_pose_ego=(5.0, 0.0, None))
        with_estimate = render(cfg)
        # Coincident estimates must remain visible on top of observer GT vehicles.
        assert np.max(np.abs(with_estimate[112:129,312:329,:3].astype(int)
                             - truth_only[112:129,312:329,:3].astype(int))) > 5
