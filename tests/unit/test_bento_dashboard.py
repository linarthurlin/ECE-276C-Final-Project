import json
from dataclasses import replace

import numpy as np
import skia

from leader_following.visualization import skia_telemetry
from leader_following.visualization.data_loader import load_episode_streaming
from leader_following.visualization.skia_canvas import FontBank
from leader_following.visualization.skia_dashboard import render_comparison_dashboard
from leader_following.visualization.synchronization import SyncedFrame, SyncedSlot
from leader_following.visualization.themes import ThemeRegistry
from leader_following.visualization.vis_config import load_vis_config


def _episode(tmp_path, method, *, has_chase=True):
    archive = tmp_path / method
    archive.mkdir()
    rows = [
        json.dumps(
            {
                "schema_version": 1,
                "snapshot": {
                    "camera": {"frame": i, "timestamp": i},
                    "observation": {
                        "frame": i,
                        "timestamp": i,
                        "follower_speed_mps": 2.0,
                    },
                    "controller": {
                        "status": "solved",
                        "total_seconds": 0.108,
                        "steering_request_rad": 0.012,
                        "acceleration_request_mps2": -0.35,
                    },
                },
            }
        )
        for i in range(5)
    ]
    (archive / "snapshots.jsonl").write_text("\n".join(rows), encoding="utf-8")
    return replace(load_episode_streaming(archive, method), has_third_person=has_chase)


def _rgb(color):
    return np.full((36, 64, 3), color, dtype=np.uint8)


def _raster(surface):
    return surface.makeImageSnapshot().toarray(
        colorType=skia.ColorType.kRGBA_8888_ColorType
    )


def _render(episodes, *, chase_for_frame=True, state="active"):
    cfg = load_vis_config()
    surface = skia.Surface(2560, 1440)
    methods = list(episodes)
    slots = {
        method: SyncedSlot(method, state, episode, episode.frames[1])
        for method, episode in episodes.items()
    }
    render_comparison_dashboard(
        surface,
        synced=SyncedFrame(1, 1.0, slots),
        episodes=episodes,
        front_rgbs=dict(zip(methods, (_rgb((180, 32, 64)), _rgb((32, 180, 64))))),
        third_person_rgbs={method: _rgb((32, 64, 180)) for method in methods}
        if chase_for_frame
        else {},
        events=(),
        max_duration_s=4.0,
        cfg=cfg,
        fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono),
    )
    return _raster(surface)


def test_bento_renders_equal_camera_stacks_in_requested_method_order(tmp_path):
    episodes = {
        method: _episode(tmp_path, method) for method in ("rtsnet_history", "baseline")
    }

    pixels = _render(episodes)

    assert tuple(pixels[330, 370, :3]) == (180, 32, 64)
    assert tuple(pixels[330, 370 + 1260, :3]) == (32, 180, 64)
    assert tuple(pixels[800, 370, :3]) == (32, 64, 180)
    assert tuple(pixels[800, 370 + 1260, :3]) == (32, 64, 180)
    # The middle gutter and outer bottom margin remain open background.
    for y in (205, 615, 900):
        assert tuple(pixels[y, 1280, :3]) == (247, 247, 245)
    assert tuple(pixels[1418, 1000, :3]) == (247, 247, 245)


def test_chase_fallback_uses_episode_availability_in_both_columns(tmp_path):
    episodes = {
        "baseline": _episode(tmp_path, "baseline", has_chase=False),
        "rtsnet_history": _episode(tmp_path, "rtsnet_history"),
    }
    missing = _render(episodes)
    for x, color in ((370, (180, 32, 64)), (1630, (32, 180, 64))):
        assert tuple(missing[520, x, :3]) == color
        assert tuple(missing[780, x, :3]) == color
    episodes["baseline"] = replace(episodes["baseline"], has_third_person=True)

    dropped_frame = _render(episodes, chase_for_frame=False)

    for x in (370, 1630):
        assert tuple(dropped_frame[800, x, :3]) == (239, 239, 237)


def test_rtsnet_uses_method_b_color_across_four_presets():
    registry = ThemeRegistry()
    for family, appearance, color in (
        ("solar", "light", "#E05A1B"),
        ("solar", "dark", "#FF944D"),
    ):
        colors = registry.resolve(family, appearance).colors
        assert colors.method_color("rtsnet_history") == color
        assert colors.method_color("proposed_method") == color
        assert colors.method_color("baseline") == colors.baseline


def test_telemetry_marks_observer_units_and_only_recorded_deadline_miss(
    tmp_path, monkeypatch
):
    episode = _episode(tmp_path, "baseline")
    record = replace(episode.frames[0], cross_track_error_m=-0.4, deadline_missed=True)
    cfg = load_vis_config()
    surface = skia.Surface(1236, 128)
    text = []
    draw_text = skia_telemetry.draw_text

    def record_text(canvas, label, *args, **kwargs):
        text.append(label)
        draw_text(canvas, label, *args, **kwargs)

    monkeypatch.setattr(skia_telemetry, "draw_text", record_text)
    skia_telemetry.render_telemetry_strip(
        surface.getCanvas(),
        skia.Rect.MakeWH(1236, 128),
        method=episode.method,
        record=record,
        state="active",
        cfg=cfg,
        fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono),
    )

    assert {"Ego speed", "Route offset · eval", "Body clearance · eval", "N/A"} <= set(
        text
    )
    assert any("108.0 ms" in item and "deadline missed" in item for item in text)
    assert all("Slow" not in item and "Commit Lag" not in item for item in text)


def test_comparative_plot_preserves_one_sample_gap_and_stops_at_playhead(tmp_path):
    episode = _episode(tmp_path, "baseline")
    episode = replace(
        episode,
        frames=tuple(
            replace(frame, cross_track_error_m=offset)
            for frame, offset in zip(episode.frames, (1.0, None, 1.0, 1.0, 8.0))
        ),
    )
    # Exercise missing samples and the cursor independently of presentation defaults.
    cfg = replace(load_vis_config(), plot_metrics=("ego-speed", "route-offset", "steering-command"))
    surface = skia.Surface(2496, 160)
    skia_telemetry.render_comparative_plots(
        surface.getCanvas(),
        skia.Rect.MakeWH(2496, 160),
        episodes={episode.method: episode},
        elapsed_s=3.0,
        max_duration_s=4.0,
        cfg=cfg,
        fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono),
    )

    route_plot = _raster(surface)[40:137, 900:1635, :3]
    is_curve = np.all(route_plot == (92, 107, 127), axis=2)
    assert not np.any(is_curve[:, 145:220])  # A missing sample between 0 s and 2 s.
    assert np.any(is_curve[:, 430:490])  # A visible segment between 2 s and 3 s.
    assert not np.any(is_curve[:, -85:])  # Archived 4 s value is ahead of the cursor.


def test_quad_dashboard_hides_telemetry_and_plots_and_draws_bev_hud(tmp_path, monkeypatch):
    from leader_following.visualization import skia_dashboard, skia_telemetry

    episodes = {
        method: _episode(tmp_path, method)
        for method in ("baseline", "classical_rts", "rtsnet_history", "rtsnet_ltv_mpc")
    }
    episodes["classical_rts"] = replace(
        episodes["classical_rts"],
        frames=tuple(replace(f, ego_speed_mps=float("nan"), steer_cmd_rad=None) for f in episodes["classical_rts"].frames),
    )
    cfg = load_vis_config()
    surface = skia.Surface(2560, 1440)
    slots = {
        method: SyncedSlot(method, "active", ep, ep.frames[1])
        for method, ep in episodes.items()
    }
    monkeypatch.setattr(
        skia_dashboard, "render_telemetry_strip",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("telemetry must be hidden in quad mode")),
    )
    monkeypatch.setattr(
        skia_dashboard, "render_comparative_plots",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("plots must be hidden in quad mode")),
    )
    bev_texts = []
    orig_draw_text = skia_telemetry.draw_text

    def capture_bev(canvas, label, *args, **kwargs):
        bev_texts.append(label)
        return orig_draw_text(canvas, label, *args, **kwargs)

    monkeypatch.setattr(skia_telemetry, "draw_text", capture_bev)
    skia_dashboard.render_quad_dashboard(
        surface,
        synced=SyncedFrame(1, 1.0, slots),
        episodes=episodes,
        front_rgbs={m: _rgb((80, 90, 100)) for m in episodes},
        third_person_rgbs={m: _rgb((40, 60, 80)) for m in episodes},
        events=(),
        max_duration_s=4.0,
        cfg=cfg,
        fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono),
    )
    assert "Vehicle Speed" in bev_texts and "Steering Angle" in bev_texts
    assert "2.0" in bev_texts
    assert "N/A" in bev_texts
