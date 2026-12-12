"""Presentation uses recorded controls, honest metric names and quiet metadata."""

import json
from dataclasses import replace

import skia

from leader_following.visualization import skia_dashboard, skia_telemetry
from leader_following.visualization.data_loader import load_episode_streaming
from leader_following.visualization.skia_canvas import FontBank
from leader_following.visualization.synchronization import SyncedSlot
from leader_following.visualization.vis_config import load_vis_config


def _episode(tmp_path):
    (tmp_path / "snapshots.jsonl").write_text(json.dumps({"schema_version": 2, "snapshot": {
        "camera": {"frame": 1, "timestamp": 1.0},
        "observation": {"frame": 1, "timestamp": 1.0, "follower_speed_mps": 2.0},
        "controller": {"status": "tracking", "total_seconds": 0.055,
                       "deadline_missed": True,
                       "applied": {"steer": -0.2, "throttle": 0.3, "brake": 0.0}},
    }}) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": 2,
        "sensor_model_version": "object", "round_label": "internal-round",
        "system_version": "system-secret", "checkpoint_sha256": "weight-secret",
        "sensor_profile": {"fov_degrees": 90}}))
    (tmp_path / "config.toml").write_text(
        "[limits]\nspeed_max_mps=10.0\n[controller]\ndeadline_seconds=0.04\n")
    return load_episode_streaming(tmp_path, "baseline")


def _capture(monkeypatch, module):
    labels = []
    original = module.draw_text
    def draw(canvas, label, *args, **kwargs):
        labels.append(label)
        return original(canvas, label, *args, **kwargs)
    monkeypatch.setattr(module, "draw_text", draw)
    return labels


def test_presentation_header_omits_reproducibility_ids(monkeypatch, tmp_path):
    ep = replace(_episode(tmp_path), seed=276, group="Straight", map_name="Town03")
    cfg = load_vis_config()
    fonts = FontBank(cfg.fonts.sans, cfg.fonts.mono)
    labels = _capture(monkeypatch, skia_dashboard)
    canvas = skia.Surface(2560, 1440).getCanvas()
    skia_dashboard._draw_top_header(canvas, episodes={ep.method: ep}, elapsed_s=1,
        max_duration_s=25, title="Vehicle Following Dashboard", cfg=cfg, fonts=fonts)
    skia_dashboard._draw_method_badge(canvas, 740, 100,
        method=ep.method, slot=SyncedSlot(ep.method, "active", ep, ep.frames[0]),
        cfg=cfg, fonts=fonts)
    text = " ".join(labels)
    assert "Vehicle Following Dashboard" in text
    assert "Method A" in text
    assert all(token not in text for token in ("276", "internal-round", "system-secret", "weight-secret", "Checkpoint", "Nestlinger", "Simulation replay", "TRACKING"))


def test_graphical_telemetry_preserves_applied_units_and_deadline(monkeypatch, tmp_path):
    ep = _episode(tmp_path)
    cfg = load_vis_config()
    labels = _capture(monkeypatch, skia_telemetry)
    surface = skia.Surface(1236, 200)
    skia_telemetry.render_telemetry_strip(surface.getCanvas(), skia.Rect.MakeWH(1236, 200),
        method=ep.method, episode=ep, record=ep.frames[0], state="active", cfg=cfg,
        fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono))
    text = " ".join(labels)
    assert "Vehicle Speed" in labels and "2.0" in text
    assert "THROTTLE" in labels and "30%" in text
    assert "BRAKE" in labels and "0%" in text
    assert "Steering Angle" in labels and "Following Gap" in labels
    assert all(token not in text for token in ("Neural coverage", "Lag nominal", "State ·", "True path error", "Preview error", "Steering · norm", "DEADLINE MISS", "LATENCY"))


def test_missing_pedals_are_not_rendered_as_zero(monkeypatch, tmp_path):
    ep = _episode(tmp_path)
    record = replace(ep.frames[0], applied_throttle=None, applied_brake=None)
    cfg = load_vis_config()
    labels = _capture(monkeypatch, skia_telemetry)
    skia_telemetry.render_telemetry_strip(skia.Surface(1236, 200).getCanvas(),
        skia.Rect.MakeWH(1236, 200), method=ep.method, episode=ep, record=record,
        state="active", cfg=cfg, fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono))
    assert "THROTTLE" in labels and "BRAKE" in labels and "—" in labels
    assert "0%" not in labels


def test_missing_leader_path_error_is_not_replaced_with_route_offset(monkeypatch, tmp_path):
    ep = _episode(tmp_path)
    ep = replace(ep, frames=(replace(ep.frames[0], cross_track_error_m=3.5),))
    cfg = load_vis_config()
    labels = _capture(monkeypatch, skia_telemetry)
    skia_telemetry.render_comparative_plots(skia.Surface(2496, 160).getCanvas(),
        skia.Rect.MakeWH(2496, 160), episodes={ep.method: ep}, elapsed_s=0,
        max_duration_s=1, cfg=cfg, fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono))
    assert "Leader path tracking error [m]" in labels
    assert "Not recorded" in labels
    assert not any("Route offset" in label for label in labels)
    assert skia_telemetry.PLOT_METRICS["leader-path-error"].value(ep.frames[0]) is None
    assert skia_telemetry.PLOT_METRICS["route-offset"].value(ep.frames[0]) == 3.5
