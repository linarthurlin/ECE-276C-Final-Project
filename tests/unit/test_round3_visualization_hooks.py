"""Round identity and recorded MPC geometry remain truthful across offline outputs."""

from dataclasses import replace
import json
import math

from matplotlib.text import Text
import numpy as np
import pytest
import skia

from leader_following.visualization import plots_pub, skia_bev
from leader_following.visualization.cli import _methods
from leader_following.visualization.data_loader import load_episode_streaming
from leader_following.visualization.methods import (
    is_round3_group,
    method_label_for_manifest,
)
from leader_following.visualization.skia_canvas import FontBank
from leader_following.visualization.synchronization import (
    build_timeline_events,
    iter_synchronized_timeline,
)
from leader_following.visualization.vis_config import load_vis_config


def _episode(root, method, *, manifest=None, snapshot=None):
    path = root / method
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(manifest or {}), encoding="utf-8")
    rows = []
    for i in range(2):
        row = {
            "camera": {"frame": i, "timestamp": float(i)},
            "observation": {"frame": i, "timestamp": float(i)},
            "observer": {
                "follower_position": [10, 20, 0],
                "leader_position": [10, 30, 0],
                "follower_heading_rad": math.pi / 2,
            },
            "controller": {},
        }
        row.update(snapshot or {})
        rows.append(json.dumps({"schema_version": 2, "snapshot": row}))
    (path / "snapshots.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return load_episode_streaming(path, method)


def test_round2_classical_diagnostic_does_not_reassign_alias_b(tmp_path):
    _episode(tmp_path, "classical_rts")
    ep = _episode(tmp_path, "rtsnet_history")
    assert not is_round3_group(tmp_path)
    assert _methods(["B"], round3=is_round3_group(tmp_path)) == ("rtsnet_history",)
    assert ep.method_label == "Method B"
    assert (
        method_label_for_manifest("classical_rts", {"experiment_round": 2})
        == "Classical RTS"
    )


def test_explicit_archive_round_has_priority_over_group_display_hint():
    assert (
        method_label_for_manifest(
            "rtsnet_history", {"experiment_round": 2}, round3=True
        )
        == "Method B"
    )


def test_round3_can_be_identified_without_classical_sibling(tmp_path):
    ep = _episode(tmp_path, "rtsnet_history", manifest={"experiment_round": 3})
    assert is_round3_group(tmp_path)
    assert ep.method_label == "Method C"
    native = tmp_path / "native"
    _episode(native, "rtsnet_ltv_mpc")
    assert is_round3_group(native)


@pytest.mark.parametrize("keys", [("acceleration", "steering"), ("acceleration_mps2", "steering_rad")])
def test_mpc_planned_commands_accept_native_and_legacy_archive_keys(tmp_path, keys):
    ep = _episode(
        tmp_path,
        "rtsnet_ltv_mpc",
        snapshot={"controller": {"planned_commands": [{keys[0]: 1.25, keys[1]: -0.1}]}},
    )
    assert ep.frames[0].planned_commands == ((1.25, -0.1),)


@pytest.mark.parametrize("source", ["world", "local"])
def test_recorded_ego_plan_is_separate_from_leader_reference(tmp_path, source):
    snap = {"predicted_horizon_ego_xy": [[30, 4], [40, 5]]}
    if source == "world":
        snap["bev"] = {"ego_plan": [[12, 25], [13, 30]]}
    else:
        snap["controller"] = {
            "diagnostics": {"planned_trajectory_ego_xy": [[5, 2], [10, 3]]}
        }
    ep = _episode(tmp_path, "rtsnet_ltv_mpc", snapshot=snap)
    assert np.asarray(ep.frames[0].ego_plan_ego_xy) == pytest.approx(
        np.array([[5, 2], [10, 3]])
    )
    assert ep.frames[0].predicted_horizon_ego_xy == ((30.0, 4.0), (40.0, 5.0))


def test_default_timeline_uses_selected_methods_and_archive_event_label(tmp_path):
    ep = _episode(tmp_path, "rtsnet_ltv_mpc")
    ep = replace(
        ep,
        method_label="Method D",
        frames=tuple(replace(f, used_fallback=True) for f in ep.frames),
    )
    timeline = iter_synchronized_timeline({"rtsnet_ltv_mpc": ep})
    assert tuple(timeline[0].slots) == ("rtsnet_ltv_mpc",)
    old = replace(ep, method="rtsnet_history", method_label="Method B")
    assert "Method B Fallback" in [
        event.label for event in build_timeline_events({"rtsnet_history": old})
    ]


@pytest.mark.parametrize(
    "plot",
    ["save_publication_routes", "save_publication_states", "save_performance_summary"],
)
def test_publication_figures_include_selected_d_and_preserve_archive_label(
    tmp_path, monkeypatch, plot
):
    old = replace(
        _episode(tmp_path, "rtsnet_history"), method_label="Method B (Round 2 archive)"
    )
    new = _episode(tmp_path, "rtsnet_ltv_mpc")
    captured = []
    monkeypatch.setattr(
        plots_pub, "_save_figure", lambda figure, *args: captured.append(figure)
    )
    getattr(plots_pub, plot)(
        {"rtsnet_history": old, "rtsnet_ltv_mpc": new},
        tmp_path / "unused.png",
        load_vis_config(),
    )
    labels = {text.get_text() for text in captured[0].findobj(Text)}
    assert "Method B (Round 2 archive)" in labels
    assert "Method D" in labels


def _bev_pixels(record, cfg):
    surface = skia.Surface(400, 400)
    skia_bev.render_bev_panel(
        surface.getCanvas(),
        skia.Rect.MakeWH(400, 400),
        method="rtsnet_ltv_mpc",
        record=record,
        state="active",
        cfg=cfg,
        fonts=FontBank(cfg.fonts.sans, cfg.fonts.mono),
    )
    return surface.makeImageSnapshot().toarray(
        colorType=skia.ColorType.kRGBA_8888_ColorType
    )


def test_bev_draws_recorded_ego_plan_without_inventing_it(tmp_path):
    ep = _episode(
        tmp_path, "rtsnet_ltv_mpc", snapshot={"bev": {"ego_plan": [[12, 25], [13, 30]]}}
    )
    cfg = load_vis_config()
    actual = _bev_pixels(ep.frames[0], cfg)
    empty = _bev_pixels(replace(ep.frames[0], ego_plan_ego_xy=()), cfg)
    assert np.any(actual != empty)


def test_refined_history_uses_defined_theme_method_color(tmp_path):
    ep = _episode(tmp_path, "rtsnet_ltv_mpc")
    record = replace(ep.frames[0], refined_history_ego_xy=((5.0, 2.0),))
    assert _bev_pixels(record, load_vis_config()).shape == (400, 400, 4)
