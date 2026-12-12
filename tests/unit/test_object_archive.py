import base64
import json

import pytest

from leader_following.visualization.data_loader import (
    decode_camera_rgb,
    load_episode_streaming,
    select_episode_phase,
)


def _write_episode(
    path,
    schema_version,
    *,
    manifest_schema=None,
    target_gap=None,
    diagnostic_target=None,
    realized_gaps=None,
):
    path.mkdir()
    manifest = {"group": "object-pilot", "sensor_model_version": "virtual-mobileye-v1"}
    if manifest_schema is not None:
        manifest["schema_version"] = manifest_schema
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rgb = base64.b64encode(bytes((11, 22, 33))).decode("ascii")
    rows = []
    for frame in (10, 11):
        timestamp = 2.0 + (frame - 10) / 10
        snapshot = {
            "camera": {
                "frame": frame,
                "timestamp": timestamp,
                "width": 1,
                "height": 1,
                "rgb": {"rgb_base64": rgb},
            },
            "observation": {
                "frame": frame,
                "timestamp": timestamp,
                "follower_speed_mps": 1.5,
            },
            "measurement": {
                "capture_frame": frame,
                "measurement_timestamp": timestamp,
                "available_timestamp": timestamp,
            },
            "observer": {"follower_position": [frame, 0.0, 0.0]},
            "controller": {
                "baseline_longitudinal": (
                    {"target_gap_m": target_gap} if target_gap is not None else None
                ),
                "diagnostics": (
                    {"nominal_bumper_gap_m": diagnostic_target}
                    if diagnostic_target is not None
                    else {}
                ),
            },
        }
        if snapshot["controller"]["baseline_longitudinal"] is None:
            snapshot["controller"].pop("baseline_longitudinal")
        rows.append({"schema_version": schema_version, "snapshot": snapshot})
    (path / "snapshots.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    if realized_gaps is not None:
        (path / "evaluation.json").write_text(
            json.dumps({"bumper_gap_m": realized_gaps}), encoding="utf-8"
        )


def test_scoring_view_preserves_native_frame_and_image_offset(tmp_path):
    path = tmp_path / "phases"
    _write_episode(path, 2, manifest_schema=2)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["phase_frame_bounds"] = {"scoring": {"first_frame": 11, "last_frame": 11}}
    (path / "manifest.json").write_text(json.dumps(manifest))
    original = load_episode_streaming(path, "baseline")
    selected = select_episode_phase(original, "scoring")
    assert len(original.frames) == 2 and len(selected.frames) == 1
    assert selected.frames[0].frame == 11
    assert selected.frames[0].timestamp == 2.1
    assert selected.frames[0].elapsed_s == 0.0
    assert selected.frames[0].byte_offset == original.frames[1].byte_offset
    assert decode_camera_rgb(selected, selected.frames[0]).tolist() == [[[11, 22, 33]]]


def test_scripted_preroll_has_no_autonomous_request(tmp_path):
    import math

    path = tmp_path / "preroll"
    _write_episode(path, 2, manifest_schema=2)
    rows = [
        json.loads(line) for line in (path / "snapshots.jsonl").read_text().splitlines()
    ]
    rows[0]["snapshot"]["controller"].update(
        acceleration_request_mps2=None, steering_request_rad=None
    )
    (path / "snapshots.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    ep = load_episode_streaming(path, "baseline")
    assert math.isnan(ep.frames[0].accel_cmd_mps2)
    assert math.isnan(ep.frames[0].steer_cmd_rad)


def test_history_diagnostics_survive_without_a_commit_lag_panel(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import skia
    from leader_following.visualization import skia_telemetry
    from leader_following.visualization.vis_config import load_vis_config

    path = tmp_path / "history"
    _write_episode(path, 2, manifest_schema=2)
    rows = [
        json.loads(line) for line in (path / "snapshots.jsonl").read_text().splitlines()
    ]
    for row in rows:
        row["snapshot"]["controller"]["history_diagnostics"] = {
            "nominal_lag_s": 1.0,
            "effective_lag_s": 0.9,
            "predictor": {"status": "rtsnet"},
        }
    (path / "snapshots.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    ep = load_episode_streaming(path, "rtsnet_history")
    assert ep.frames[0].history_source == "rtsnet"
    assert ep.frames[0].effective_history_lag_s == 0.9
    texts = []
    monkeypatch.setattr(
        skia_telemetry,
        "draw_text",
        lambda canvas, text, *args, **kwargs: texts.append(text),
    )
    monkeypatch.setattr(skia_telemetry, "draw_panel_box", lambda *args, **kwargs: None)
    skia_telemetry.render_telemetry_strip(
        skia.Surface(1280, 140).getCanvas(),
        skia.Rect.MakeWH(1280, 140),
        method="rtsnet_history",
        record=ep.frames[0],
        state="active",
        cfg=load_vis_config(),
        fonts=SimpleNamespace(font=lambda *args, **kwargs: None),
    )
    assert "Ego speed" in texts and "Route offset · eval" in texts
    assert "History Source" not in texts and "Commit Lag" not in texts
    assert "Predicted Min / Slack" not in texts


@pytest.mark.parametrize("schema_version,manifest_schema", [(1, None), (2, 2)])
def test_loads_supported_object_archive_schema_and_keeps_frame_join(
    tmp_path, schema_version, manifest_schema
):
    episode_dir = tmp_path / f"schema-{schema_version}"
    _write_episode(episode_dir, schema_version, manifest_schema=manifest_schema)

    episode = load_episode_streaming(episode_dir, "baseline")

    assert [(frame.frame, frame.timestamp) for frame in episode.frames] == [
        (10, 2.0),
        (11, 2.1),
    ]
    assert episode.frames[0].ego_speed_mps == 1.5
    assert decode_camera_rgb(episode, episode.frames[0]).tolist() == [[[11, 22, 33]]]


def test_rejects_unknown_snapshot_schema(tmp_path):
    episode_dir = tmp_path / "unknown-schema"
    _write_episode(episode_dir, 3)

    with pytest.raises(ValueError, match="Unsupported snapshot schema"):
        load_episode_streaming(episode_dir, "baseline")


def test_rejects_manifest_and_snapshot_schema_mismatch(tmp_path):
    episode_dir = tmp_path / "mismatched-schema"
    _write_episode(episode_dir, 2, manifest_schema=1)

    with pytest.raises(ValueError, match="schema metadata"):
        load_episode_streaming(episode_dir, "baseline")


def test_camera_decoder_rejects_unsupported_schema_on_second_read(tmp_path):
    episode_dir = tmp_path / "decoder-schema"
    _write_episode(episode_dir, 2, manifest_schema=2)
    episode = load_episode_streaming(episode_dir, "baseline")

    snapshot_path = episode.snapshots_path
    lines = snapshot_path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace('"schema_version": 2', '"schema_version": 3')
    snapshot_path.write_text("\n".join(lines), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported snapshot schema"):
        decode_camera_rgb(episode, episode.frames[0])


def test_schema2_target_gap_falls_back_without_replacing_realized_gap(tmp_path):
    episode_dir = tmp_path / "target-fallback"
    _write_episode(
        episode_dir,
        2,
        manifest_schema=2,
        target_gap=5.0,
        realized_gaps=[7.0, 8.0],
    )

    episode = load_episode_streaming(episode_dir, "baseline")

    assert [frame.bumper_gap_m for frame in episode.frames] == [7.0, 8.0]
    assert [frame.nominal_bumper_gap_m for frame in episode.frames] == [5.0, 5.0]


def test_diagnostic_target_gap_takes_precedence_over_baseline_longitudinal(tmp_path):
    episode_dir = tmp_path / "diagnostic-target"
    _write_episode(
        episode_dir,
        2,
        manifest_schema=2,
        target_gap=5.0,
        diagnostic_target=6.0,
    )

    episode = load_episode_streaming(episode_dir, "baseline")

    assert [frame.nominal_bumper_gap_m for frame in episode.frames] == [6.0, 6.0]
