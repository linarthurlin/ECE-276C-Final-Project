import base64
import json

import cv2
import numpy as np

from leader_following.visualization.data_loader import load_episode_streaming
from leader_following.visualization.render import main, render_group_artifacts


def test_native_20hz_timeline_keeps_final_frame_despite_float_timestamp_drift():
    from types import SimpleNamespace
    from leader_following.visualization.synchronization import (
        iter_synchronized_timeline,
    )

    frames = tuple(SimpleNamespace(elapsed_s=i * 0.05 * (1 - 2e-8)) for i in range(500))
    ep = SimpleNamespace(duration_s=frames[-1].elapsed_s, frames=frames)
    timeline = iter_synchronized_timeline(
        {"baseline": ep}, dt_s=0.05, methods=("baseline",)
    )
    assert len(timeline) == 500
    assert timeline[-1].slots["baseline"].record is frames[-1]
    assert timeline[-1].slots["baseline"].state == "active"


def test_route_plot_uses_archived_observer_positions_without_accumulated_tracks(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from leader_following.visualization import plots_pub
    from leader_following.visualization.vis_config import load_vis_config
    frames = tuple(SimpleNamespace(route_world=(), lead_track_world=(), ego_track_world=(),
                                   ego_xy=(float(i),0.), lead_xy=(float(i)+5.,0.)) for i in range(3))
    ep = SimpleNamespace(frames=frames,method_subtitle='shared history')
    lines=[]
    def capture(fig, path, cfg):
        lines.extend(fig.axes[0].lines)
        return path
    monkeypatch.setattr(plots_pub,'_save_figure',capture)
    plots_pub.save_publication_routes({'baseline':ep},tmp_path/'routes.png',load_vis_config())
    assert len(lines)==2
    np.testing.assert_allclose(lines[1].get_xdata(),[0.,1.,2.])
    np.testing.assert_allclose(lines[0].get_xdata(),[5.,6.,7.])


def test_chase_projection_uses_archived_mount_and_ego_left():
    from leader_following.visualization.skia_camera import chase_mount_from_manifest
    from leader_following.visualization.transforms import project_chase_ego_points

    settings = {
        "relative_x": -5.0,
        "relative_y": 0.0,
        "relative_z": 5.0,
        "pitch": -45.0,
        "yaw": 0.0,
        "roll": 0.0,
        "fov": 90.0,
        "image_width": 200,
        "image_height": 100,
    }
    manifest = {"third_person": {"attachment": "Rigid", "settings": settings}}
    mount = chase_mount_from_manifest(manifest)
    center, points_left = project_chase_ego_points([(0, 0), (0, 1), (-30, 0)], mount)
    np.testing.assert_allclose(center, (100, 50))
    assert points_left[0] < center[0]
    assert chase_mount_from_manifest({}) is None
    assert (
        chase_mount_from_manifest(
            {"third_person": {"attachment": "SpringArm", "settings": settings}}
        )
        is None
    )


def test_offline_pair_renders_synchronized_outputs(tmp_path):
    group = tmp_path / "pair"
    rgb = base64.b64encode(bytes([60, 80, 100]) * 32 * 18).decode()
    for method in ("baseline", "rtsnet_history"):
        episode = group / method
        episode.mkdir(parents=True)
        (episode / "manifest.json").write_text(
            json.dumps({"group": "pair", "method": method})
        )
        frames = []
        for i in range(3):
            frames.append(
                json.dumps(
                    {
                        "schema_version": 1,
                        "snapshot": {
                            "camera": {
                                "frame": i,
                                "timestamp": 10 + i / 10,
                                "width": 32,
                                "height": 18,
                                "rgb": {"rgb_base64": rgb},
                            },
                            "observation": {
                                "frame": i,
                                "timestamp": 10 + i / 10,
                                "follower_speed_mps": 4.0,
                            },
                            "observer": {
                                "follower_position": [i, 0.5, 0],
                                "leader_position": [10 + i, 0, 0],
                                "leader_speed_mps": 4.0,
                                "center_distance_m": 10.0,
                            },
                            "controller": {
                                "status": "solved",
                                "lead_forecast": [[0.1, 10.4, 0, 4.0]],
                                "diagnostics": {
                                    "nominal_bumper_gap_m": (5.0, 8.0, 8.0)[i],
                                    "predicted_minimum_clearance_m": 4.9,
                                    "maximum_clearance_slack_m": 0.1,
                                    "lead_estimate_confidence": 0.9,
                                }
                                if method == "rtsnet_history"
                                else {},
                            },
                            "track": {
                                "confidence": 0.7,
                                "valid": i != 0,
                                "box": {
                                    "x_min": 10,
                                    "y_min": 5,
                                    "x_max": 18,
                                    "y_max": 12,
                                },
                            },
                            "bev": {
                                "route": [[0, 0], [30, 0]]
                                if method == "rtsnet_history"
                                else [],
                                "follower_track": [[0, 0.5], [i, 0.5]],
                            },
                        },
                    }
                )
            )
        (episode / "snapshots.jsonl").write_text("\n".join(frames), encoding="utf-8")

    proposed = load_episode_streaming(group / "rtsnet_history", "rtsnet_history")
    assert [frame.nominal_bumper_gap_m for frame in proposed.frames] == [5.0, 8.0, 8.0]
    assert proposed.frames[0].predicted_minimum_clearance_m == 4.9
    assert proposed.frames[0].maximum_clearance_slack_m == 0.1
    assert proposed.frames[0].lead_confidence == 0.9
    assert proposed.frames[0].cross_track_error_m == 0.5
    assert proposed.frames[0].detection_box_xyxy is None
    assert proposed.frames[1].detection_box_xyxy == (10.0, 5.0, 18.0, 12.0)
    legacy = load_episode_streaming(group / "baseline", "baseline").frames[0]
    assert legacy.nominal_bumper_gap_m is None
    assert legacy.lead_confidence is None
    assert legacy.cross_track_error_m is None

    # Exercise the chase camera panel with a JPEG from the existing archive convention.
    chase = group / "rtsnet_history" / "third_person"
    chase.mkdir()
    assert cv2.imwrite(str(chase / "000001.jpg"), np.full((18, 32, 3), 120, np.uint8))

    manifest = render_group_artifacts(
        group, results_root=tmp_path, artifacts={"all"}, resolution="640x360"
    )

    assert manifest["methods_present"] == ["baseline", "rtsnet_history"]
    assert manifest["methods_missing"] == []
    assert manifest["has_third_person"] == {"baseline": False, "rtsnet_history": True}
    for name in (
        "camera-comparison.mp4",
        "bev-following.mp4",
        "third-person-comparison.mp4",
    ):
        capture = cv2.VideoCapture(str(group / name))
        try:
            assert capture.isOpened()
            frames_decoded = 0
            while capture.read()[0]:
                frames_decoded += 1
            assert frames_decoded == 3
        finally:
            capture.release()
    for name in ("pub_routes.png", "pub_states.png", "dashboard-comparison.mp4"):
        assert (group / name).stat().st_size > 0

    manifests = []
    for family, appearance, canvas in (
        ("solar", "light", (245, 247, 247)),
        ("solar", "dark", (17, 18, 18)),
    ):
        output = tmp_path / f"{family}-{appearance}"
        assert (
            main(
                [
                    "--results-dir",
                    str(group),
                    "--output-dir",
                    str(output),
                    "--artifacts",
                    "keyframes",
                    "--layout",
                    "bev",
                    "--theme",
                    family,
                    "--appearance",
                    appearance,
                    "--resolution",
                    "640x360",
                    "--keyframe-time",
                    "0.1",
                ]
            )
            == 0
        )
        themed = json.loads((output / "artifact-manifest.json").read_text())
        assert themed["theme"]["family"] == family
        assert themed["theme"]["appearance"] == appearance
        assert themed["artifacts"] == ["keyframes/frame-000001.png"]
        keyframe = cv2.imread(str(output / themed["artifacts"][0]))
        assert tuple(keyframe[0, 0]) == canvas
        manifests.append(themed)

    assert all(item["keyframes"] == manifests[0]["keyframes"] for item in manifests)
    assert [item["keyframes"][0]["elapsed_s"] for item in manifests] == [0.1] * 2
    assert json.loads((group / "artifact-manifest.json").read_text()) == manifest


def test_publication_plots_use_archived_targets_and_pilot_metrics(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from leader_following.visualization import plots_pub
    from leader_following.visualization.vis_config import load_vis_config

    frames = [
        SimpleNamespace(
            elapsed_s=i * 0.1,
            bumper_gap_m=8.0,
            nominal_bumper_gap_m=target,
            lead_speed_mps=2.0,
            ego_speed_mps=2.0,
            cross_track_error_m=0.4,
            accel_cmd_mps2=0.1,
            steer_cmd_rad=0.0,
        )
        for i, target in enumerate((5.0, 8.0, 8.0))
    ]
    episode = SimpleNamespace(
        frames=frames,
        evaluation={
            "projected_gap_rmse_m": 2.42,
            "route_offset_rmse_m": 0.34,
            "minimum_projected_gap_m": 2.91,
            "computation_latency_p95_ms": 34.19,
        },
    )
    episodes = {"baseline": episode}
    cfg = load_vis_config()
    monkeypatch.setattr(plots_pub, "_save_figure", lambda figure, *_: figure)
    states = plots_pub.save_publication_states(episodes, tmp_path / "states.png", cfg)
    assert [5.0, 8.0, 8.0] in [list(line.get_ydata()) for line in states.axes[0].lines]
    summary = plots_pub.save_performance_summary(
        episodes, tmp_path / "summary.png", cfg
    )
    assert [axis.patches[0].get_height() for axis in summary.axes] == [
        2.42,
        0.34,
        2.91,
        34.19,
    ]
