"""Round 1 bindings must preserve recorded control geometry and unavailable data."""

import json
import math

import pytest

from leader_following.visualization.data_loader import load_episode_streaming
from leader_following.visualization.trajectory_ribbon import reference_trajectory


def _episode(tmp_path, snapshot):
    snapshot = {
        "camera": {"frame": 1, "timestamp": 1.0},
        "observation": {"frame": 1, "timestamp": 1.0},
        **snapshot,
    }
    (tmp_path / "snapshots.jsonl").write_text(
        json.dumps({"schema_version": 2, "snapshot": snapshot}) + "\n"
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"schema_version": 2, "sensor_model_version": "object"})
    )
    return load_episode_streaming(tmp_path, "rtsnet_history").frames[0]


def test_control_polynomial_uses_estimated_pose_and_normalized_parameter(tmp_path):
    record = _episode(
        tmp_path,
        {
            "control_reference": {
                "schema_version": 1,
                "coordinate_frame": "ego_odometry_forward_left",
                "polynomial_basis": "ascending_power",
                "parameterization": "u=(station-start)/(parameter_stop-start)",
                "capture_frame": 1,
                "capture_timestamp_s": 1.0,
                "ego_pose": [10, 20, math.pi / 2],
                "segments": [
                    {
                        "start": 2,
                        "stop": 4,
                        "parameter_stop": 6,
                        "coefficients": [[10, 20], [0, 8], [0, 4], [0, 0]],
                    }
                ],
                "association": {"point_xy_m": [10, 21]},
                "preview": {"point_xy_m": [10, 23]},
                "reduced_history_xy_m": [[10, 20], [10, 25]],
                "committed_this_update": [{"position_xy_m": [10, 21]}],
            },
            "observer": {"follower_position": [999, 999, 0]},
        },
    )
    points, label = reference_trajectory(record)
    assert label == "CONTROL REF"
    assert points[0] == pytest.approx((0, 0))
    assert points[-1] == pytest.approx((5, 0))
    assert record.association_ego_xy == pytest.approx((1, 0))
    assert record.lookahead_ego_xy == pytest.approx((3, 0))
    assert record.committed_history_ego_xy[0] == pytest.approx((1, 0))
    assert record.mutable_history_ego_xy is None
    assert record.refined_history_ego_xy is None


def test_telemetry_binds_applied_control_and_never_invents_coverage(tmp_path):
    record = _episode(
        tmp_path,
        {
            "estimated_leader_speed_mps": 4.2,
            "controller": {
                "total_seconds": 0.012,
                "applied": {"throttle": 0.3, "brake": 0.0, "steer": -0.2},
                "baseline_longitudinal": {"target_gap_m": 8, "gap_m": 9},
                "history_diagnostics": {
                    "nominal_lag_s": 1,
                    "effective_lag_s": 0.8,
                    "predictor": {"reason": "deadline", "status": "fallback"},
                },
            },
        },
    )
    assert record.estimated_leader_speed_mps == 4.2
    assert record.applied_steer == -0.2
    assert record.applied_throttle == 0.3
    assert record.applied_brake == 0
    assert record.fallback_reason == "deadline"
    assert record.controller_neural_coverage is None
    assert record.effective_history_lag_s == 0.8


def test_legacy_history_is_not_labelled_control_spline(tmp_path):
    record = _episode(tmp_path, {"breadcrumb_ego_xy": [[0, 0], [1, 1]]})
    assert reference_trajectory(record) == (((0.0, 0.0), (1.0, 1.0)), "HISTORY REF")
    assert record.applied_steer is None


def test_zero_scoring_keeps_labelled_acquisition_context(tmp_path):
    from leader_following.visualization.data_loader import select_episode_phase
    from leader_following.visualization.skia_telemetry import tracking_badge
    from leader_following.visualization.vis_config import load_vis_config

    _episode(tmp_path, {})
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(
        scoring_frames=0, outcome="acquisition_failure", phase_frame_bounds={}
    )
    path.write_text(json.dumps(manifest))
    episode = select_episode_phase(
        load_episode_streaming(tmp_path, "rtsnet_history"), "scoring"
    )
    assert episode.manifest["render_phase"] == "scoring_not_started"
    assert episode.frames[0].controller_status == "scoring_not_started"
    assert (
        tracking_badge(episode.frames[0], "not_started", load_vis_config())[0]
        == "SCORING NOT STARTED"
    )


def test_zero_scoring_context_preserves_capture_and_not_scoring_coverage(tmp_path):
    from leader_following.visualization.cli import _prepare, parser

    episode = tmp_path / "baseline"
    episode.mkdir()
    _episode(episode, {"phase": "pre_roll"})
    path = episode / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(scoring_frames=0, expected_scoring_frames=500)
    path.write_text(json.dumps(manifest))
    args = parser().parse_args(
        [
            "inspect",
            "--results-dir",
            str(tmp_path),
            "--methods",
            "A",
            "--phase",
            "scoring",
        ]
    )
    _, inputs, spec, _ = _prepare(args, tmp_path)
    slot = inputs.timeline[0].slots["baseline"]
    assert slot.state == "not_started"
    assert slot.record.frame == 1 and slot.record.timestamp == 1.0
    assert slot.record.source_phase == "pre_roll"
    assert spec["capabilities"]["baseline"]["scoring_frames"] == 0
    assert spec["capabilities"]["baseline"]["expected_scoring_frames"] == 500
    assert spec["capabilities"]["baseline"]["context_only"] is True


def test_new_telemetry_keeps_missing_values_and_applied_units_explicit(tmp_path):
    from leader_following.visualization.skia_telemetry import round1_telemetry_lines

    record = _episode(tmp_path, {"controller": {"applied": {"steer": 0.2}}})
    text = " ".join(
        line for column in round1_telemetry_lines(record) for line in column
    )
    assert "Applied steer (norm) +0.200" in text
    assert "Neural coverage" in text and "unavailable" in text
    assert "True path error · unavailable" in text
    assert "Collision status · unavailable" in text


def test_recorded_sensor_profile_is_separate_from_camera_intrinsics(tmp_path):
    _episode(tmp_path, {})
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["sensor_profile"] = {
        "fov_degrees": 90,
        "sensor_x_m": 1.5,
        "sensor_y_m": -0.2,
        "sensor_yaw_rad": 0.1,
    }
    path.write_text(json.dumps(manifest))
    record = load_episode_streaming(tmp_path, "rtsnet_history").frames[0]
    assert record.object_fov_degrees == 90
    assert record.object_sensor_xy == (1.5, -0.2)
    assert record.object_sensor_yaw_rad == 0.1


@pytest.mark.parametrize("method", ["baseline", "classical_rts"])
def test_actual_archiver_and_renderer_share_polynomial_without_refit(
    tmp_path, monkeypatch, method
):
    from pathlib import Path
    from leader_following.config import load_benchmark
    from leader_following.control.baseline import SplineSegment
    from leader_following.control.following import FollowingController
    from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
    from leader_following.sensors.virtual_mobileye import ObjectMeasurement
    from leader_following.sim.qualification import _archive_control_reference

    controller = FollowingController(
        load_benchmark(Path("configs/benchmark.toml")), method
    )
    controller.baseline.capture_reference = True
    for frame in range(180):
        time = frame * 0.05
        result = controller.step(
            ObjectRuntimeObservation(
                EgoTelemetry(frame, time, 2.0, 0.02, 0.0, yaw_rate_interval_s=0.05, steering_is_actual=True),
                ObjectMeasurement(
                    time, time, 1, (13.0, 0.0), True, capture_frame=frame
                ),
            )
        )
    assert not result.used_fallback
    trace = controller.baseline.last_reference
    monkeypatch.setattr(
        SplineSegment, "fit", lambda *a, **k: pytest.fail("renderer refit")
    )
    reference = json.loads(json.dumps(_archive_control_reference(controller, result)))
    record = _episode(
        tmp_path,
        {
            "camera": {"frame": frame, "timestamp": time},
            "observation": {"frame": frame, "timestamp": time},
            "control_reference": reference,
        },
    )
    points, label = reference_trajectory(record)
    assert label == "CONTROL REF"
    assert len(points) == 33 * len(trace.segments)
    ex, ey, yaw = reference["ego_pose"]
    endpoint = trace.segments[-1].sample(trace.segments[-1].stop)
    dx, dy = endpoint[0] - ex, endpoint[1] - ey
    assert points[-1] == pytest.approx(
        (
            math.cos(yaw) * dx + math.sin(yaw) * dy,
            -math.sin(yaw) * dx + math.cos(yaw) * dy,
        )
    )
