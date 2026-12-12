"""Round 5 six-method composition, registry, isolation, and visualization tests."""

import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from leader_following.config import load_benchmark
from leader_following.control.following import FollowingController
from leader_following.evaluation import qualification_acceptance
from leader_following.evaluation.qualification_acceptance import build_report
from leader_following.runtime import EgoTelemetry, ObjectMeasurement, ObjectRuntimeObservation
from leader_following.sim import pair_summary, qualification
from leader_following.visualization import cli as vis_cli
from leader_following.visualization.data_loader import load_episode_streaming
from leader_following.visualization.methods import (
    ROUND5_METHODS,
    ROUND5_METHOD_LABELS,
    is_round5_group,
    method_label_for_manifest,
)
from leader_following.visualization.vis_config import load_vis_config


def _make_observation(frame: int, t: float, leader_x: float = 20.0) -> ObjectRuntimeObservation:
    ego = EgoTelemetry(
        frame=frame,
        timestamp=t,
        follower_speed_mps=5.0,
        follower_yaw_rate_rps=0.0,
        steering=0.0,
        follower_acceleration_mps2=0.0,
        yaw_rate_interval_s=0.05,
        steering_is_actual=True,
    )
    meas = ObjectMeasurement(
        measurement_timestamp=t,
        available_timestamp=t,
        track_id=1,
        relative_position_xy=(leader_x, 0.0),
        valid=True,
        capture_frame=frame,
    )
    return ObjectRuntimeObservation(ego=ego, measurement=meas)


def test_registry_and_round_aware_labels(tmp_path):
    assert ROUND5_METHODS == (
        "baseline",
        "classical_rts",
        "rtsnet_history",
        "raw_ltv_mpc",
        "classical_rts_ltv_mpc",
        "rtsnet_ltv_mpc",
    )
    assert vis_cli._methods(["A", "B", "C", "D", "E", "F"], label_scheme="round5") == ROUND5_METHODS
    assert vis_cli._methods(["A", "B", "C", "D"], label_scheme="round3") == (
        "baseline",
        "classical_rts",
        "rtsnet_history",
        "rtsnet_ltv_mpc",
    )
    assert vis_cli._methods(["A", "B"], label_scheme="round2") == ("baseline", "rtsnet_history")

    # Round 2 preservation
    assert method_label_for_manifest("rtsnet_history", {"experiment_round": 2}) == "Method B"
    assert method_label_for_manifest("classical_rts", {"experiment_round": 2}) == "Classical RTS"
    # Round 3/4 preservation
    assert method_label_for_manifest("rtsnet_history", {"experiment_round": 3}) == "Method C"
    assert method_label_for_manifest("rtsnet_ltv_mpc", {"experiment_round": 3}) == "Method D"
    # Round 5 explicit / auto
    assert method_label_for_manifest("rtsnet_ltv_mpc", {"experiment_round": 3}, label_scheme="round5") == "Method F"
    for m, expected in ROUND5_METHOD_LABELS.items():
        assert method_label_for_manifest(m, {"experiment_round": 5}) == expected

    # is_round5_group detection
    assert not is_round5_group(tmp_path)
    (tmp_path / "raw_ltv_mpc").mkdir()
    (tmp_path / "raw_ltv_mpc" / "snapshots.jsonl").write_text("", encoding="utf-8")
    assert is_round5_group(tmp_path)


def test_reconstruction_equivalence_and_shared_mpc_config():
    cfg = load_benchmark(Path("configs/benchmark.toml"))
    ctrl_raw = FollowingController(cfg, method="raw_matched")
    ctrl_d = FollowingController(cfg, method="raw_ltv_mpc")
    ctrl_rts = FollowingController(cfg, method="classical_rts")
    ctrl_e = FollowingController(cfg, method="classical_rts_ltv_mpc")

    assert type(ctrl_d.history_adapter.smoother) is type(ctrl_raw.history_adapter.smoother)
    assert ctrl_e.history_adapter.smoother is not None
    assert type(ctrl_e.history_adapter.smoother) is type(ctrl_rts.history_adapter.smoother)
    assert ctrl_raw.mpc is None
    assert ctrl_rts.mpc is None
    assert ctrl_d.mpc is not None
    assert ctrl_e.mpc is not None
    assert ctrl_d.mpc.config == ctrl_e.mpc.config

    # Feed identical observations; history points must match bit-for-bit
    for i in range(30):
        obs = _make_observation(i, i * 0.05, leader_x=18.0 + 0.25 * i)
        r_raw = ctrl_raw.observe(obs)
        r_d = ctrl_d.observe(obs)
        assert r_raw == r_d
        assert ctrl_raw._history_points() == ctrl_d._history_points()

        r_rts = ctrl_rts.observe(obs)
        r_e = ctrl_e.observe(obs)
        assert r_rts == r_e
        assert ctrl_rts._history_points() == ctrl_e._history_points()


def test_abc_zero_osqp_import():
    code = (
        "import sys; from pathlib import Path; "
        "from leader_following.config import load_benchmark; "
        "from leader_following.control.following import FollowingController; "
        "cfg = load_benchmark(Path('configs/benchmark.toml')); "
        "FollowingController(cfg, method='baseline'); "
        "FollowingController(cfg, method='classical_rts'); "
        "assert 'osqp' not in sys.modules, 'osqp imported by A/B!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_neural_checkpoint_and_gt_isolation(tmp_path):
    cfg = load_benchmark(Path("configs/benchmark.toml"))
    for method in ("raw_ltv_mpc", "classical_rts_ltv_mpc"):
        with pytest.raises(ValueError, match="Checkpoint arguments apply only"):
            qualification.run(
                Path("configs/benchmark.toml"),
                method,
                tmp_path / method,
                checkpoint=tmp_path / "fake.pt",
                checkpoint_receipt=tmp_path / "fake.json",
            )
        with pytest.raises(ValueError, match="reserved for qualified RTSNet"):
            FollowingController(cfg, method=method, history_smoother="not-allowed")

    for method in ("rtsnet_history", "rtsnet_ltv_mpc"):
        with pytest.raises(ValueError, match="no accepted checkpoint"):
            qualification.run(Path("configs/benchmark.toml"), method, tmp_path / method)

    ctrl = FollowingController(cfg, method="raw_ltv_mpc")
    with pytest.raises(TypeError, match="ObjectRuntimeObservation"):
        ctrl.observe({"ego": None})


def test_theme_colors_and_cross_round_acceptance_and_pair_summary(tmp_path, monkeypatch):
    colors = load_vis_config(Path("configs/visualization.toml")).colors
    assert colors.method_color("raw_ltv_mpc") == colors.warning
    assert colors.method_color("classical_rts_ltv_mpc") == colors.accent_strong

    digests = {}
    # Build minimal valid episodes with different parity_hash but matching config/route/preroll
    for idx, (method, parity) in enumerate(
        [("baseline", "a" * 64), ("raw_ltv_mpc", "b" * 64)]
    ):
        ep = tmp_path / method
        ep.mkdir()
        (ep / "config.toml").write_text(
            Path("configs/benchmark.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        rows = []
        for f in range(4):
            phase = "pre_roll" if f < 2 else "scoring"
            rows.append(
                json.dumps(
                    {
                        "schema_version": 2,
                        "snapshot": {
                            "frame": f,
                            "phase": phase,
                            "timestamp": f * 0.05,
                            "ego": {"x": f * 0.5, "y": 0.0, "yaw": 0.0, "speed_mps": 5.0},
                            "leader": {"x": 20.0 + f * 0.5, "y": 0.0, "yaw": 0.0, "speed_mps": 5.0},
                            "measurement": {"valid": True, "range_m": 20.0, "bearing_rad": 0.0},
                            "controller": {
                                "status": method,
                                "used_fallback": False,
                                "acceleration_request_mps2": 0.0,
                                "steering_request_rad": 0.0,
                                "solve_seconds": 0.001,
                                "history_diagnostics": {"nominal_lag_s": 1.0, "effective_lag_s": 1.0},
                            },
                            "observer": {
                                "follower_position": [f * 0.5, 0.0, 0.0],
                                "leader_position": [20.0 + f * 0.5, 0.0, 0.0],
                                "physical": {
                                    "ego": {"origin_above_road_m": 0.0},
                                    "leader": {"origin_above_road_m": 0.0},
                                    "body_clearance_m": 15.0,
                                    "bumper_gap_m": 15.0,
                                },
                            },
                            "observation": {"frame": f, "timestamp": f * 0.05},
                        },
                    }
                )
            )
        snap_bytes = ("\n".join(rows) + "\n").encode("utf-8")
        (ep / "snapshots.jsonl").write_bytes(snap_bytes)
        (ep / "observations.jsonl").write_text("", encoding="utf-8")
        (ep / "labels.jsonl").write_text("", encoding="utf-8")
        (ep / "settling.json").write_text("[]", encoding="utf-8")
        digest = sha256(snap_bytes).hexdigest()
        digests[method] = digest
        manifest = {
            "schema_version": 2,
            "method": method,
            "experiment_round": 3 if method == "baseline" else 5,
            "profile": "nominal",
            "scope": "development",
            "group": "mixed_route",
            "outcome": "horizon_reached",
            "frames": 4,
            "scoring_frames": 2,
            "expected_scoring_frames": 2,
            "fallback_frames": 0,
            "snapshots_sha256": digest,
            "parity_hash": parity,
            "configuration_hash": "c" * 64,
            "route_sha256": "d" * 64,
            "pre_roll_stream_hash": "e" * 64,
            "scoring_geometry": {"status": "PASS"},
            "server": {"exit_verified": True, "ports_released": {"rpc": True}},
            "controller_latency_ms": {"p95": 1.0},
        }
        (ep / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def fake_metrics(episode):
        return {
            "snapshots_sha256": digests[episode.name],
            "bumper_gap_m": [],
            "outcome": "horizon_reached",
            "true_leader_path_rmse_m": 0.1,
            "minimum_physical_clearance_m": 10.0,
            "computation_latency_p95_ms": 5.0,
        }

    monkeypatch.setattr(pair_summary, "pilot_metrics", fake_metrics)
    monkeypatch.setattr(qualification_acceptance, "pilot_metrics", fake_metrics)

    # pair_summary rejects without flag, passes with --allow-cross-round-policy-delta
    with pytest.raises(ValueError, match="scenarios or configuration differ"):
        pair_summary.summaries(tmp_path)
    summary = pair_summary.summaries(tmp_path, allow_cross_round_policy_delta=True)
    assert "cross_round_fairness" in summary
    assert set(summary["by_method"]) == {"baseline", "raw_ltv_mpc"}

    # qualification_acceptance cross-round bridge
    rep_strict = build_report([tmp_path / "baseline", tmp_path / "raw_ltv_mpc"])
    assert rep_strict["cross_arm"]["scenario_hash_match"]["status"] == "FAIL"
    rep_bridged = build_report(
        [tmp_path / "baseline", tmp_path / "raw_ltv_mpc"],
        allow_cross_round_policy_delta=True,
    )
    assert rep_bridged["cross_arm"]["scenario_hash_match"]["status"] == "PASS"
    assert "cross_round_fairness" in rep_bridged["cross_arm"]


def test_cross_directory_visualization_dry_run_and_verify(tmp_path, capsys):
    r4_dir = tmp_path / "round4" / "mixed_route"
    r5_dir = tmp_path / "round5" / "mixed_route"
    rgb = base64.b64encode(bytes([15, 30, 45]) * 16 * 9).decode()

    for base_dir, method, exp_round in [
        (r4_dir, "rtsnet_ltv_mpc", 3),
        (r5_dir, "raw_ltv_mpc", 5),
    ]:
        ep = base_dir / method
        ep.mkdir(parents=True)
        frames = [
            json.dumps(
                {
                    "schema_version": 2,
                    "snapshot": {
                        "camera": {
                            "frame": i,
                            "timestamp": 5.0 + i * 0.05,
                            "width": 16,
                            "height": 9,
                            "rgb": {"rgb_base64": rgb},
                        },
                        "observation": {"frame": i, "timestamp": 5.0 + i * 0.05},
                        "observer": {
                            "follower_position": [i, 0, 0],
                            "leader_position": [10 + i, 0, 0],
                        },
                        "controller": {
                            "history_diagnostics": {"nominal_lag_s": 1.0, "effective_lag_s": 1.0}
                        },
                    },
                }
            )
            for i in range(4)
        ]
        snap_bytes = ("\n".join(frames) + "\n").encode("utf-8")
        (ep / "snapshots.jsonl").write_bytes(snap_bytes)
        (ep / "manifest.json").write_text(
            json.dumps(
                {
                    "method": method,
                    "schema_version": 2,
                    "experiment_round": exp_round,
                    "group": "mixed_route",
                    "sensor_model_version": "test",
                    "snapshots_sha256": sha256(snap_bytes).hexdigest(),
                    "phase_frame_bounds": {"scoring": {"first_frame": 1, "last_frame": 3}},
                }
            ),
            encoding="utf-8",
        )

    # Load Round 4 Method F with label_scheme="round5" -> "Method F"
    ep_f = load_episode_streaming(r4_dir / "rtsnet_ltv_mpc", "rtsnet_ltv_mpc", label_scheme="round5")
    assert ep_f.method_label == "Method F"
    ep_d = load_episode_streaming(r5_dir / "raw_ltv_mpc", "raw_ltv_mpc", label_scheme="round5")
    assert ep_d.method_label == "Method D"
    assert ep_d.frames[0].history_source == "raw"

    # Cross-directory render --dry-run
    status = vis_cli.main(
        [
            "render",
            "--results-dir",
            str(r5_dir.parent),
            "--methods",
            "D",
            "F",
            "--label-scheme",
            "round5",
            "--method-dir",
            f"F={r4_dir / 'rtsnet_ltv_mpc'}",
            "--dry-run",
            "--json",
        ]
    )
    assert status == 0
    payload = json.loads(capsys.readouterr().out)
    spec = payload["groups"][0]["spec"]
    assert spec["methods"] == ["raw_ltv_mpc", "rtsnet_ltv_mpc"]
    assert spec["source"]["raw_ltv_mpc"]["method_label"] == "Method D"
    assert spec["source"]["rtsnet_ltv_mpc"]["method_label"] == "Method F"
