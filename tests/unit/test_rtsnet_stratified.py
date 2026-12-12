"""Matched historical support and physically defined offline strata."""

import numpy as np
import pytest

from leader_following.evaluation.rtsnet_stratified import (
    summarize_comparison,
    physical_strata,
    validate_candidate,
)


def test_common_support_excludes_missing_uninitialized_and_absent_classical():
    labels = np.zeros((5, 2))
    predictions = {
        "raw": np.array([[3, 4], [0, 2], [100, 100], [100, 100], [100, 100]]),
        "classical_rts": np.ones((5, 2)),
        "rtsnet": np.zeros((5, 2)),
    }
    result = summarize_comparison(
        labels,
        predictions,
        observed=[True, True, False, True, True],
        initialized=[True, True, True, False, True],
        classical_available=[True, True, True, True, False],
        strata={"physical_source": ["a", "b", "a", "a", "b"]},
        leader_heading_rad=[0, np.pi / 2, 0, 0, 0],
    )
    assert result["overall"]["counts"] == {
        "rows": 5,
        "common_observed_support": 2,
        "excluded": 3,
        "missing_observation": 1,
        "observed_uninitialized": 1,
        "observed_initialized_without_classical": 1,
    }
    raw = result["overall"]["methods"]["raw"]
    assert raw["position_rmse_m"] == pytest.approx(np.sqrt(14.5))
    assert raw["position_mae_m"] == pytest.approx(3.5)
    assert raw["p95_error_m"] == pytest.approx(4.85)
    assert raw["max_error_m"] == 5
    assert raw["longitudinal_rmse_m"] == pytest.approx(np.sqrt(6.5))
    assert raw["lateral_rmse_m"] == pytest.approx(np.sqrt(8))
    assert (
        result["strata"]["physical_source"]["b"]["counts"]["common_observed_support"]
        == 1
    )
    assert result["overall"]["methods"]["rtsnet"]["position_rmse_m"] == 0


def test_empty_stratum_is_reported_without_fabricating_zero_error():
    result = summarize_comparison(
        np.zeros((2, 2)),
        {key: np.zeros((2, 2)) for key in ("raw", "classical_rts", "rtsnet")},
        observed=[True, False],
        initialized=[True, True],
        classical_available=[True, True],
        strata={"geometry": ["straight", "s_curve"]},
    )
    empty = result["strata"]["geometry"]["s_curve"]
    assert empty["counts"]["common_observed_support"] == 0
    assert empty["methods"]["raw"]["position_rmse_m"] is None
    assert result["overall"]["methods"]["raw"]["heading_support_count"] == 0
    assert result["overall"]["methods"]["raw"]["lateral_rmse_m"] is None


def test_nonfinite_common_prediction_fails_instead_of_changing_support():
    predictions = {key: np.zeros((1, 2)) for key in ("raw", "classical_rts", "rtsnet")}
    predictions["rtsnet"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        summarize_comparison(
            np.zeros((1, 2)),
            predictions,
            observed=[True],
            initialized=[True],
            classical_available=[True],
            strata={},
        )


def test_physical_strata_use_recorded_geometry_behavior_and_actual_speed():
    source = {
        "quality": {"scoring_geometry": {"class": "gentle_curve"}},
        "collection_settings": {"leader_speed_profile": "stop_go"},
    }
    result = physical_strata(source, [0, 4.999, 5, 14.999, 15, np.nan])
    assert result["speed"] == [
        "low_0_to_5_mps",
        "low_0_to_5_mps",
        "medium_5_to_15_mps",
        "medium_5_to_15_mps",
        "high_15_plus_mps",
        "unknown",
    ]
    assert result["geometry"] == ["gentle_curve"] * 6
    assert result["driving_behavior"] == ["stop_go"] * 6


def test_candidate_rejects_holdout_before_opening_manifest(tmp_path):
    import json

    candidate = tmp_path / "receipt.json"
    candidate.write_text(
        json.dumps({"manifests": [{"split": "test", "path": "must-not-open"}]})
    )
    with pytest.raises(ValueError, match="train/validation"):
        validate_candidate(
            candidate, tmp_path / "acceptance.json", tmp_path / "config.toml"
        )


def test_episode_evaluation_scores_full_historical_output_and_tail(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace
    import torch
    from leader_following.config import file_digest
    from leader_following.evaluation import rtsnet_stratified as module

    source = tmp_path / "manifest.json"
    source.write_text(
        json.dumps(
            {
                "quality": {"scoring_geometry": {"class": "s_curve"}},
                "collection_settings": {"leader_speed_profile": "braking"},
            }
        )
    )
    times = torch.tensor([0, 0.4, 1.1, 1.5], dtype=torch.float64)
    observed = torch.tensor([True, False, True, True])
    segments = ((0, "leader", 0),) * 2 + ((0, "leader", 1),) * 2
    episode = SimpleNamespace(
        timestamps_s=times,
        observations_xy=torch.zeros(4, 2),
        labels_xy=torch.zeros(4, 2),
        observation_mask=observed,
        segments=segments,
        object_episode=object(),
        split="validation",
        metadata={
            "source_trajectory_sha256": "source-a",
            "trajectory_family": "family-a",
            "physical_source_manifest": str(source),
            "physical_source_manifest_sha256": file_digest(source),
        },
    )

    class HistoricalModel:
        def eval(self):
            return self

        def forward_sequence(self, observations, timestamps, **kwargs):
            assert len(observations) == 4
            assert torch.equal(timestamps, times)
            assert kwargs["segments"] == segments
            assert kwargs["lag_seconds"] == 1
            assert kwargs["max_samples"] == 256
            return SimpleNamespace(
                # Deliberately different historical/current values detect use
                # of filtered states or accidentally keeping just the last row.
                smoothed=torch.tensor(
                    [[1.0, 0, 0, 0], [99.0, 0, 0, 0], [2.0, 0, 0, 0], [3.0, 0, 0, 0]]
                ),
                filtered=torch.zeros(4, 4),
                state_mask=torch.ones(4, dtype=torch.bool),
                observation_mask=observed,
            )

    monkeypatch.setattr(
        module,
        "_classical_positions",
        lambda *a, **k: {float(time): (0.0, 0.0, 0.0, 0.0) for time in times},
    )
    monkeypatch.setattr(module, "_physical_axes", lambda *a: (np.ones(4), np.zeros(4)))
    report = module.evaluate_episodes(
        HistoricalModel(),
        (episode,),
        {
            "history": {"lag_seconds": 1, "max_samples": 256},
            "estimation": {},
        },
    )
    assert report["overall"]["counts"]["rows"] == 4
    assert report["overall"]["counts"]["common_observed_support"] == 3
    assert report["overall"]["methods"]["rtsnet"]["position_rmse_m"] == pytest.approx(
        np.sqrt(14 / 3)
    )
    assert report["overall"]["methods"]["rtsnet"]["max_error_m"] == 3
    assert report["physical_source_count"] == 1
    assert report["final_test_read"] is False


def test_candidate_rejects_changed_source_without_provenance_exemption(tmp_path):
    import json
    from pathlib import Path
    from leader_following.config import file_digest

    config = Path(__file__).resolve().parents[2] / "configs" / "benchmark.toml"
    checkpoint = tmp_path / "rtsnet.pt"
    checkpoint.write_bytes(b"fixture-only")
    source = tmp_path / "source.py"
    source.write_text("original")
    source_digest = file_digest(source)
    source.write_text("instrumented-but-not-the-frozen-source")
    candidate = tmp_path / "receipt.json"
    candidate.write_text(
        json.dumps(
            {
                "architecture": "RTSNet-1-cv-xy-v1",
                "config_sha256": file_digest(config),
                "checkpoint": {
                    "path": checkpoint.name,
                    "sha256": file_digest(checkpoint),
                },
                "source_code_sha256": {str(source): source_digest},
                "manifests": [{"split": "validation", "path": "must-not-open"}],
            }
        )
    )
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text(
        json.dumps(
            {
                "status": "PASS",
                "training_receipt_sha256": file_digest(candidate),
                "checks": {
                    key: "PASS"
                    for key in (
                        "fidelity",
                        "provenance",
                        "validation",
                        "runtime_latency",
                    )
                },
                "training_config_sha256": file_digest(config),
                "checkpoint_sha256": file_digest(checkpoint),
            }
        )
    )
    with pytest.raises(ValueError, match="Training source changed"):
        validate_candidate(candidate, acceptance, config)


def test_physical_axes_use_actual_irregular_world_positions_and_same_ego_anchor(
    monkeypatch,
):
    from types import SimpleNamespace
    from leader_following.evaluation import rtsnet_stratified as module

    class Estimator:
        def __init__(self, _config):
            pass

        def update(self, _observation):
            return SimpleNamespace(ego_odometry=(0, 0, np.pi / 2))

    monkeypatch.setattr(module, "ObjectStateEstimator", Estimator)
    labels = tuple(
        SimpleNamespace(
            frame_id="carla_world_xy_left",
            measurement_timestamp=time,
            leader_actor_origin_xyyaw=(time, 0, np.pi / 4),
            ego_actor_origin_xyyaw=(0, 0, np.pi / 4),
        )
        for time in (0, 0.5, 2)
    )
    episode = SimpleNamespace(
        object_episode=SimpleNamespace(labels=labels, observations=(0, 1, 2))
    )
    speed, heading = module._physical_axes(episode, {})
    assert speed == pytest.approx([1, 1, 1])
    assert heading == pytest.approx([np.pi / 2] * 3)
    labels[0].frame_id = "capture_estimated_ego_odometry_xy_left"
    speed, heading = module._physical_axes(episode, {})
    assert np.isnan(speed).all()
    assert np.isnan(heading).all()
