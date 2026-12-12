"""Analytic fixtures for offline transfer diagnostic geometry and isolation."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leader_following.config import load_benchmark
from leader_following.control.baseline import SplineSegment
from leader_following.estimation.history_smoothing import HistoryEstimate
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement

SPEC = importlib.util.spec_from_file_location(
    "diagnose_transfer",
    Path(__file__).resolve().parents[2] / "scripts" / "diagnose_refinement_transfer.py",
)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def test_analytic_line_and_circle_truth_curvature():
    t = np.linspace(0, 4, 41)
    line = tool.truth_geometry(t, np.column_stack((2 * t, 0 * t)))
    assert all(abs(r["curvature"]) < 1e-12 for r in line[1:-1])
    radius = 7
    circle = tool.truth_geometry(
        t, np.column_stack((radius * np.cos(t), radius * np.sin(t)))
    )
    assert np.allclose([r["curvature"] for r in circle[1:-1]], 1 / radius)
    assert tool.truth_geometry(t, np.zeros((len(t), 2))) == [None] * len(t)


def test_polynomial_curvature_uses_derivatives_not_unit_tangents():
    # x=u, y=u^2; kappa(0)=2, independent of parameter_span.
    segment = SplineSegment(
        5, 25, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    )
    assert tool.spline_curvature(segment, 5) == pytest.approx(2)
    assert tool.spline_curvature(segment, 15) == pytest.approx(2 / 2**1.5)


@pytest.mark.parametrize(
    "times,positions",
    [
        ([0, 0, 1], [[0, 0], [1, 0], [2, 0]]),
        ([0, 1, 2], [[0, 0], [1, 0]]),
        ([0, 1, 2], [[0, 0], [float("nan"), 0], [2, 0]]),
    ],
)
def test_invalid_truth_alignment_rejected(times, positions):
    with pytest.raises(ValueError):
        tool.truth_geometry(times, positions)


def test_published_prefix_immutable_even_after_pruning():
    original = SplineSegment.fit(((0, 0), (2, 0), (4, 0)), 0).restrict(2)
    history = {}
    tool.assert_immutable_prefix(history, (original,))
    tool.assert_immutable_prefix(history, ())
    changed = replace(original, coefficients=original.coefficients + 1)
    with pytest.raises(ValueError, match="prefix changed"):
        tool.assert_immutable_prefix(history, (changed,))


def test_arc_length_mismatch_is_not_hidden_by_endpoint_rescaling():
    times = np.arange(5, dtype=float)
    truth = np.column_stack((times, times * 0))
    geometry = tool.truth_geometry(times, truth)
    # The fitted path spans one metre while truth spans four metres.
    segment = SplineSegment.fit(((0, 0), (1, 0)), 0)
    snapshot = {
        "times": list(times),
        "stations": list(times / 4),
        "segments": (segment,),
    }
    errors, excluded = tool.geometry_errors(
        snapshot, dict(zip(times, truth)), dict(zip(times, geometry))
    )
    assert excluded["arc_inconsistent"] == 3
    assert all(not row["derivative_score_valid"] for row in errors)
    assert all(row["physical_arc_ratio"] == pytest.approx(0.25) for row in errors)
    assert all(row["local_length_error_m"] < 0 for row in errors)


def provenance_path(source):
    path = tool.AuditPath(max_samples=100, max_segments=100)
    path.incoming_source = source
    rows = [
        HistoryEstimate(
            float(i),
            (float(i), 0.0, 1.0, 0.0),
            (float(i), 0.0, 1.0, 0.0),
            True,
            0,
            1,
            0,
        )
        for i in range(5)
    ]
    path.revise(rows)
    return path, rows


def test_neural_call_without_neural_reference_is_not_counted():
    path, rows = provenance_path("classical")
    path.freeze(2.0)
    # A genuine accepted NN tail update does not relabel the selected CV prefix.
    path.incoming_source = "neural"
    path.revise(rows[3:])
    segments = path.segments
    coverage, _ = tool.reference_coverage(
        path, segments, segments[0], segments[0], 0.5, 1.5
    )
    assert not coverage["lqr_preview_polynomial_neural_sourced"]
    assert coverage["neural_sourced_physical_support_m"] == 0
    assert coverage["all_classical_physical_support_m"] == pytest.approx(1.0)
    assert path.provenance(segments[-1])["has_neural_contributor"]


def test_fallback_update_consuming_old_neural_prefix_counts_as_neural():
    path, rows = provenance_path("neural")
    assert path.freeze(2.0)
    prefix = path.published[0]
    original = path.provenance(prefix)
    path.incoming_source = "classical"
    path.revise(rows[3:])
    coverage, table = tool.reference_coverage(
        path, path.segments, prefix, prefix, 0.5, 1.5
    )
    assert coverage["lqr_preview_polynomial_neural_sourced"]
    assert coverage["neural_sourced_physical_support_m"] == pytest.approx(1.0)
    assert table[path.segment_id(prefix)] == original


def test_all_classical_polynomials_stay_classical_despite_multiple_neural_calls():
    path, _ = provenance_path("classical")
    path.freeze(2.0)
    for _ in range(3):
        path.incoming_source = "neural"  # No neural result was accepted into path.
        segments = path.segments
        coverage, table = tool.reference_coverage(
            path, segments, segments[0], segments[-1], 0.5, 3.5
        )
        assert not coverage["lqr_preview_polynomial_neural_sourced"]
        assert coverage["neural_sourced_physical_support_m"] == 0
        assert all(row["all_classical_contributors"] for row in table.values())


def test_geometry_comparisons_intersect_mapping_and_derivative_support_per_metric():
    def row(time, *, derivative=True):
        return {
            "timestamp_s": time,
            "distance_error_m": 1.0,
            "tangent_error_rad": 0.1 if derivative else None,
            "curvature_error_per_m": 0.01 if derivative else None,
            "local_length_error_m": 0.2,
        }

    records = {
        "A_raw_publisher": [{"geometry_errors": [row(0), row(1), row(2)]}],
        "D2_classical_rts": [{"geometry_errors": [row(0), row(1)]}],
        "B_diagnostic_fixture": [
            {"geometry_errors": [row(0), row(2, derivative=False)]}
        ],
    }
    summaries = tool.common_geometry_comparisons(records)
    for name, rows in records.items():
        support = rows[0]["geometry_common_support"]["all_arms"]
        assert all(ids == [0] for ids in support.values())
        assert all(
            metric["count"] == 1
            for metric in summaries[name]["all_arms"]["metrics"].values()
        )
    ab = "A_raw_publisher__vs__B_diagnostic_fixture"
    assert records["A_raw_publisher"][0]["geometry_common_support"][ab][
        "distance_error_m"
    ] == [0, 2]
    assert records["B_diagnostic_fixture"][0]["geometry_common_support"][ab][
        "curvature_error_per_m"
    ] == [0]
    for metric in tool.GEOMETRY_METRICS:
        assert (
            summaries["A_raw_publisher"][ab]["metrics"][metric]["count"]
            == summaries["B_diagnostic_fixture"][ab]["metrics"][metric]["count"]
        )
    d2b = "D2_classical_rts__vs__B_diagnostic_fixture"
    assert (
        summaries["D2_classical_rts"][d2b]["metrics"]["distance_error_m"]["count"] == 1
    )
    assert (
        summaries["B_diagnostic_fixture"][d2b]["metrics"]["distance_error_m"]["count"]
        == 1
    )


def test_source_verification_rejects_changes_after_initial_capture(tmp_path):
    source = tmp_path / "fixture.py"
    source.write_text("before")
    hashes = {str(source): tool.file_digest(source)}
    tool.verify_unchanged(hashes)
    source.write_text("after")
    with pytest.raises(ValueError, match="changed during replay"):
        tool.verify_unchanged(hashes)


def test_observation_only_replay_handles_dropout_and_never_scores_future_times():
    config = load_benchmark(Path("configs/benchmark.toml"))
    observations = []
    for i in range(40):
        time = i * 0.1
        xy = None if i == 20 else (2.0, 0.0)
        observations.append(
            ObjectRuntimeObservation(
                EgoTelemetry(i, time, 2.0, 0.0, 0.0, steering_is_actual=True, yaw_rate_interval_s=0.1),
                ObjectMeasurement(time, time, 1, xy, xy is not None, capture_frame=i),
            )
        )
    records = tool.replay(observations, config, {})
    assert set(records) == {"A_raw_publisher", "raw_matched", "D2_classical_rts"}
    for rows in records.values():
        assert not rows[20]["measurement_valid"]
        for row in rows:
            assert all(
                h["timestamp_s"] <= row["timestamp_s"] for h in row["historical_states"]
            )
            assert row["published_prefix_immutable"]
    truth = np.column_stack((2 + 2 * np.arange(40) * 0.1, np.zeros(40)))
    summary = tool.add_offline_metrics(records, np.arange(40) * 0.1, truth)
    assert (
        summary["raw_matched"]["position_errors"]["refined_xy_error_m"]["rmse"] < 1e-8
    )
    json.dumps({"summary": summary, "arms": records}, allow_nan=False)
