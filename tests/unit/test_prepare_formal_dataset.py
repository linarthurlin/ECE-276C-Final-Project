"""Small synthetic boundary fixtures; no production source data are fabricated."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location(
    "prepare_formal_dataset",
    Path(__file__).resolve().parents[2] / "scripts" / "prepare_formal_dataset.py",
)
assembly = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assembly)


def test_alignment_rejects_missing_tail_and_reordered_frames():
    truth = [
        {"episode": "fixture", "frame": i, "timestamp_s": i * 0.05} for i in range(4)
    ]
    with pytest.raises(ValueError, match="full lengths"):
        assembly.check_alignment(truth, truth[:-1])
    with pytest.raises(ValueError, match="alignment"):
        assembly.check_alignment(truth, truth[::-1])
    assert len(assembly.check_alignment(truth, truth)) == 4


def test_alignment_rejects_equal_timestamps():
    rows = [{"episode": "fixture", "frame": i, "timestamp_s": 0} for i in range(2)]
    with pytest.raises(ValueError, match="strictly increasing"):
        assembly.check_alignment(rows, rows)


def test_geometry_overlap_rejected_despite_distinct_persisted_ids():
    rows = [
        {
            "route_id": "fixture-a",
            "map": "Fixture",
            "family_id": "old-a",
            "split": "train",
            "xyz": [[0, 0, 0], [60, 0, 0]],
        },
        {
            "route_id": "fixture-b",
            "map": "Fixture",
            "family_id": "new-b",
            "split": "validation",
            "xyz": [[60, 1, 0], [0, 1, 0]],
        },
    ]
    with pytest.raises(ValueError, match="crosses splits"):
        assembly.check_geometry_split(rows)
    rows[1]["split"] = "train"
    assert len(assembly.check_geometry_split(rows)) == 2
    assert rows[0]["family_id"] == "old-a"


def test_motion_coverage_excludes_stationary_heading_changes():
    times = np.arange(5, dtype=float)
    truth = [
        {
            "leader_actor_origin_xyz_m": [0, 0, 0],
            "ego_actor_origin_xyz_m": [-9, 0, 0],
            "leader_carla_yaw_rad": float(i),
        }
        for i in times
    ]
    observations = [{"follower_speed_mps": 0.0} for _ in times]
    metrics = assembly.physical_metrics(truth, observations, times)
    assert metrics["curvature_eligible_intervals"] == 0
    assert metrics["curved_intervals_abs_curvature_ge_0_01_per_m"] == 0
    assert metrics["leader_net_rotation_rad"] == 4.0
    assert sum(metrics["recorded_thirds_rows"]) == 5


def test_missing_and_empty_physical_roots_rejected(tmp_path):
    with pytest.raises(ValueError, match="Missing physical"):
        assembly.discover_sources([tmp_path / "missing"], {}, tmp_path)
    with pytest.raises(ValueError, match="No physical manifests"):
        assembly.discover_sources([tmp_path], {}, tmp_path)


def test_failed_source_cannot_silently_enter_dataset(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"kind": "physical_numeric_pilot_episode", "status": "FAIL"})
    )
    with pytest.raises(ValueError, match="Unqualified physical"):
        assembly.discover_sources([tmp_path], {}, tmp_path)
    with pytest.raises(ValueError, match="No qualified sources"):
        assembly.discover_sources([tmp_path], {}, tmp_path, exclude_failed=True)


def test_archive_hash_mismatch_rejected_before_variant_generation(tmp_path):
    route = {
        "route_id": "fixture",
        "map": "Town02",
        "split": "train",
        "family_id": "fixture-family",
        "route_sha256": "0" * 64,
    }
    (tmp_path / "truth.jsonl.gz").write_bytes(b"corrupt fixture")
    manifest = {
        **route,
        "kind": "physical_numeric_pilot_episode",
        "status": "PASS",
        "quality": {"status": "PASS", "checks": {"fixture_check": "PASS"}},
        "files": {"truth.jsonl.gz": {"sha256": "0" * 64}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Physical stream SHA mismatch"):
        assembly.discover_sources([tmp_path], {"fixture": route}, tmp_path)


def test_capture_id_reuse_cannot_hide_missing_route_episode():
    reservations = [
        {
            "map": "Town02",
            "split": "train",
            "route_id": route,
            "collection": {"capture_id": "shared-motion-profile"},
        }
        for route in ("fixture-a", "fixture-b")
    ]
    manifests = [
        {
            "map": "Town02",
            "split": "train",
            "route_id": "fixture-a",
            "capture_id": "shared-motion-profile",
        }
    ]
    assert assembly.missing_captures(reservations, manifests) == [
        {
            "map": "Town02",
            "split": "train",
            "route_id": "fixture-b",
            "capture_id": "shared-motion-profile",
        }
    ]


def test_all_sources_including_retained_require_actual_body_clearance():
    body = {"ego": [0.0, 0.0, 0.0, 2.0, 1.0], "leader": [5.0, 0.0, 0.0, 2.0, 1.0]}
    sample = {"phase": "motion", "body_rectangles": body}
    assert assembly.archived_clearance([sample])[
        "minimum_archived_body_clearance_m"
    ] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="body clearance"):
        assembly.archived_clearance(
            [
                {
                    **sample,
                    "body_rectangles": dict(body, leader=[4.9, 0.0, 0.0, 2.0, 1.0]),
                }
            ]
        )
    with pytest.raises(ValueError, match="body geometry"):
        assembly.archived_clearance([{"phase": "motion"}])


def test_coverage_requires_real_alternating_turns_and_rotation_not_noise_copies():
    source = {
        "manifest": {
            "split": "train",
            "map": "Town02",
            "duration_s": 60.0,
            "collection_settings": {"initial_gap_m": 13.0},
        },
        "metrics": {
            "leader_net_rotation_rad": 1.57,
            "left_turn_deg": 90.0,
            "right_turn_deg": 1.0,
            "leader_stationary_intervals": 0,
            "leader_moving_intervals": 1199,
            "leader_curvature_rad_per_m": [0.0, 0.1],
            "leader_heading_span_rad": 1.57,
        },
    }
    checks = assembly.coverage_checks([source], 100)
    assert checks["independent_training_sources"] == "FAIL"
    assert checks["actual_alternating_turns_training"] == "FAIL"
    assert checks["actual_continuous_rotation_training"] == "FAIL"
    source["metrics"].update(
        left_turn_deg=80.0, right_turn_deg=70.0, leader_net_rotation_rad=6.3
    )
    checks = assembly.coverage_checks([source], 3)
    assert checks["actual_alternating_turns_training"] == "PASS"
    assert checks["actual_continuous_rotation_training"] == "PASS"
