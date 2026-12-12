"""Inventory tests use tiny physical streams and the real offline sensor generator."""

import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from leader_following.evaluation.object_dataset import generate_object_dataset


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/benchmark.toml"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _rows(path, rows):
    path.write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode())
    )


@pytest.fixture
def evidence(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    truth, ego, physics = [], [], []
    for i in range(4):
        key = {"episode": "source-a", "frame": i * 5 + 10, "timestamp_s": i * 0.05}
        truth.append(
            {
                **key,
                "ego_actor_origin_xyz_m": [i * 0.1, 0, 0],
                "leader_actor_origin_xyz_m": [10 + i * 0.1, 0, 0],
                "ego_carla_yaw_rad": 0,
                "leader_carla_yaw_rad": 0,
            }
        )
        ego.append(
            {
                **key,
                "follower_speed_mps": 2.0,
                "follower_yaw_rate_rps": 0.0,
                "follower_acceleration_mps2": 0.0,
                "steering": 0.0,
                "steering_is_actual": True,
                "yaw_rate_interval_s": 0.05,
                "throttle": 0.2,
                "brake": 0.0,
            }
        )
        physics.append(
            {
                **key,
                "phase": "motion",
                "elapsed_s": i * 0.05,
                "physical": {
                    role: {"velocity_xyz_mps": [2.0, 0.0, 100.0]}
                    for role in ("ego", "leader")
                },
                "body_rectangles": {
                    "ego": [i * 0.1, 0, 0, 1, 1],
                    "leader": [10 + i * 0.1, 0, 0, 1, 1],
                },
                "ego_gyro_interval_samples_rps": [0.0] * 5,
                "collision_event_count": 0,
                "leader_target_speed_mps": 2.0,
                "follower_target_speed_mps": 2.0,
            }
        )
    for name, rows in [("truth", truth), ("observation", ego), ("physics", physics)]:
        _rows(raw / f"{name}.jsonl.gz", rows)
    settings = {
        "initial_gap_m": 10.0,
        "minimum_body_clearance_m": 1.0,
        "leader_speed_profile": "cruise",
        "leader_speed_schedule_mps": [[0.0, 2.0]],
    }
    m = {
        "schema_version": 1,
        "kind": "physical_numeric_pilot_episode",
        "status": "PASS",
        "episode": "source-a",
        "map": "Town04",
        "split": "train",
        "family_id": "family-a",
        "frames": 4,
        "duration_s": 0.2,
        "fixed_delta_seconds": 0.01,
        "sample_period_s": 0.05,
        "capture_frame_stride": 5,
        "collection_settings": settings,
        "quality": {
            "status": "PASS",
            "checks": {"collision_free": "PASS"},
            "scoring_geometry": {"status": "PASS", "class": "straight"},
        },
        "files": {
            f"{name}.jsonl.gz": {"sha256": _digest(raw / f"{name}.jsonl.gz")}
            for name in ("truth", "observation", "physics")
        },
    }
    dataset = tmp_path / "processed"
    manifests = []
    for seed in (7, 8):
        path = generate_object_dataset(
            raw / "truth.jsonl.gz",
            CONFIG,
            dataset / str(seed),
            profile_name="zero",
            seed=seed,
            route_group="family-a",
            split="train",
        )
        vm = json.loads(path.read_text())
        m["source_trajectory_sha256"] = vm["source_trajectory_sha256"]
        manifests.append(path)
    _json(raw / "manifest.json", m)
    for path in manifests:
        vm = json.loads(path.read_text())
        vm.update(
            {
                "physical_source_manifest": str(raw / "manifest.json"),
                "physical_source_manifest_sha256": _digest(raw / "manifest.json"),
                "physical_source_family_id": "family-a",
                "physical_source_split": "train",
                "physical_source_map": "Town04",
                "physical_source_quality_status": "PASS",
            }
        )
        _json(path, vm)
    entry = {
        "output": "raw",
        "status": "PASS",
        "map": "Town04",
        "split": "train",
        "family_id": "family-a",
        "source_trajectory_sha256": m["source_trajectory_sha256"],
    }
    origin = {
        "status": "FAIL",
        "episodes": [
            entry,
            {
                "output": "rejected",
                "status": "FAIL",
                "source_trajectory_sha256": "rejected-id",
                "reason": "geometry mismatch",
            },
        ],
    }
    (tmp_path / "rejected").mkdir()
    _json(
        tmp_path / "rejected/manifest.json",
        {
            "status": "FAIL",
            "quality": {
                "checks": {"collision_free": "FAIL"},
                "scoring_geometry": {"status": "REJECT", "reason": "geometry mismatch"},
            },
        },
    )
    _json(tmp_path / "origin.json", origin)
    selection = {
        "status": "PASS",
        "episodes": [entry],
        "qualified_sources": [entry],
        "origins": [
            {
                "path": "origin.json",
                "sha256": _digest(tmp_path / "origin.json"),
                "original_status": "FAIL",
            }
        ],
        "final_test_capture_started": False,
    }
    _json(tmp_path / "selection.json", selection)
    return tmp_path, dataset


def _build(evidence):
    from leader_following.evaluation.dataset_inventory import build_inventory

    root, dataset = evidence
    return build_inventory(root / "selection.json", dataset, CONFIG, root=root)


def test_physical_counts_do_not_multiply_by_noise_and_all_attempts_survive(evidence):
    report = _build(evidence)
    assert report["qa"]["status"] == "PASS"
    row = report["tables"]["01_split_overview"][0]
    assert row["physical_sources"] == 1
    assert row["temporal_streams"] == 2
    assert row["raw_frames"] == 4
    assert row["augmented_frames"] == 8
    assert row["physical_duration_s"] == pytest.approx(0.2)
    assert len(report["tables"]) == 8
    attempts = report["tables"]["07_attempted_sources"]
    assert len(attempts) == 2
    assert attempts[0]["origin_batch_status"] == "FAIL"
    assert attempts[0]["accepted"] is True
    assert attempts[1]["accepted"] is False
    assert "geometry mismatch" in attempts[1]["reasons"]
    assert report["tables"]["01_split_overview"][2]["physical_sources"] == 0


def test_raw_source_semantic_identity_cannot_be_replaced_by_rehashed_geometry(evidence):
    root, _ = evidence
    path = root / "raw/truth.jsonl.gz"
    rows = [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
    rows[-1]["leader_actor_origin_xyz_m"][0] += 1.0
    _rows(path, rows)
    mpath = root / "raw/manifest.json"
    m = json.loads(mpath.read_text())
    m["files"]["truth.jsonl.gz"]["sha256"] = _digest(path)
    _json(mpath, m)
    report = _build(evidence)
    assert any(f["check"] == "source_identity" for f in report["qa"]["failures"])


@pytest.mark.parametrize(
    "field,value", [("steering_is_actual", False), ("yaw_rate_interval_s", 0.1)]
)
def test_invalid_causal_telemetry_fails_qa(evidence, field, value):
    root, _ = evidence
    path = root / "raw/observation.jsonl.gz"
    rows = [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
    rows[1][field] = value
    _rows(path, rows)
    report = _build(evidence)
    assert report["qa"]["status"] == "FAIL"
    assert any(f["check"] == "physical_contract" for f in report["qa"]["failures"])


def test_final_stream_split_family_leak_is_not_reported_as_zero_quality(evidence):
    _, dataset = evidence
    path = dataset / "8/manifest.json"
    vm = json.loads(path.read_text())
    vm["split"] = "validation"
    _json(path, vm)
    report = _build(evidence)
    assert any("split leak" in f["message"] for f in report["qa"]["failures"])
    assert report["tables"]["08_observation_quality"][0]["valid"] is None


def test_missing_schedule_evidence_cannot_pass_inventory_qa(evidence):
    root, _ = evidence
    path = root / "raw/manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["collection_settings"]["leader_speed_schedule_mps"]
    _json(path, manifest)
    report = _build(evidence)
    assert any(f["check"] == "schedule" for f in report["qa"]["failures"])
    assert report["tables"]["04_speed_behavior"][0]["leader_schedule_sha256"] is None


def test_geometry_label_is_recomputed_from_actual_scoring_positions(evidence):
    root, _ = evidence
    path = root / "raw/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["quality"]["scoring_geometry"]["class"] = "sharp_turn"
    _json(path, manifest)
    report = _build(evidence)
    assert any(f["check"] == "geometry_recomputed" for f in report["qa"]["failures"])


def test_duplicate_physical_attempts_still_count_only_one_physical_source(evidence):
    root, _ = evidence
    import shutil

    shutil.copytree(root / "raw", root / "raw-copy")
    path = root / "selection.json"
    selection = json.loads(path.read_text())
    selection["episodes"].append({**selection["episodes"][0], "output": "raw-copy"})
    _json(path, selection)
    report = _build(evidence)
    assert report["qa"]["status"] == "FAIL"
    assert report["tables"]["01_split_overview"][0]["physical_sources"] == 1


def test_final_observation_counts_are_measured_exclusive_categories(evidence):
    _, dataset = evidence
    manifest_path = dataset / "7/manifest.json"
    observation_path = dataset / "7/observations.jsonl.gz"
    rows = [
        json.loads(x)
        for x in gzip.decompress(observation_path.read_bytes()).splitlines()
    ]
    for row, reason in zip(
        rows[:3], ("dropout", "out_of_fov", "out_of_range"), strict=True
    ):
        row["measurement"].update(valid=False, reason=reason, relative_position_xy=None)
    _rows(observation_path, rows)
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["observations"]["sha256"] = _digest(observation_path)
    _json(manifest_path, manifest)
    report = _build(evidence)
    count = report["tables"]["08_observation_quality"][0]
    assert count["frame_denominator"] == 8
    assert count["valid"] == 5
    assert count["dropout"] == count["out_of_fov"] == count["out_of_range"] == 1
    assert count["valid_pct"] == 62.5


def test_speeds_are_horizontal_physics_not_target_or_3d_magnitude(evidence):
    report = _build(evidence)
    rows = report["tables"]["03_speed_distribution"]
    actual = [
        r for r in rows if r["kind"] == "actual_horizontal" and r["actor"] == "leader"
    ]
    assert actual[0]["mean_mps"] == 2.0
    assert actual[0]["frames_0_to_4_mps"] == 4
    assert actual[0]["frames_20_to_30_mps"] == 0
    distance = report["tables"]["06_distance_distribution"]
    assert distance[0]["actual_body_clearance_min_m"] == pytest.approx(8.0)
    assert distance[0]["actual_center_gap_mean_m"] == pytest.approx(10.0)


def test_missing_physical_evidence_is_unknown_and_fails_qa(evidence):
    (evidence[0] / "raw/physics.jsonl.gz").unlink()
    report = _build(evidence)
    assert report["qa"]["status"] == "FAIL"
    assert any("physics" in x["message"] for x in report["qa"]["failures"])
    assert (
        report["tables"]["06_distance_distribution"][0]["actual_body_clearance_min_m"]
        is None
    )


def test_binding_and_duplicate_variants_are_rejected(evidence):
    root, dataset = evidence
    p = dataset / "8/manifest.json"
    vm = json.loads(p.read_text())
    vm["sensor_seed"] = 7
    vm["physical_source_manifest_sha256"] = "0" * 64
    _json(p, vm)
    report = _build(evidence)
    assert report["qa"]["status"] == "FAIL"
    assert any("duplicate" in x["message"] for x in report["qa"]["failures"])
    assert any("binding" in x["message"] for x in report["qa"]["failures"])


def test_export_writes_eight_tables_and_standalone_charts(evidence):
    from leader_following.evaluation.dataset_inventory import write_inventory

    report = _build(evidence)
    output = evidence[0] / "report"
    write_inventory(report, output)
    assert len(list(output.glob("*.csv"))) == 17
    assert len(list(output.glob("*.png"))) == 16
    assert (output / "dataset-inventory-report.md").is_file()
    assert (output / "report.md").is_file()
    assert json.loads((output / "inventory.json").read_text())["scope"] == "development"
    with pytest.raises(FileExistsError):
        write_inventory(report, output)


def test_requested_summary_pools_speed_samples_and_distance_denominators(evidence):
    from leader_following.evaluation.dataset_inventory import add_requested_summaries

    report = _build(evidence)
    second = deepcopy(report["sources"][0])
    second.update(
        source="source-b", family="persistent-b", raw_frames=2, duration_s=0.1
    )
    second["speed"]["leader"] = [10.0, 20.0]
    second["settings"]["initial_gap_m"] = 30.0
    second["distance"]["center"] = [5.0, 45.0]
    report["sources"].append(second)
    add_requested_summaries(report)
    tables = report["requested_summary_tables"]
    assert len(tables) == 8
    overview = next(r for r in tables["01_overview"] if r["split"] == "Total")
    assert overview["physical_sources"] == 2
    speed = next(
        r
        for r in tables["03_speed_ranges"]
        if r["split"] == "Total"
        and r["actor"] == "leader"
        and r["kind"] == "actual_horizontal"
        and r["range_mps"] == "Total"
    )
    assert speed["frame_count"] == 6
    assert speed["p95_mps"] == 17.5
    gap = next(
        r
        for r in tables["06_distance_ranges"]
        if r["split"] == "Total"
        and r["kind"] == "declared_initial_route_gap"
        and r["range_m"] == "[10,20)"
    )
    assert gap["physical_sources"] == 1
    assert gap["percentage"] == 50.0
    center = next(
        r
        for r in tables["06_distance_ranges"]
        if r["split"] == "Total"
        and r["kind"] == "actual_center_frames"
        and r["range_m"] == "[10,20)"
    )
    assert center["frame_count"] == 4
    assert center["percentage_denominator"] == 6


def test_requested_behavior_excludes_startup_stopgo_and_preserves_mixed_tags(evidence):
    from leader_following.evaluation.dataset_inventory import add_requested_summaries

    report = _build(evidence)
    original = report["sources"][0]
    report["sources"] = []
    for index, target in enumerate(
        ([0.0, 2.0, 2.0], [2.0, 0.0, 0.0, 2.0], [2.0, 3.0, 1.0], [2.0, 2.0])
    ):
        source = deepcopy(original)
        source["source"] = str(index)
        source["targets"]["leader"] = target
        report["sources"].append(source)
    add_requested_summaries(report)
    counts = {
        r["behavior"]: r["physical_sources"]
        for r in report["requested_summary_tables"]["04_schedule_behavior"]
        if r["split"] == "Total"
    }
    assert counts["Constant"] == 1
    assert counts["Acceleration"] == 2
    assert counts["Deceleration"] == 1
    assert counts["Stopgo"] == 1


def test_requested_geometric_families_match_release_by_route_hash(evidence):
    from leader_following.evaluation.dataset_inventory import add_requested_summaries

    root, _ = evidence
    report = _build(evidence)
    report["sources"][0]["route_sha256"] = "route-a"
    second = deepcopy(report["sources"][0])
    second.update(
        source="second", family="different-persistent", route_sha256="route-b"
    )
    report["sources"].append(second)
    release = root / "release.json"
    _json(
        release,
        {
            "geometric_components": [
                {"route_sha256": "route-a", "family_id": "component-x"},
                {"route_sha256": "route-b", "family_id": "component-x"},
            ]
        },
    )
    add_requested_summaries(report, geometry_release=release, root=root)
    overview = report["requested_summary_tables"]["01_overview"][0]
    assert overview["route_families"] == 1
    assert overview["persistent_family_ids"] == 2
    assert "geometric_components" in overview["family_count_basis"]
    assert report["sources"][1]["family"] == "different-persistent"


def test_requested_rejections_group_planned_scenarios_and_keep_batch_fail(evidence):
    from leader_following.evaluation.dataset_inventory import add_requested_summaries

    report = _build(evidence)
    for row in report["tables"]["07_attempted_sources"]:
        row["planned_scenario"] = "straight"
    add_requested_summaries(report)
    row = report["requested_summary_tables"]["07_scenario_rejection"][0]
    assert row["attempted"] == 2
    assert row["accepted"] == row["rejected"] == 1
    assert row["rejection_rate_pct"] == 50.0
    assert row["origin_FAIL_attempts"] == 2
    assert "geometry mismatch" in row["rejection_reasons"]
    assert row["acceptance_rate_pct"] == 50.0


def test_requested_scenario_behavior_and_distance_sum_duration_and_frames(evidence):
    from leader_following.evaluation.dataset_inventory import add_requested_summaries

    report = _build(evidence)
    report["sources"][0]["directions"] = ["left"]
    add_requested_summaries(report)
    tables = report["requested_summary_tables"]
    for category in ("straight", "left"):
        row = next(
            r
            for r in tables["02_scenario_distribution"]
            if r["split"] == "Total" and r["category"] == category
        )
        assert row["duration_s"] == pytest.approx(0.2)
        assert row["raw_frames"] == row["frame_pct_denominator"] == 4
        assert row["frame_pct"] == 100.0
    behavior = next(
        r
        for r in tables["04_schedule_behavior"]
        if r["split"] == "Total" and r["behavior"] == "Constant"
    )
    assert behavior["duration_s"] == pytest.approx(0.2)
    assert behavior["raw_frames"] == 4
    assert behavior["frame_pct"] == 100.0
    for kind in ("declared_initial_route_gap", "actual_center_frames"):
        row = next(
            r
            for r in tables["06_distance_ranges"]
            if r["split"] == "Total" and r["kind"] == kind and r["range_m"] == "[10,20)"
        )
        assert row["duration_s"] == pytest.approx(0.2)
        assert row["raw_frames"] == 4
    wide = next(
        r for r in report["scenario_distribution_wide"] if r["category"] == "straight"
    )
    assert wide["TrainSources"] == wide["TotalSources"] == 1
    assert wide["ValSources"] == wide["TestSources"] == 0


def test_speed_range_duration_and_same_row_targets_use_matching_frame_indices(evidence):
    from leader_following.evaluation.dataset_inventory import add_requested_summaries

    report = _build(evidence)
    source = report["sources"][0]
    source["speed"]["leader"] = [2.0, 8.0, 8.0, 2.0]
    source["targets"]["leader"] = [10.0, 20.0, 30.0, 40.0]
    add_requested_summaries(report)
    row = next(
        r
        for r in report["requested_summary_tables"]["03_speed_ranges"]
        if r["split"] == "Total"
        and r["actor"] == "leader"
        and r["kind"] == "actual_horizontal"
        and r["range_mps"] == "[4,10)"
    )
    assert row["duration_s"] == pytest.approx(0.1)
    assert row["frame_count"] == row["executed_target_frame_count"] == 2
    assert row["mean_mps"] == 8.0
    assert row["executed_target_mean_mps"] == 25.0
    assert row["executed_target_p95_mps"] == 29.5


def test_inventory_derivation_records_input_sha_without_mutating_input(evidence):
    import os
    import subprocess
    import sys

    root, _ = evidence
    source = root / "frozen-inventory.json"
    _json(source, _build(evidence))
    digest = _digest(source)
    output = root / "derived"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/reporting/report_dataset_inventory.py"),
            "--root",
            str(root),
            "--inventory",
            str(source),
            "--scope",
            "formal",
            "--output",
            str(output),
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    derived = json.loads((output / "inventory.json").read_text())
    assert derived["derived_from"]["sha256"] == digest
    assert derived["derived_from"]["scope"] == "development"
    assert derived["scope"] == "formal"
    assert _digest(source) == digest
