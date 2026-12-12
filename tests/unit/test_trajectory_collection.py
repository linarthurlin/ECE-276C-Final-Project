import gzip
import json
import math
from pathlib import Path

import pytest

from leader_following.sim.trajectory_collection import (
    collection_settings_for_route,
    evaluate_episode_quality,
    follower_target_speed,
    generate_noise_variants,
    initial_route_station,
    _capture_steering_radians,
    _role_physics,
    leader_target_speed,
    select_reserved_routes,
    write_episode_archive,
    yaw_rate_consistency,
)


def roster():
    return {
        "status": "reserved",
        "reservations": [
            {
                "route_id": "train-route",
                "map": "Town02",
                "split": "train",
                "family_id": "family-train",
                "route_sha256": "a" * 64,
                "xyz": [[0.0, 0.0, 0.0], [180.0, 0.0, 0.0]],
                "seed": 321,
                "status": "reserved",
            },
            {
                "route_id": "validation-route",
                "map": "Town04",
                "split": "validation",
                "family_id": "family-validation",
                "route_sha256": "b" * 64,
                "xyz": [[0.0, 10.0, 0.0], [180.0, 10.0, 0.0]],
                "seed": 654,
                "status": "reserved",
            },
            {
                "route_id": "development-route",
                "map": "Town01",
                "split": "development",
                "family_id": "family-development",
                "route_sha256": "c" * 64,
                "xyz": [[0.0, 20.0, 0.0], [180.0, 20.0, 0.0]],
                "seed": 987,
                "status": "reserved",
            },
            {
                "route_id": "final-route",
                "map": "Town05",
                "split": "final_test",
                "family_id": "family-final",
                "route_sha256": "d" * 64,
                "xyz": [[0.0, 30.0, 0.0], [180.0, 30.0, 0.0]],
                "seed": 111,
                "status": "reserved",
            },
        ],
    }


def physical_row(index, *, height=0.3, vertical_speed=0.0, active=True, yaw_error=0.0):
    station = float(index * 2)
    actor = {
        "active": active,
        "vertical_speed_mps": vertical_speed,
        "origin_above_road_m": height,
        "ground": {"height_m": 0.0},
    }
    return {
        "phase": "motion",
        "ego": dict(actor),
        "leader": dict(actor),
        "ego_station_m": station,
        "leader_station_m": station + 13.0,
        "ego_yaw_rate_discrepancy_rps": yaw_error,
        "ego_integrated_yaw_error_rad": 0.0,
    }


def test_route_selection_defaults_to_train_validation_and_never_selects_final_test():
    selected = select_reserved_routes(roster())

    assert [(row["route_id"], row["split"]) for row in selected] == [
        ("train-route", "train"),
        ("validation-route", "validation"),
    ]
    assert [
        row["split"]
        for row in select_reserved_routes(roster(), include_development=True)
    ] == [
        "development",
        "train",
        "validation",
    ]
    with pytest.raises(ValueError, match="final_test"):
        select_reserved_routes(roster(), route_ids=("final-route",))


def test_route_selection_rejects_families_crossing_splits():
    data = roster()
    data["reservations"][1]["family_id"] = "family-train"

    with pytest.raises(ValueError, match="family"):
        select_reserved_routes(data)


def test_scripted_speed_profile_accelerates_cruises_stops_and_resumes():
    assert leader_target_speed(0.0) == 0.0
    assert leader_target_speed(2.0) == pytest.approx(2.0)
    assert leader_target_speed(6.0) == pytest.approx(2.0)
    assert leader_target_speed(14.0) == pytest.approx(0.0)
    assert leader_target_speed(18.0) == pytest.approx(2.0)


def test_formal_train_straight_start_and_late_curve_respect_complete_horizon():
    from leader_following.config import load_benchmark
    from pathlib import Path

    cfg = load_benchmark(Path("configs/benchmark.toml"))
    line = dict(
        roster()["reservations"][0],
        split="train",
        curvature_class="straight",
        xyz=[[0.0, 0.0, 0.0], [180.0, 0.0, 0.0]],
        collection={"duration_s": 45.0},
    )
    assert initial_route_station(line, cfg, initial_gap_m=17.0) == 0.0
    late = dict(
        line,
        curvature_class="gentle_curve",
        xyz=[[0.0, 0.0, 0.0], [150.0, 0.0, 0.0], [170.0, 20.0, 0.0]],
    )
    start = initial_route_station(late, cfg, initial_gap_m=17.0)
    assert 0 <= start <= 178.28427125 - 17.0 - 90.0 - 5.0


def test_formal_loop_can_reserve_explicit_supported_start_before_collection():
    from leader_following.config import load_benchmark

    cfg = load_benchmark(Path("configs/benchmark.toml"))
    row = dict(
        roster()["reservations"][0],
        split="train",
        curvature_class="gentle_curve",
        xyz=[[0.0, 0.0, 0.0], [150.0, 0.0, 0.0], [300.0, 50.0, 0.0]],
        collection={"duration_s": 60.0, "initial_station_m": 100.0},
    )
    assert initial_route_station(row, cfg, initial_gap_m=9.0) == 100.0
    row["collection"]["initial_station_m"] = 299.0
    with pytest.raises(ValueError, match="horizon"):
        initial_route_station(row, cfg, initial_gap_m=9.0)


def test_collection_settings_are_validated_and_overrides_are_deterministic():
    route = dict(
        roster()["reservations"][0],
        collection={
            "capture_id": "gap13-stopgo-b",
            "duration_s": 42,
            "initial_gap_m": 13.5,
            "leader_speed_profile": "stop_go",
            "seed": 999,
        },
    )
    settings = collection_settings_for_route(
        route,
        {
            "duration_s": 35,
            "initial_path_gap_m": 13,
            "target_speed_mps": 2,
        },
        vehicle_cfg={"ego_front_offset_m": 1.85, "leader_rear_offset_m": 2.46},
        minimum_body_clearance_m=1.0,
    )

    assert settings["capture_id"] == "gap13-stopgo-b"
    assert settings["duration_s"] == 42
    assert settings["initial_gap_m"] == pytest.approx(13.5)
    assert settings["seed"] == 999
    assert settings["leader_speed_schedule_mps"][-1] == [18.0, 2.0]

    overridden = collection_settings_for_route(
        route,
        {"duration_s": 35, "initial_path_gap_m": 13, "target_speed_mps": 2},
        overrides={"duration_s": 50},
        vehicle_cfg={"ego_front_offset_m": 1.85, "leader_rear_offset_m": 2.46},
        minimum_body_clearance_m=1.0,
    )
    assert overridden["duration_s"] == 50


@pytest.mark.parametrize(
    "invalid",
    [
        {"duration_s": 29},
        {"duration_s": 61},
        {"initial_gap_m": 4.0},
        {"capture_id": "../escape"},
        {"leader_speed_schedule_mps": [[0, 0], [4, 2], [3, 1]]},
        {"leader_speed_schedule_mps": [[1, 0], [4, 2]]},
    ],
)
def test_collection_settings_reject_unsafe_or_malformed_values(invalid):
    route = dict(roster()["reservations"][0], collection=invalid)

    with pytest.raises(ValueError):
        collection_settings_for_route(
            route,
            {
                "duration_s": 35,
                "initial_path_gap_m": 13,
                "target_speed_mps": 2,
                "minimum_progress_m": 20,
            },
            vehicle_cfg={"ego_front_offset_m": 1.85, "leader_rear_offset_m": 2.46},
            minimum_body_clearance_m=1.0,
        )


def test_custom_speed_schedule_has_piecewise_linear_target_semantics():
    assert leader_target_speed(
        1.0, schedule_mps=((0.0, 0.0), (2.0, 2.0))
    ) == pytest.approx(1.0)
    assert leader_target_speed(
        4.0, schedule_mps=((0.0, 0.0), (2.0, 2.0))
    ) == pytest.approx(2.0)


def test_follower_speed_uses_gap_feedback_and_stays_bounded():
    assert follower_target_speed(leader_actual_speed_mps=2.0, gap_m=13.0) == pytest.approx(2.0)
    assert follower_target_speed(leader_actual_speed_mps=0.0, gap_m=20.0) > 0.0
    assert follower_target_speed(leader_actual_speed_mps=2.0, gap_m=3.0) == 0.0
    assert follower_target_speed(leader_actual_speed_mps=2.0, gap_m=100.0) <= 3.0


def test_scripted_follower_tracks_actual_leader_during_acceleration():
    # Archived 14 m/s source: leader was only at 5.08 m/s when the gap
    # contracted to 8 m. Following the requested 14 m/s caused a rear impact.
    target = follower_target_speed(
        leader_actual_speed_mps=5.08, gap_m=8.0,
        desired_gap_m=13.0, maximum_speed_mps=14.0,
    )
    assert target == pytest.approx(3.33)
    assert target < 5.08
    assert follower_target_speed(
        leader_actual_speed_mps=0.0, gap_m=13.0,
        desired_gap_m=13.0, maximum_speed_mps=14.0,
    ) == 0.0


def test_train_route_starts_before_first_curve_but_validation_starts_at_zero():
    points = [[float(index * 2), 0.0, 0.0] for index in range(20)]
    points.extend([[38.0, float(index * 2), 0.0] for index in range(1, 71)])
    config = {
        "numeric_collection": {
            "curvature_heading_step_rad": 0.005,
            "curve_approach_m": 15.0,
            "initial_path_gap_m": 13.0,
            "minimum_progress_m": 20.0,
        }
    }
    assert initial_route_station(
        {"split": "train", "xyz": points}, config
    ) == pytest.approx(23.0)
    assert initial_route_station({"split": "validation", "xyz": points}, config) == 0.0


def test_yaw_rate_consistency_records_raw_vs_pose_without_substitution():
    raw = -math.radians(1.05)

    result = yaw_rate_consistency(
        previous_pose_yaw_rad=0.0,
        pose_yaw_rad=0.0,
        raw_angular_rate_rps=raw,
        dt=0.1,
        cumulative_error_rad=0.0,
    )

    assert result["raw_angular_rate_rps"] == pytest.approx(raw)
    assert result["pose_delta_yaw_rate_rps"] == 0.0
    assert result["absolute_discrepancy_rps"] == pytest.approx(abs(raw))
    assert result["cumulative_integral_error_rad"] == pytest.approx(raw * 0.1)


def test_capture_reads_nested_actor_physics_and_converts_steering_to_radians():
    geometry = {
        "body_rectangles": {},
        "physical": {
            "ego": {"angular_velocity_degps": [0.0, 0.0, 2.0]},
            "leader": {"angular_velocity_degps": [0.0, 0.0, 0.0]},
        },
    }
    assert _role_physics(geometry, "ego")["angular_velocity_degps"][2] == 2.0
    assert _capture_steering_radians(-0.5, 1.2) == pytest.approx(0.6)


def test_quality_gate_checks_physics_progress_collision_coverage_and_odometry():
    rows = [physical_row(index) for index in range(20)]
    quality = evaluate_episode_quality(
        rows,
        expected_frames=20,
        settling_passed=True,
        collision_events=(),
    )

    assert quality["status"] == "PASS"
    assert all(value == "PASS" for value in quality["checks"].values())
    assert quality["metrics"]["frame_coverage"] == pytest.approx(1.0)
    assert quality["metrics"]["ego_route_progress_m"] == pytest.approx(38.0)

    rows[-1]["leader"]["active"] = False
    rows[-1]["ego"]["vertical_speed_mps"] = 0.3
    rows[-1]["ego_yaw_rate_discrepancy_rps"] = 0.04
    failed = evaluate_episode_quality(
        rows,
        expected_frames=30,
        settling_passed=False,
        collision_events=({"frame": 10},),
    )
    assert failed["status"] == "FAIL"
    assert failed["checks"]["settling"] == "FAIL"
    assert failed["checks"]["active_actors"] == "FAIL"
    assert failed["checks"]["vertical_motion"] == "FAIL"
    assert failed["checks"]["collision_free"] == "FAIL"
    assert failed["checks"]["observation_coverage"] == "FAIL"
    assert failed["checks"]["yaw_rate_consistency"] == "FAIL"


def test_quality_gate_applies_shared_clearance_threshold_when_body_boxes_exist():
    rows = [physical_row(index) for index in range(20)]
    for row in rows:
        row["body_rectangles"] = {
            "ego": [0.0, 0.0, 0.0, 2.0, 1.0],
            "leader": [8.0, 0.0, 0.0, 2.0, 1.0],
        }

    passed = evaluate_episode_quality(
        rows,
        expected_frames=20,
        settling_passed=True,
        collision_events=(),
        minimum_body_clearance_m=1.0,
    )
    assert passed["checks"]["minimum_body_clearance"] == "PASS"
    assert passed["metrics"]["minimum_body_clearance_m"] == pytest.approx(4.0)

    rows[-1]["body_rectangles"]["leader"][0] = 4.5
    failed = evaluate_episode_quality(
        rows,
        expected_frames=20,
        settling_passed=True,
        collision_events=(),
        minimum_body_clearance_m=1.0,
    )
    assert failed["checks"]["minimum_body_clearance"] == "FAIL"


def test_raw_archive_matches_object_dataset_generator_join_contract(tmp_path):
    episode = "town02_train_route_seed321"
    route = roster()["reservations"][0]
    truth_rows, observation_rows = [], []
    for frame in range(1, 5):
        timestamp = frame * 0.1
        join = {
            "episode": episode,
            "frame": frame,
            "timestamp_s": timestamp,
            "epoch": 0,
            "odometry_epoch": 0,
            "target_id": 99,
        }
        truth_rows.append(
            {
                **join,
                "ego_actor_origin_xyz_m": [frame * 0.1, 0.0, 0.5],
                "leader_actor_origin_xyz_m": [frame * 0.1 + 13.0, 0.0, 0.5],
                "ego_carla_yaw_rad": 0.0,
                "leader_carla_yaw_rad": 0.0,
            }
        )
        observation_rows.append(
            {
                **join,
                "follower_speed_mps": 1.0,
                "follower_yaw_rate_rps": 0.0,
                "yaw_rate_interval_s": 0.1,
                "steering": 0.0,
                "steering_is_actual": True,
                "follower_acceleration_mps2": 0.0,
                "throttle": 0.1,
                "brake": 0.0,
            }
        )

    directory = tmp_path / "raw"
    manifest = write_episode_archive(
        directory,
        episode=episode,
        route=route,
        truth_rows=truth_rows,
        observation_rows=observation_rows,
        physics_rows=[],
        quality={"status": "PASS", "checks": {}, "metrics": {}},
        provenance={
            "route_roster_sha256": "1" * 64,
            "config_sha256": "2" * 64,
            "physics_receipt_sha256": "3" * 64,
        },
        duration_s=0.4,
        dt=0.1,
    )

    assert manifest["files"]["truth.jsonl.gz"]["sha256"]
    assert manifest["files"]["observation.jsonl.gz"]["sha256"]
    assert (
        len(gzip.decompress((directory / "truth.jsonl.gz").read_bytes()).splitlines())
        == 4
    )
    from leader_following.evaluation.object_dataset import generate_object_dataset

    dataset_manifest = generate_object_dataset(
        directory / "truth.jsonl.gz",
        Path(__file__).resolve().parents[2] / "configs/benchmark.toml",
        tmp_path / "noise-train",
        profile_name="nominal",
        seed=1001,
        route_group=route["family_id"],
        split="train",
    )
    assert json.loads(dataset_manifest.read_text(encoding="utf-8"))["split"] == "train"


def test_archive_records_capture_identity_and_effective_collection_settings(tmp_path):
    route = dict(
        roster()["reservations"][0], collection={"capture_id": "gap13-stopgo-a"}
    )
    directory = tmp_path / "capture"
    manifest = write_episode_archive(
        directory,
        episode="train-route_gap13-stopgo-a_seed321",
        route=route,
        truth_rows=[],
        observation_rows=[],
        physics_rows=[],
        quality={"status": "PASS", "checks": {}, "metrics": {}},
        provenance={
            "command_identity": {
                "argv": ["collect_numeric_pilot", "--capture-id", "gap13-stopgo-a"]
            }
        },
        duration_s=35.0,
        dt=0.05,
        collection_settings={"capture_id": "gap13-stopgo-a", "initial_gap_m": 13.0},
    )

    archived = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_id"] == archived["source_id"]
    assert archived["capture_id"] == "gap13-stopgo-a"
    assert archived["collection_settings"]["initial_gap_m"] == 13.0
    assert archived["provenance"]["command_identity"]["argv"][-1] == "gap13-stopgo-a"


def test_failed_episode_archive_serializes_nonfinite_quality_metrics_as_null(tmp_path):
    route = roster()["reservations"][0]
    directory = tmp_path / "failed"
    manifest = write_episode_archive(
        directory,
        episode="failed",
        route=route,
        truth_rows=[],
        observation_rows=[],
        physics_rows=[],
        quality={
            "status": "FAIL",
            "checks": {"ground": "FAIL"},
            "metrics": {"height": math.inf},
        },
        provenance={"physics_receipt_sha256": "a" * 64},
        duration_s=35.0,
        dt=0.05,
    )
    archived = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert archived["status"] == "FAIL"
    assert archived["quality"]["metrics"]["height"] is None
    assert manifest["quality"]["metrics"]["height"] is None


def test_noise_variants_require_passed_train_or_validation_and_keep_family(
    tmp_path, monkeypatch
):
    calls = []

    def fake_generate(source, config, output, **kwargs):
        calls.append((source, output, kwargs))
        output.mkdir(parents=True)
        manifest_path = output / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "source_sha256": {
                        "geometry": physical_manifest["files"]["truth.jsonl.gz"][
                            "sha256"
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        return manifest_path

    from leader_following.evaluation import object_dataset

    monkeypatch.setattr(object_dataset, "generate_object_dataset", fake_generate)
    route = roster()["reservations"][0]
    source = tmp_path / "raw" / "truth.jsonl.gz"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"physical truth fixture")
    import hashlib

    physical_manifest = {
        "status": "PASS",
        "source_trajectory_sha256": "a" * 64,
        "provenance": {"physics_receipt_sha256": "3" * 64},
        "files": {
            "truth.jsonl.gz": {
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest()
            }
        },
    }
    (source.parent / "manifest.json").write_text(
        json.dumps(physical_manifest), encoding="utf-8"
    )
    config = tmp_path / "benchmark.toml"
    output = tmp_path / "variants"

    assert (
        generate_noise_variants(
            source,
            config,
            output,
            route=route,
            quality={"status": "FAIL"},
            count=2,
        )
        == ()
    )
    assert calls == []
    generated = generate_noise_variants(
        source,
        config,
        output,
        route=route,
        quality={"status": "PASS"},
        count=2,
    )
    assert len(generated) == 2
    assert [call[2]["split"] for call in calls] == ["train", "train"]
    assert all(call[2]["route_group"] == route["family_id"] for call in calls)
    generated_manifest = json.loads(generated[0].read_text(encoding="utf-8"))
    assert generated_manifest["physical_source_quality_status"] == "PASS"
    assert generated_manifest["physical_source_trajectory_sha256"] == "a" * 64
    dev = dict(route, split="development")
    final = dict(route, split="final_test")
    assert (
        generate_noise_variants(
            source,
            config,
            output,
            route=dev,
            quality={"status": "PASS"},
            count=1,
        )
        == ()
    )
    with pytest.raises(ValueError, match="final_test"):
        generate_noise_variants(
            source,
            config,
            output,
            route=final,
            quality={"status": "PASS"},
            count=1,
        )


def graded_physical_rows():
    rows = [physical_row(index, vertical_speed=0.8) for index in range(20)]
    for index, row in enumerate(rows):
        row["timestamp_s"] = 7.0 + index * 0.05
        for role in ("ego", "leader"):
            sample = row[role]
            sample["ground"] = {"height_m": index * 0.04}
            sample["z_m"] = index * 0.04 + sample["origin_above_road_m"]
    return rows


def graded_quality(rows):
    return evaluate_episode_quality(
        rows, expected_frames=20, settling_passed=True, collision_events=()
    )


def test_quality_gate_measures_motion_relative_to_sloping_road():
    result = graded_quality(graded_physical_rows())
    assert result["status"] == "PASS"
    assert result["metrics"]["maximum_vertical_speed_mps"]["ego"] == 0.8
    assert result["metrics"]["maximum_ground_relative_vertical_speed_mps"]["ego"] == 0.0
    assert result["metrics"]["vertical_motion_reference"] == "adjacent_ground_relative_height_over_actual_timestamp"


def test_quality_gate_rejects_fast_bounce_even_below_height_limit():
    rows = graded_physical_rows()
    rows[10]["leader"]["origin_above_road_m"] += 0.01
    result = graded_quality(rows)
    assert result["checks"]["ground_relative_height"] == "PASS"
    assert result["checks"]["vertical_motion"] == "FAIL"
    assert result["metrics"]["maximum_ground_relative_vertical_speed_mps"]["leader"] == pytest.approx(0.2)


@pytest.mark.parametrize("bad_time", [None, float("nan"), 7.45, 7.0])
def test_quality_gate_rejects_missing_nonfinite_or_nonincreasing_capture_time(bad_time):
    rows = graded_physical_rows()
    rows[10]["timestamp_s"] = bad_time
    result = graded_quality(rows)
    assert result["checks"]["finite_physics"] == "FAIL"
    assert result["checks"]["vertical_motion"] == "FAIL"


def test_quality_gate_requires_time_for_physical_geometry_and_retains_legacy_check():
    rows = graded_physical_rows()
    for row in rows:
        del row["timestamp_s"]
    assert graded_quality(rows)["checks"]["vertical_motion"] == "FAIL"
    legacy = [physical_row(index) for index in range(20)]
    result = graded_quality(legacy)
    assert result["status"] == "PASS"
    assert result["metrics"]["vertical_motion_reference"] == "legacy_absolute_world_vertical_speed"
    legacy[10]["ego"]["vertical_speed_mps"] = 0.2
    assert graded_quality(legacy)["checks"]["vertical_motion"] == "FAIL"


def test_quality_gate_does_not_bridge_missing_ground_samples():
    rows = graded_physical_rows()
    rows[10]["ego"]["origin_above_road_m"] = None
    result = graded_quality(rows)
    assert result["checks"]["ground_sample_coverage"] == "PASS"
    assert result["checks"]["vertical_motion"] == "FAIL"
    assert result["metrics"]["ground_relative_vertical_sample_coverage"]["ego"] == pytest.approx(17 / 19)


def test_quality_gate_uses_actual_interval_without_smoothing_bounce():
    rows = graded_physical_rows()
    for index, row in enumerate(rows):
        row["timestamp_s"] = 7.0 + index * 0.1
    rows[10]["leader"]["origin_above_road_m"] += 0.01
    result = graded_quality(rows)
    assert result["checks"]["vertical_motion"] == "PASS"
    assert result["metrics"]["maximum_ground_relative_vertical_speed_mps"]["leader"] == pytest.approx(0.1)
    rows[10]["leader"]["origin_above_road_m"] -= 0.03
    assert graded_quality(rows)["checks"]["vertical_motion"] == "FAIL"


def test_quality_gate_still_rejects_nonfinite_raw_world_speed():
    rows = graded_physical_rows()
    rows[10]["ego"]["vertical_speed_mps"] = float("nan")
    assert graded_quality(rows)["checks"]["finite_physics"] == "FAIL"
