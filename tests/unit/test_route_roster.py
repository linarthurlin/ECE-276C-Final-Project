import math

import pytest

from leader_following.sim.route_roster import (
    group_route_families,
    reserve_splits,
    validate_capture_scoring_geometry,
)
from scripts.prepare_route_roster import (
    classify_geometry,
    collect_candidates,
    build_receipt,
    MAP_LOAD_RPC_TIMEOUT_SECONDS,
    route_candidates,
    split_requirements,
)


def route(route_id, map_name, points, **values):
    return {
        "route_id": route_id,
        "map": map_name,
        "map_id": "Carla/Maps/" + map_name,
        "xyz": points,
        "road_lane_ids": [],
        "curvature": {},
        "seed": 0,
        "length_m": 100.0,
        "curvature_class": "curve",
        **values,
    }


def test_reverse_and_parallel_route_share_a_family():
    forward = [(float(x), 0.0, 0.0) for x in range(0, 101, 2)]
    parallel_reverse = [(float(x), 3.5, 0.0) for x in range(100, -1, -2)]

    grouped = group_route_families(
        [route("east", "Town02", forward), route("west", "Town02", parallel_reverse)]
    )

    assert grouped[0]["family_id"] == grouped[1]["family_id"]
    assert grouped[0]["route_sha256"] != grouped[1]["route_sha256"]


def test_routes_that_only_cross_at_a_junction_remain_separate_families():
    horizontal = [(float(x), 0.0, 0.0) for x in range(-50, 51, 2)]
    vertical = [(0.0, float(y), 0.0) for y in range(-50, 51, 2)]

    grouped = group_route_families(
        [
            route("horizontal", "Town03", horizontal),
            route("vertical", "Town03", vertical),
        ]
    )

    assert grouped[0]["family_id"] != grouped[1]["family_id"]


def test_reservations_keep_each_family_in_one_split_and_use_unseen_final_map():
    straight = [(float(x), 0.0, 0.0) for x in range(0, 101, 2)]
    gentle = [(float(x), float(x * x / 500), 0.0) for x in range(0, 101, 2)]
    routes = [
        route("dev", "Town01", straight, curvature_class="straight"),
        route("train-2", "Town02", gentle),
        route("train-3", "Town03", gentle),
        route("validation", "Town04", gentle),
        route("final", "Town05", straight, curvature_class="straight"),
    ]
    requirements = {
        "development": {
            "maps": ["Town01"],
            "curvature_class": "straight",
            "count": 1,
            "min_length_m": 100,
        },
        "train": {
            "maps": ["Town02", "Town03", "Town04"],
            "curvature_class": "curve",
            "count": 2,
            "distinct_maps": 2,
        },
        "validation": {
            "maps": ["Town04", "Town11"],
            "curvature_class": "curve",
            "count": 1,
        },
        "final_test": {"maps": ["Town05"], "count": 1},
    }

    reserved, shortages = reserve_splits(routes, requirements)

    assert shortages == {}
    assert {row["split"] for row in reserved} == set(requirements)
    assert {row["map"] for row in reserved if row["split"] == "final_test"} == {
        "Town05"
    }
    assert len({row["map"] for row in reserved if row["split"] == "train"}) == 2
    assert all(row["status"] == row["actual_status"] == "reserved" for row in reserved)


def test_reservations_report_shortages_without_reusing_a_family():
    points = [(float(x), 0.0, 0.0) for x in range(0, 101, 2)]
    routes = [
        route("one", "Town02", points),
        route("reverse", "Town02", list(reversed(points))),
    ]
    reserved, shortages = reserve_splits(
        routes,
        {"train": {"maps": ["Town02"], "curvature_class": "curve", "count": 2}},
    )

    assert len(reserved) == 1
    assert shortages == {"train": 1}


def test_geometry_classifier_separates_straight_curve_and_s_curve():
    straight = [(float(x), 0.0, 0.0) for x in range(101)]
    curve = [(float(x), float(x * x / 1000), 0.0) for x in range(101)]
    s_curve = [
        (float(x), float(10.0 * math.sin(2 * math.pi * x / 100)), 0.0)
        for x in range(101)
    ]

    assert classify_geometry(straight)["class"] == "straight"
    assert classify_geometry(curve)["class"] == "gentle_curve"
    assert classify_geometry(s_curve)["class"] == "s_curve"


def test_formal_roster_rejects_new_cross_split_corridor_without_relabeling_anchors():
    from scripts.prepare_formal_roster import compatible_route, expand_captures

    points = [[float(x), 0.0, 0.0] for x in range(0, 151, 2)]
    anchor = group_route_families([route("old", "Town02", points)])[0]
    anchor.update(split="train", family_id="immutable-old-family")
    candidate = route("reverse", "Town02", list(reversed(points)))
    assert compatible_route(candidate, "validation", [anchor]) is None
    accepted = compatible_route(candidate, "train", [anchor])
    assert accepted["family_id"] == "immutable-old-family"
    assert anchor["family_id"] == "immutable-old-family"
    captures = expand_captures([anchor], existing_route_ids={"old"}, target=4)
    assert len(captures) == 3
    assert len({r["collection"]["capture_id"] for r in captures}) == 3
    assert (
        len(
            {
                (
                    r["collection"]["initial_gap_m"],
                    r["collection"]["leader_speed_profile"],
                )
                for r in captures
            }
        )
        == 3
    )


def test_formal_roster_rejects_transitive_split_bridge_and_development_maps():
    from scripts.prepare_formal_roster import compatible_route

    first = route("left", "Town02", [[0.0, 0.0, 0.0], [80.0, 0.0, 0.0]], split="train")
    second = route(
        "right", "Town02", [[120.0, 0.0, 0.0], [200.0, 0.0, 0.0]], split="validation"
    )
    anchors = group_route_families([first, second])
    bridge = route("bridge", "Town02", [[40.0, 0.0, 0.0], [160.0, 0.0, 0.0]])
    assert compatible_route(bridge, "train", anchors) is None
    assert compatible_route(dict(bridge, map="Town01"), "train", []) is None
    assert compatible_route(dict(bridge, map="Town05"), "validation", []) is None


def test_default_reservations_hold_town05_for_final_test_only():
    requirements = split_requirements()

    assert requirements["development"]["maps"] == ["Town01"]
    assert requirements["train"]["maps"] == ["Town02", "Town03", "Town04"]
    assert requirements["validation"]["maps"] == ["Town04"]
    assert requirements["final_test"]["maps"] == ["Town05"]
    assert requirements["train"]["distinct_maps"] == 3
    assert MAP_LOAD_RPC_TIMEOUT_SECONDS == 120.0


def test_route_traversal_records_a_bounded_straight_route():
    class Waypoint:
        road_id, section_id, lane_id, lane_type = 1, 0, 1, "Driving"
        is_junction = False

        def __init__(self, x):
            self.s = x
            self.transform = type(
                "Transform",
                (),
                {
                    "location": type("Location", (), {"x": x, "y": 0.0, "z": 0.0})(),
                },
            )()

        def next(self, distance):
            assert distance == 2.0
            return [Waypoint(self.s + 2.0)] if self.s < 180 else []

    class Map:
        def generate_waypoints(self, spacing):
            assert spacing == 15.0
            return [Waypoint(0.0)]

    carla = type(
        "Carla", (), {"LaneType": type("LaneType", (), {"Driving": "Driving"})}
    )

    routes = route_candidates(
        Map(), carla, map_id="Carla/Maps/Town01", map_name="Town01"
    )

    assert len(routes) == 1
    assert routes[0]["length_m"] == 180.0
    assert routes[0]["curvature_class"] == "straight"
    assert routes[0]["map_id"] == "Carla/Maps/Town01"
    assert routes[0]["seed"] >= 0


def test_standstill_projection_allows_only_bounded_cumulative_rebound():
    route_points = [[float(x), 0.0, 0.0] for x in range(101)]

    accepted = validate_capture_scoring_geometry(
        route_points,
        [[10.0, 0.0], [9.9974, 0.0], [10.0, 0.0], [30.0, 0.0]],
        "straight",
        ego_speed_mps=[0.0, 0.0, 0.0, 1.0],
    )
    assert accepted["scoring_start_m"] == 10.0
    assert accepted["scoring_end_m"] == 30.0

    with pytest.raises(ValueError, match="stations move backward"):
        validate_capture_scoring_geometry(
            route_points,
            [[10.0, 0.0], [9.985, 0.0], [30.0, 0.0]],
            "straight",
            ego_speed_mps=[0.0, 0.0, 1.0],
        )

    with pytest.raises(ValueError, match="stations move backward"):
        validate_capture_scoring_geometry(
            route_points,
            [[10.0, 0.0], [9.996, 0.0], [9.989, 0.0], [30.0, 0.0]],
            "straight",
            ego_speed_mps=[0.0, 0.0, 0.0, 1.0],
        )


def test_moving_projection_keeps_strict_backward_tolerance():
    route_points = [[float(x), 0.0, 0.0] for x in range(101)]
    with pytest.raises(ValueError, match="stations move backward"):
        validate_capture_scoring_geometry(
            route_points,
            [[10.0, 0.0], [9.998, 0.0]],
            "straight",
            ego_speed_mps=[0.0, 1.0],
        )


def test_geometry_only_projection_keeps_strict_backward_tolerance():
    route_points = [[float(x), 0.0, 0.0] for x in range(101)]
    with pytest.raises(ValueError, match="stations move backward"):
        validate_capture_scoring_geometry(
            route_points, [[10.0, 0.0], [9.998, 0.0]], "straight"
        )


def test_map_inventory_loads_only_requested_base_maps_serially():
    class Map:
        def generate_waypoints(self, spacing):
            return []

    class Client:
        def __init__(self):
            self.loaded = []

        def load_world(self, map_id):
            self.loaded.append(map_id)
            return type("World", (), {"get_map": lambda self: Map()})()

    client = Client()
    available = [
        "Carla/Maps/Town01",
        "Carla/Maps/Town01_Opt",
        "Carla/Maps/Town02",
        "Carla/Maps/Town03",
        "Carla/Maps/Town04",
        "Carla/Maps/Town05",
        "Carla/Maps/Town06",
    ]
    carla = type(
        "Carla", (), {"LaneType": type("LaneType", (), {"Driving": "Driving"})}
    )

    routes = collect_candidates(client, available, carla)

    assert routes == []
    assert client.loaded == ["Town01", "Town02", "Town03", "Town04", "Town05"]


def test_receipt_contains_hashes_reservations_and_no_capture_status(tmp_path):
    straight = [(float(x), 0.0, 0.0) for x in range(0, 101, 2)]
    curve = [(float(x), float(x * x / 500), 0.0) for x in range(0, 101, 2)]
    validation = [(float(x), 200.0, 0.0) for x in range(0, 101, 2)]
    maps_receipt = tmp_path / "maps.json"
    benchmark = tmp_path / "benchmark.toml"
    maps_receipt.write_text('{"available_maps": ["Town01"]}', encoding="utf-8")
    benchmark.write_text("benchmark = true\n", encoding="utf-8")
    routes = [
        route("dev", "Town01", straight, curvature_class="straight"),
        route("train-2", "Town02", curve, curvature_class="gentle_curve"),
        route("train-3", "Town03", curve, curvature_class="s_curve"),
        route("train-4", "Town04", curve, curvature_class="gentle_curve"),
        route("validation", "Town04", validation, curvature_class="straight"),
        route("final", "Town05", straight, curvature_class="straight"),
    ]

    receipt = build_receipt(
        routes,
        ["Carla/Maps/Town01"],
        maps_receipt_path=maps_receipt,
        benchmark_path=benchmark,
    )

    assert receipt["schema_version"] == 1
    assert receipt["status"] == "reserved"
    assert receipt["capture_started"] is False
    assert receipt["variant_generation_started"] is False
    assert receipt["scored_data_read"] is False
    assert receipt["source_hashes"]["benchmark_sha256"]
    assert {row["split"] for row in receipt["reservations"]} == {
        "development",
        "train",
        "validation",
        "final_test",
    }
    assert all(
        {
            "route_id",
            "map",
            "map_id",
            "split",
            "family_id",
            "xyz",
            "route_sha256",
            "curvature",
            "seed",
            "actual_status",
        }.issubset(row)
        for row in receipt["reservations"]
    )
