from scripts.build_daylight_route_roster import classify_route, reserve_groups
def test_route_classification_requires_turn_inside_the_capture_window():
    straight = [0.0] * 65
    outside = [0.0] * 60 + [-20.0, -40.0, -60.0, -80.0, -90.0]
    left = [0.0] * 25 + [-10.0 * n for n in range(1, 10)] + [-90.0] * 31
    assert classify_route(straight) == "straight"
    assert classify_route(outside) is None
    assert classify_route(left) == "left"
    assert classify_route([-yaw for yaw in left]) == "right"


def test_allocation_does_not_reuse_a_junction_or_an_overlapping_lane():
    routes = [
        {"kind": "left", "group": "a", "xy": [(0.0, 0.0)]},
        {"kind": "left", "group": "a", "xy": [(20.0, 0.0)]},
        {"kind": "left", "group": "b", "xy": [(4.0, 0.0)]},
        {"kind": "left", "group": "c", "xy": [(10.0, 0.0)]},
    ]
    chosen, shortages = reserve_groups(routes, {"candidate_selection": {"left": 2}})
    assert not shortages
    assert [row["group"] for row in chosen] == ["a", "c"]
