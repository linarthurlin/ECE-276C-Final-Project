from leader_following.sim.scoring_geometry import capture_geometry_receipt
from leader_following.sim.route_roster import _scoring_geometry


def test_capture_receipt_rejects_bad_or_missing_labels_without_retagging():
    route = [[0, 0], [10, 0], [20, 0]]
    for spec in ({}, {"stage": "s_curve"}, {"stage": "sharp_turn"}, {"stage": "dynamic_speed"}):
        receipt = capture_geometry_receipt(route, [[1, 0], [5, 0], [9, 0]], spec)
        assert receipt["status"] == "REJECT"
        assert "REJECT" in receipt["reason"]


def test_capture_receipt_handles_stop_go_and_declared_dynamic_geometry():
    route = [[0, 0], [10, 0], [20, 0]]
    for spec in ({"stage": "stop_go"}, {"stage": "dynamic_speed", "geometry_class": "straight"}):
        receipt = capture_geometry_receipt(route, [[1, 0], [5, 0], [5, 0], [9, 0]], spec)
        assert receipt["status"] == "PASS"
        assert receipt["class"] == "straight"


def test_capture_receipt_requires_complete_planned_support():
    receipt = capture_geometry_receipt(
        [[0, 0], [10, 0], [20, 0]], [[1, 0], [5, 0]],
        {"geometry_class": "straight", "geometry_plan": {"target_support_m": [2, 8]}},
    )
    assert receipt["status"] == "REJECT"
    assert "complete target" in receipt["reason"]


def test_capture_receipt_rejects_conflicting_declared_geometry():
    receipt = capture_geometry_receipt(
        [[0, 0], [10, 0]], [[1, 0], [5, 0]],
        {"stage": "s_curve", "geometry_class": "straight"},
    )
    assert receipt["status"] == "REJECT"


def test_new_nonstraight_capture_requires_declared_complete_maneuver_support():
    receipt = capture_geometry_receipt(
        [[0, 0], [10, 0], [20, 1]], [[1, 0], [5, 0]], {"stage": "gentle_curve"},
    )
    assert receipt["status"] == "REJECT"
    assert "target support" in receipt["reason"]


def test_receipt_resynchronizes_pre_tick_driver_hint_to_actual_capture_position():
    receipt = capture_geometry_receipt(
        [[0, 0], [2, 0], [4, 0], [6, 0]], [[0.9, 0], [2.3, 0]],
        {"geometry_class": "straight"}, route_index_hints=[0, 0],
    )
    assert receipt["status"] == "PASS"
    assert receipt["scoring_end_m"] == 2.3


def test_stop_go_micrometre_jitter_does_not_define_observed_turns():
    observed = [[0, 0], [1, 0], [1.000001, 0], [1, .000001],
                [.999999, 0], [1, 0], [2, 0]]
    receipt = capture_geometry_receipt(
        [[0, 0], [1, 0], [2, 0]], observed, {"geometry_class": "straight"},
    )
    assert receipt["status"] == "PASS"
    assert receipt["class"] == "straight"
    assert receipt["observed_geometry_resolution_m"] == .01
    assert receipt["observed_geometry_retained_points"] == 3
    assert receipt["observed_geometry_input_points"] == len(observed)


def test_spatial_classification_preserves_real_s_curve_and_sharp_turn():
    for kind, route in (
        ("s_curve", [[0, 0], [1, 0], [2, 1], [3, 0], [4, 0]]),
        ("sharp_turn", [[0, 0], [1, 0], [2, 1]]),
    ):
        support = _scoring_geometry(route)["target_support_m"]
        receipt = capture_geometry_receipt(
            route, route,
            {"geometry_class": kind, "geometry_plan": {"target_support_m": support}},
        )
        assert receipt["status"] == "PASS"
        assert receipt["class"] == kind
        assert receipt["observed_geometry_retained_points"] == len(route)


def test_subcentimetre_backward_motion_is_rejected_before_spatial_classification():
    receipt = capture_geometry_receipt(
        [[0, 0], [1, 0], [2, 0]],
        [[0, 0], [1, 0], [.998, 0], [2, 0]],
        {"geometry_class": "straight"},
    )
    assert receipt["status"] == "REJECT"
    assert "move backward" in receipt["reason"]


def test_stationary_capture_below_geometry_resolution_is_rejected():
    receipt = capture_geometry_receipt(
        [[0, 0], [1, 0], [2, 0]],
        [[.5, 0], [.5001, 0], [.5002, .000001], [.5003, 0]],
        {"geometry_class": "straight"},
    )
    assert receipt["status"] == "REJECT"
    assert "1 cm" in receipt["reason"]


def test_resolved_final_sharp_turn_survives_trailing_stop_jitter():
    route = [[0, 0], [1, 0], [1, .02], [1, .04]]
    observed = [*route, [1.000001, .04], [1, .040001], [.999999, .04]]
    support = _scoring_geometry(route)["target_support_m"]
    receipt = capture_geometry_receipt(
        route, observed,
        {"geometry_class": "sharp_turn", "geometry_plan": {"target_support_m": support}},
    )
    assert receipt["status"] == "PASS"
    assert receipt["class"] == "sharp_turn"
    assert receipt["observed_geometry_retained_points"] == len(route)
