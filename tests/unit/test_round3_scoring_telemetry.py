from leader_following.sim.scoring_geometry import capture_geometry_receipt


def test_stationary_geometry_receipt_forwards_aligned_speed_only():
    route = [[0, 0], [10, 0], [20, 0]]
    positions = [[1.0, 0.0], [5.0, 0.0], [4.9974, 0.0], [9.0, 0.0]]
    assert (
        capture_geometry_receipt(
            route, positions, {"stage": "stop_go"}, ego_speed_mps=[1.0, 0.0, 0.0, 1.0]
        )["status"]
        == "PASS"
    )
    assert (
        capture_geometry_receipt(route, positions, {"stage": "stop_go"})["status"]
        == "REJECT"
    )
