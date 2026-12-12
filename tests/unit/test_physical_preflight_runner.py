import math

import pytest

from scripts.diagnostics.run_physical_preflight import (
    preflight_cases,
    select_preflight_routes,
)


def highway():
    points = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]
    for index in range(1, 401):
        angle = index / 200.0
        points.append([100 + 200 * math.sin(angle), 200 * (1 - math.cos(angle)), 0.0])
    x, y, z = points[-1]
    points.append([x + 200 * math.cos(2), y + 200 * math.sin(2), z])
    return {
        "map": "Town04",
        "route_id": "highway",
        "xyz": points,
        "curvature": {"maximum_abs_curvature_1pm": 0.005},
    }


def test_preflight_is_bounded_and_does_not_include_heldout_maps():
    cases = preflight_cases()
    assert len(cases) == 12
    assert all(case["duration_s"] <= 45 for case in cases)
    assert {case["target_mps"] for case in cases if case["kind"] == "speed"} == {
        2.0,
        10.0,
        25.0,
        28.0,
    }
    assert {case["role"] for case in cases} == {"ego", "leader"}


def test_routes_reject_sealed_map_and_validation_corridor():
    candidate = highway()
    assert select_preflight_routes([candidate], [])["forward"]["map"] == "Town04"
    with pytest.raises(ValueError, match="No eligible"):
        select_preflight_routes([{**candidate, "map": "Town05"}], [])
    with pytest.raises(ValueError, match="No eligible"):
        select_preflight_routes([candidate], [{**candidate, "route_id": "validation"}])


def test_route_curvature_and_grade_guard_use_geometry_not_untrusted_label():
    candidate = highway()
    points = [[0, 0, 0], [600, 0, 0], [600, 100, 0]]
    with pytest.raises(ValueError, match="No eligible"):
        select_preflight_routes([{**candidate, "xyz": points}], [])
    candidate["xyz"][-1][2] = 1.0
    with pytest.raises(ValueError, match="No eligible"):
        select_preflight_routes([candidate], [])


def test_reverse_diagnostic_route_preserves_same_physical_corridor():
    candidate = highway()
    selected = select_preflight_routes([candidate], [])
    assert selected["reverse"]["xyz"] == candidate["xyz"][::-1]
    assert selected["reverse"]["diagnostic_contraflow"] is True


def test_control_capture_reads_applied_pedal_after_the_matching_tick(monkeypatch):
    from types import SimpleNamespace
    from scripts.diagnostics.run_physical_preflight import capture_tick

    state = SimpleNamespace(
        get_transform=lambda: SimpleNamespace(
            location=SimpleNamespace(x=0, y=0, z=0),
            rotation=SimpleNamespace(pitch=0, yaw=0, roll=0),
        ),
        get_velocity=lambda: SimpleNamespace(x=1, y=0, z=0, length=lambda: 1),
        get_angular_velocity=lambda: SimpleNamespace(x=0, y=0, z=0),
    )
    import sys

    monkeypatch.setitem(
        sys.modules,
        "carla",
        SimpleNamespace(VehicleWheelLocation=SimpleNamespace(FL_Wheel=0, FR_Wheel=1)),
    )
    current = {"frame": 10}
    actor = SimpleNamespace(id=1, is_active=True, get_wheel_steer_angle=lambda _: 0.0)

    def control():
        assert current["frame"] == 11
        return SimpleNamespace(throttle=0.4, brake=0.0, steer=0.0)

    actor.get_control = control

    def tick():
        current["frame"] += 1
        return current["frame"]

    snapshot = SimpleNamespace(
        frame=11, timestamp=SimpleNamespace(elapsed_seconds=1.1), find=lambda _: state
    )
    session = SimpleNamespace(
        tick=tick, world=SimpleNamespace(get_snapshot=lambda: snapshot)
    )
    row = capture_tick(session, actor, "tracking", {"throttle": 0.4})
    assert row["frame"] == 11 and row["throttle"] == 0.4
    assert row["requested_control"] == {"throttle": 0.4}


def test_reference_case_status_never_inherits_only_a_speed_pass():
    from scripts.diagnostics.run_physical_preflight import case_acceptance_status

    assert case_acceptance_status("speed", "PASS", "INSUFFICIENT") == "PASS"
    assert case_acceptance_status("reference", "PASS", "INSUFFICIENT") == "INSUFFICIENT"
    assert case_acceptance_status("reference", "PASS", "FIT") == "FIT"
    assert case_acceptance_status("reference", "FAIL", "FIT") == "FAIL"


def test_full_throttle_probe_is_explicit_observer_scenario_only():
    from scripts.diagnostics.run_physical_preflight import probe_command

    command = {"throttle": 0.65, "brake": 0.0, "steer": 0.02}
    assert probe_command(command, False) == command
    result = probe_command(command, True)
    assert result == {"throttle": 1.0, "brake": 0.0, "steer": 0.02}
    assert command["throttle"] == 0.65
    assert (
        probe_command({"throttle": 0.0, "brake": 0.8, "steer": 0.0}, True)["throttle"]
        == 0.0
    )
