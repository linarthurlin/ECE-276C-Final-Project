"""Retained actuation and geometric clearance checks after sensor migration."""

import numpy as np
import pytest


def test_actuation_cases_measure_two_speeds_and_both_signs():
    from scripts.diagnostics.characterize_daylight_actuation import actuation_cases

    cases = actuation_cases()
    assert {
        (case.initial_speed_mps, case.steering_rad)
        for case in cases
        if case.steering_rad
    } == {
        (speed, steering) for speed in (2.0, 4.0) for steering in (-0.2, -0.1, 0.1, 0.2)
    }
    assert [
        (case.initial_speed_mps, case.acceleration_mps2)
        for case in cases
        if case.acceleration_mps2
    ] == [(2.0, -2.0), (4.0, -2.0)]


def test_realized_body_clearance_accounts_for_width_and_yaw():
    from leader_following.sim.pilot_metrics import signed_body_clearance

    box = (0.0, 0.0, 0.0, 2.0, 1.0)
    assert signed_body_clearance(box, (5.0, 0.0, 0.0, 2.0, 1.0)) == pytest.approx(1.0)
    assert signed_body_clearance(box, (0.0, 3.0, 0.0, 2.0, 1.0)) == pytest.approx(1.0)
    assert signed_body_clearance(box, (0.0, 3.0, np.pi / 2, 2.0, 1.0)) == pytest.approx(
        0.0
    )
    assert signed_body_clearance(box, (3.0, 0.0, 0.0, 2.0, 1.0)) < 0
