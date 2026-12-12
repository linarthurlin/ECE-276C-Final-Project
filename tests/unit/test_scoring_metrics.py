import numpy as np
import pytest
from leader_following.sim.pilot_metrics import _scoring_rows, _route_metrics


def test_metrics_select_scoring_rows_and_ignore_pre_roll():
    rows = [
        {"phase": "pre_roll", "frame": 1},
        {"phase": "pre_roll", "frame": 2},
        {"phase": "scoring", "frame": 3},
    ]

    assert _scoring_rows(rows) == [{"phase": "scoring", "frame": 3}]


def test_legacy_archives_without_phase_keep_all_rows_scored():
    rows = [{"frame": 1}, {"phase": "scoring", "frame": 2}]

    assert _scoring_rows(rows) == rows


def test_route_progress_excludes_lateral_travel_and_backward_oscillation():
    route = [(0.0, 0.0), (30.0, 0.0)]
    ego = np.array([(10.0, 0.0), (11.0, 0.0), (10.0, 0.0), (12.0, 0.0), (12.0, 1.0)])
    offsets, progress, travel = _route_metrics(route, ego)
    assert progress == pytest.approx(2.0)
    assert travel == pytest.approx(5.0)
    assert offsets[-1] == pytest.approx(1.0)
