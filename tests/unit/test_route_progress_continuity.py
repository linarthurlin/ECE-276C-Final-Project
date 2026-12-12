"""Observer-only route progress must not jump to a spatially repeated lap."""
import numpy as np
import pytest
from leader_following.sim.pilot_metrics import _route_metrics


def test_scored_progress_uses_warmup_continuity_on_repeated_road():
    route = [[0, 0], [10, 0], [10, 10], [0, 10], [0, .001], [10, .001], [10, 10.001]]
    warmup = np.array([[0., 0.], [2., 0.], [4., 0.]])
    scoring = np.array([[5., .001], [7., .001], [9., .001]])
    offsets, progress, travel = _route_metrics(route, scoring, pre_roll_ego=warmup)
    assert progress == pytest.approx(4.)
    assert travel == pytest.approx(4.)
    assert max(offsets) <= .001 + 1e-10


def test_legacy_straight_progress_is_preserved():
    _, progress, travel = _route_metrics([[0, 0], [100, 0]], np.array([[20., 0], [21., 0], [22., 0]]))
    assert progress == pytest.approx(2.)
    assert travel == pytest.approx(2.)
