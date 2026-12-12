from types import SimpleNamespace

import numpy as np
import pytest

from scripts.prepare_training_loops import fit_ring, ring_choice


def test_ring_fit_and_legal_branch_selection_reject_departing_road():
    theta = np.linspace(0, 2, 30)
    center, radius = fit_ring(
        np.c_[10 * np.cos(theta) + 3, 10 * np.sin(theta) - 2, theta * 0]
    )
    assert center == pytest.approx([3.0, -2.0])
    assert radius == pytest.approx(10.0)

    def wp(x, y):
        return SimpleNamespace(
            transform=SimpleNamespace(location=SimpleNamespace(x=x, y=y))
        )

    ring, exit_road = wp(13.0, -2.0), wp(19.0, -2.0)
    assert ring_choice([exit_road, ring], center, radius) is ring
    with pytest.raises(ValueError, match="left"):
        ring_choice([exit_road], center, radius)
    with pytest.raises(ValueError, match="feasible"):
        fit_ring(np.c_[2 * np.cos(theta), 2 * np.sin(theta), theta * 0])
