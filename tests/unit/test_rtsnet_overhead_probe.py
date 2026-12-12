"""Check the diagnostic conversion intervention at causal stream boundaries."""

from copy import deepcopy

import pytest
import torch

from leader_following.models.rtsnet import BoundedRTSNetSmoother, RTSNet1
from scripts.diagnostics.profile_rtsnet_overhead import packed_conversion


@pytest.mark.parametrize("inference_mode", [False, True])
def test_packed_conversion_preserves_releases_missing_and_segment_resets(
    monkeypatch, inference_mode
):
    torch.manual_seed(276)
    model = RTSNet1().eval()
    other = deepcopy(model)
    events = [
        (0.0, None, (0, "a", 0)),
        (0.05, (3.0, 1.0), (0, "a", 0)),
        (0.1, (3.1, 1.1), (0, "a", 0)),
        (0.17, None, (0, "a", 0)),
        (0.24, (3.3, 1.2), (0, "a", 0)),
        (0.31, None, (0, "a", 0)),
        (0.4, (4.0, 1.1), (0, "a", 0)),
        (0.45, None, (0, "b", 1)),
        (0.5, (5.0, 0.9), (0, "b", 1)),
        (0.56, (5.1, 0.8), (0, "b", 1)),
        (0.0, (1.0, 0.0), (1, "b", 1)),
        (0.08, None, (1, "b", 1)),
        (0.19, (1.2, 0.1), (1, "b", 1)),
    ]

    def trace(network):
        smoother = BoundedRTSNetSmoother(network, lag_seconds=0.15, max_samples=3)
        result = []
        context = torch.inference_mode() if inference_mode else torch.no_grad()
        with context:
            for timestamp, position, segment in events:
                retained = smoother.update(timestamp, position, segment=segment)
                result.append((smoother.released, retained))
        return result

    expected = trace(model)
    monkeypatch.setattr(BoundedRTSNetSmoother, "_smooth_window", packed_conversion)
    assert trace(other) == expected
    assert any(released for released, _ in expected)
    assert expected[7] == ((), ())
    assert len(expected[10][1]) == 1
