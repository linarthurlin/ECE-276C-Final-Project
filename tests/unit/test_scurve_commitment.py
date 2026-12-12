"""Spatial sealing regressions on causal 20 Hz synthetic observations."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leader_following.config import load_benchmark
from leader_following.control.baseline import HistoryConfig
from leader_following.control.live_history import LiveHistoryAdapter
from leader_following.estimation.history_smoothing import RawLeaderObservation
from leader_following.estimation.object_state import ObjectEstimate
from leader_following.runtime import EgoTelemetry


def settings(*, advance=4.5, maximum=1024):
    config = load_benchmark(Path("configs/benchmark.toml"))
    config["history"].update(
        min_seal_advance_m=advance,
        min_seal_knots=4,
        max_path_samples=maximum,
    )
    return config


def live(config, strategy="raw_matched", smoother=None):
    return LiveHistoryAdapter(
        strategy,
        config,
        history_config=HistoryConfig(max_points=100, area_threshold_m2=1e-4),
        preview_time_s=0.4,
        projection_radius_m=20.0,
        backward_retention_m=200.0,
        smoother=smoother,
    )


def curve(x):
    return 2.0 * np.sin(x / 12.0)


def source(length=401):
    """5 m/s, 20 Hz, 100 m longitudinal span with 3 cm XY noise."""
    noise = np.random.default_rng(276).normal(0.0, 0.03, (length, 2))
    for frame in range(length):
        x = frame * 0.25
        timestamp = frame * 0.05
        raw = RawLeaderObservation(
            timestamp, tuple(np.array((x, curve(x))) + noise[frame]), 0, 1
        )
        ego_x = max(0.0, x - 8.0)
        estimate = ObjectEstimate(
            raw, (ego_x, curve(ego_x), 0.0), None, 5.0, 0.0, True, ""
        )
        yield estimate, EgoTelemetry(frame, timestamp, 5.0, 0.0, 0.0)


def record_freezes(adapter, monkeypatch):
    """Record the real reduced support before each actual publication."""
    records = []
    freeze = adapter.path.freeze

    def observed_freeze(guard):
        path = adapter.path
        start = 0.0 if path.anchor is None else path.anchor.station_m
        points = np.asarray(path.reduced_points)
        stations = start + np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        count = np.count_nonzero(stations <= guard + 1e-9)
        capacity = len(path._points) >= path.max_samples - 16
        before = len(path.published)
        result = freeze(guard)
        if len(path.published) > before:
            records.append((count, capacity, path.published[-1]))
        return result

    monkeypatch.setattr(adapter.path, "freeze", observed_freeze)
    return records


@pytest.mark.parametrize("strategy", ["raw_matched", "classical_rts"])
def test_100m_scurve_seals_spatial_cubic_prefixes_instead_of_every_tick(strategy, monkeypatch):
    adapter = live(settings(), strategy)
    records = record_freezes(adapter, monkeypatch)
    ready = 0
    committed = []
    for estimate, ego in source():
        ready += adapter.update(estimate, ego, dt=0.05).ready
        committed.extend(p.timestamp_s for p in adapter.diagnostics.committed_points)

    assert ready > 350
    assert not adapter._failed_reason
    assert 10 <= len(adapter.path.segments) <= 25
    assert records
    for count, capacity, segment in records:
        assert not capacity
        assert count >= 4
        assert np.any(segment.coefficients[2:] != 0.0)
    assert len(committed) == len(set(committed))
    assert adapter.commitment_watermark_s > 18.0


def test_delayed_sealing_still_commits_and_locks_measurements_each_tick():
    adapter = live(settings(advance=1000.0))
    saved = {}
    watermarks = []
    for estimate, ego in source(90):
        adapter.update(estimate, ego, dt=0.05)
        assert adapter.commitment._decision == estimate.raw.timestamp_s
        watermarks.append(adapter.commitment_watermark_s)
        for timestamp, position in saved.items():
            assert adapter.path._fixed[timestamp] == position
        saved.update(adapter.path._fixed)
    assert not adapter.path.published
    assert len(saved) > 60
    assert watermarks[-1] > watermarks[40]


def test_long_straight_tail_waits_for_four_reduced_knots():
    adapter = live(settings())
    for estimate, ego in source(90):
        raw = replace(estimate.raw, position_xy_m=(ego.frame * 0.25, 0.0))
        estimate = replace(estimate, raw=raw, ego_odometry=(max(0.0, ego.frame * 0.25 - 8.0), 0.0, 0.0))
        adapter.update(estimate, ego, dt=0.05)
    assert adapter.readiness.ready
    assert len(adapter.path.reduced_points) == 2
    assert adapter.path.segments[-1].stop > 20.0
    assert not adapter.path.published


def test_300_tick_standstill_fits_real_configured_path_capacity():
    adapter = live(settings())
    for estimate, ego in source(90):
        adapter.update(estimate, ego, dt=0.05)
    rng = np.random.default_rng(277)
    for frame in range(90, 390):
        timestamp = frame * 0.05
        position = (22.25 + rng.normal(0.0, 0.03), curve(22.25) + rng.normal(0.0, 0.03))
        raw = RawLeaderObservation(timestamp, position, 0, 1)
        estimate = ObjectEstimate(raw, (14.25, curve(14.25), 0.0), None, 0.0, 0.0, True, "")
        adapter.update(estimate, EgoTelemetry(frame, timestamp, 0.0, 0.0, 0.0), dt=0.05)
        assert not adapter._failed_reason
        assert len(adapter.path._points) < adapter.path.max_samples


def test_capacity_flush_bypasses_spatial_gate_when_guard_can_advance(monkeypatch):
    adapter = live(settings(advance=1000.0, maximum=64))
    records = record_freezes(adapter, monkeypatch)
    sizes = []
    for frame in range(300):
        timestamp = frame * 0.05
        # Tiny positive motion, not exact zero guard advance: freeze can remove
        # a supported prefix here. Exact stationarity at arbitrary tiny capacity
        # cannot be solved by the capacity OR without discarding protected data.
        position = (frame * 0.001, 0.0002 * np.sin(frame))
        raw = RawLeaderObservation(timestamp, position, 0, 1)
        estimate = ObjectEstimate(raw, (*position, 0.0), None, 0.0, 0.0, True, "")
        adapter.update(estimate, EgoTelemetry(frame, timestamp, 0.0, 0.0, 0.0), dt=0.05)
        assert not adapter._failed_reason
        sizes.append(len(adapter.path._points))
    assert len(records) >= 5
    assert all(capacity for _, capacity, _ in records)
    assert max(sizes) < 64
    assert any(after < before for before, after in zip(sizes, sizes[1:]))


def test_method_d_uses_identical_learned_history_strategy():
    from leader_following.estimation.rtsnet_history import RTSNetHistoryAdapter
    from leader_following.models.rtsnet import BoundedRTSNetSmoother, RTSNet1

    config = settings()
    classical = live(config, "classical_rts")
    smoother = RTSNetHistoryAdapter(
        BoundedRTSNetSmoother(RTSNet1().eval(), lag_seconds=1.0, max_samples=256),
        config=config,
        checkpoint_sha256="a" * 64,
    )
    adapter = live(config, "rtsnet_ltv_mpc", smoother)
    assert adapter.strategy == "rtsnet_history"
    assert adapter.nominal_lag_s == classical.nominal_lag_s
    assert adapter.update(*next(source()), dt=0.05).ready is False


def test_spatial_sealing_preserves_actual_neural_predictions_bit_for_bit():
    """Real neural inference parity, using deterministic untrained weights.

    This checks scheduling/input independence, not trained-model fidelity.
    """
    import torch

    from leader_following.estimation.rtsnet_history import RTSNetHistoryAdapter
    from leader_following.models.rtsnet import BoundedRTSNetSmoother, RTSNet1

    torch.manual_seed(276)
    weights = RTSNet1().eval()
    config = settings()

    def neural():
        return RTSNetHistoryAdapter(
            BoundedRTSNetSmoother(deepcopy(weights), lag_seconds=1.0, max_samples=256),
            config=config,
            checkpoint_sha256="a" * 64,
        )

    direct, integrated = neural(), neural()
    adapter = live(config, "rtsnet_history", integrated)
    for estimate, ego in source(100):
        # Include a genuine missing input and a new acquisition, never a fake prediction.
        if ego.frame == 40:
            estimate = replace(estimate, raw=replace(estimate.raw, position_xy_m=None), valid=False)
        if ego.frame >= 70:
            estimate = replace(estimate, raw=replace(estimate.raw, acquisition_id=1))
        expected = direct.update(estimate.raw)
        adapter.update(estimate, ego, dt=0.05)
        actual = integrated.neural.retained
        assert direct.metadata["status"] == integrated.metadata["status"] == "rtsnet"
        assert len(expected) == len(actual)
        for wanted, observed in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(wanted.filtered_state, observed.filtered_state)
            np.testing.assert_array_equal(wanted.smoothed_state, observed.smoothed_state)
        assert direct.released == integrated.released
