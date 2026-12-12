import hashlib
import json
import shutil
import time
from pathlib import Path

import pytest
import torch

from leader_following.estimation.history_smoothing import (
    CVHistorySmoother,
    HistoryEstimate,
    RawLeaderObservation,
)
from leader_following.estimation.rtsnet_history import (
    ARCHITECTURE,
    OBSERVATION_ORDER,
    STATE_ORDER,
    RTSNetHistoryAdapter,
    load_rtsnet_history,
)
from leader_following.models.rtsnet import BoundedRTSNetSmoother, RTSNet1


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "benchmark.toml"


def config():
    import tomllib

    with CONFIG_PATH.open("rb") as stream:
        return tomllib.load(stream)


def observation(timestamp, xy, *, epoch=0, target="lead", acquisition=1):
    return RawLeaderObservation(timestamp, xy, epoch, target, acquisition)


def adapter(*, lag=0.1, maximum=3, model=None, deadline=None):
    settings = config()
    settings["history"]["lag_seconds"] = lag
    settings["history"]["max_samples"] = maximum
    neural = model or BoundedRTSNetSmoother(
        RTSNet1(),
        lag_seconds=lag,
        max_samples=maximum,
    )
    return RTSNetHistoryAdapter(
        neural,
        config=settings,
        checkpoint_sha256="a" * 64,
        deadline_s=deadline,
    )


def test_adapter_emits_shared_history_estimates_and_fallback_consumes_once():
    model = adapter()
    raw = [observation(i * 0.1, (i * 0.2, i * -0.05)) for i in range(5)]
    for row in raw:
        retained = model.update(row)
        assert all(isinstance(estimate, HistoryEstimate) for estimate in retained)
        assert all(len(estimate.smoothed_state) == 4 for estimate in retained)
        assert model.metadata["status"] == "rtsnet"
    expected = CVHistorySmoother(
        model.lag_seconds,
        config()["estimation"]["acceleration_spectral_density"],
        ((0.25, 0.0), (0.0, 0.04)),
        config()["estimation"]["initial_velocity_variance"],
        model.max_samples,
    )
    for row in raw:
        expected.update(row)
    assert model.fallback._timestamp == expected._timestamp
    assert model.fallback._last.observation == raw[-1]


def test_missing_observations_reset_and_segment_boundaries_are_preserved():
    model = adapter(lag=10.0)
    assert model.update(observation(0.0, None)) == ()
    first = model.update(observation(0.1, (1.0, 2.0)))
    assert first[0].observation_backed is True
    predicted = model.update(observation(0.2, None))
    assert len(predicted) == 2
    assert predicted[-1].observation_backed is False
    assert all(row.odometry_epoch == 0 and row.target_id == "lead" for row in predicted)

    switched = model.update(observation(0.0, (8.0, 9.0), epoch=1, target="other"))
    assert len(switched) == 1
    assert switched[0].timestamp_s == 0.0
    assert switched[0].odometry_epoch == 1
    assert switched[0].target_id == "other"

    model.reset()
    assert model.neural.retained == ()
    assert model.fallback._timestamp is None
    assert model.released == ()


class BrokenSmoother:
    lag_seconds = 0.1
    max_samples = 3

    def __init__(self, *, failure="exception", delay=0.0):
        self.failure = failure
        self.delay = delay
        self.released = ()
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1
        self.released = ()

    def update(self, timestamp_s, position_xy_m, *, segment):
        if self.delay:
            time.sleep(self.delay)
        if self.failure == "exception":
            raise RuntimeError("model failure")
        return (
            type(
                "BadEstimate",
                (),
                {
                    "timestamp_s": timestamp_s,
                    "filtered_state": (
                        (float("nan"), 0.0, 0.0, 0.0)
                        if self.failure == "nonfinite"
                        else (0.0, 0.0, 0.0, 0.0)
                    ),
                    "smoothed_state": (0.0, 0.0, 0.0, 0.0),
                    "observation_backed": True,
                    "segment": segment,
                },
            )(),
        )


def test_fallback_retained_and_released_are_disjoint_during_eviction():
    model = adapter(model=BrokenSmoother())
    released = []
    for i in range(8):
        retained = model.update(observation(i * 0.1, (i * 0.2, 0.0)))
        current_times = {row.timestamp_s for row in retained}
        assert current_times.isdisjoint(row.timestamp_s for row in model.released)
        released.extend(row.timestamp_s for row in model.released)
    assert released
    assert len(set(released)) == len(released)


def test_finite_late_update_recovers_next_sample_without_relaxing_deadline():
    neural = BrokenSmoother(failure="none", delay=0.02)
    model = adapter(model=neural, deadline=0.01)
    model.update(observation(0.0, (0.0, 0.0)))
    assert model.metadata["status"] == "fallback"
    assert model.metadata["reason"] == "update_deadline_exceeded"
    neural.delay = 0.0
    model.update(observation(0.1, (0.1, 0.0)))
    assert model.metadata["status"] == "rtsnet"


@pytest.mark.parametrize(
    "failure,delay,deadline,reason",
    [
        ("exception", 0.0, None, "neural_error:RuntimeError"),
        ("nonfinite", 0.0, None, "neural_error:ValueError"),
        ("exception", 0.02, 0.001, "neural_error:RuntimeError"),
    ],
)
def test_neural_errors_and_late_updates_use_parallel_cv_and_latch(
    failure, delay, deadline, reason
):
    broken = BrokenSmoother(failure=failure, delay=delay)
    if failure == "exception" and delay:
        broken.failure = "none"
    model = adapter(model=broken, deadline=deadline)
    one = observation(0.0, (0.0, 0.0))
    first = model.update(one)
    assert len(first) == 1
    assert first[0].smoothed_state == (0.0, 0.0, 0.0, 0.0)
    assert model.metadata["status"] == "fallback"
    expected_reason = "update_deadline_exceeded" if delay else reason
    assert model.metadata["reason"] == expected_reason
    assert len(model.update(observation(0.1, (0.1, 0.0)))) == 2
    assert model.metadata["reason"] == expected_reason

    model.update(observation(0.0, (1.0, 1.0), epoch=2))
    assert model.metadata["status"] == "fallback"
    assert model.metadata["reason"] == expected_reason
    assert broken.reset_count >= 2


def _write_qualified_checkpoint(tmp_path):
    import leader_following.models.rtsnet as source_module

    checkpoint = tmp_path / "rtsnet.pt"
    source_config = tmp_path / "benchmark.toml"
    shutil.copyfile(CONFIG_PATH, source_config)
    settings = config()
    model = RTSNet1()
    torch.save(
        {
            "architecture": ARCHITECTURE,
            "state_order": list(STATE_ORDER),
            "observation_order": list(OBSERVATION_ORDER),
            "lag_seconds": float(settings["history"]["lag_seconds"]),
            "max_samples": int(settings["history"]["max_samples"]),
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = {
        "status": "PASS",
        "checks": {"fidelity": "PASS", "validation": "PASS", "provenance": "PASS"},
        "checkpoint_sha256": digest(checkpoint),
        "config_sha256": digest(source_config),
        "model_source_sha256": digest(Path(source_module.__file__)),
    }
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    return checkpoint, receipt_path, source_config, settings


def test_loader_requires_receipt_hashes_gates_and_loads_weights_only_cpu(tmp_path):
    checkpoint, receipt_path, source_config, settings = _write_qualified_checkpoint(
        tmp_path
    )
    loaded = load_rtsnet_history(checkpoint, receipt_path, settings, source_config)
    assert loaded.metadata["device"] == "cpu"
    assert (
        loaded.metadata["checkpoint_sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    assert loaded.update(observation(0.0, (0.0, 0.0)))

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["checkpoint_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        load_rtsnet_history(checkpoint, receipt_path, settings, source_config)


def test_loader_rejects_unqualified_or_incomplete_receipt(tmp_path):
    checkpoint, receipt_path, source_config, settings = _write_qualified_checkpoint(
        tmp_path
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["checks"]["fidelity"] = "FAIL"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="fidelity"):
        load_rtsnet_history(checkpoint, receipt_path, settings, source_config)


def test_checkpoint_window_must_match_shared_history_config(tmp_path):
    checkpoint, receipt_path, source_config, settings = _write_qualified_checkpoint(
        tmp_path
    )
    settings["history"]["max_samples"] += 1
    with pytest.raises(ValueError, match="history.max_samples"):
        load_rtsnet_history(checkpoint, receipt_path, settings, source_config)


def test_loader_binds_frozen_adjacent_config_and_allows_round3_runtime(tmp_path):
    checkpoint, receipt_path, source_config, settings = _write_qualified_checkpoint(
        tmp_path
    )
    frozen = checkpoint.with_name("config.toml")
    frozen.write_bytes(source_config.read_bytes())
    source_config.write_bytes(source_config.read_bytes() + b"\n# runtime only\n")
    settings["controller"]["ltv_mpc"] = {"horizon_steps": 30}
    settings["research"]["official_methods"] = [
        "baseline",
        "classical_rts",
        "rtsnet_history",
        "rtsnet_ltv_mpc",
    ]
    reference = load_rtsnet_history(checkpoint, receipt_path, config(), frozen)
    loaded = load_rtsnet_history(checkpoint, receipt_path, settings, source_config)
    for i in range(5):
        row = observation(i * 0.05, (i * 0.1, i * -0.02))
        assert loaded.update(row) == reference.update(row)
    assert (
        hashlib.sha256(frozen.read_bytes()).hexdigest()
        == json.loads(receipt_path.read_text(encoding="utf-8"))["config_sha256"]
    )


def test_loader_rejects_changed_coupled_settings_even_with_matching_runtime_hash(
    tmp_path,
):
    checkpoint, receipt_path, source_config, settings = _write_qualified_checkpoint(
        tmp_path
    )
    checkpoint.with_name("config.toml").write_bytes(source_config.read_bytes())
    settings["estimation"]["measurement_variance_x"] += 0.01
    with pytest.raises(ValueError, match="config"):
        load_rtsnet_history(checkpoint, receipt_path, settings, source_config)


def test_loader_never_accepts_runtime_hash_in_place_of_adjacent_frozen_hash(tmp_path):
    checkpoint, receipt_path, source_config, settings = _write_qualified_checkpoint(
        tmp_path
    )
    checkpoint.with_name("config.toml").write_bytes(
        source_config.read_bytes() + b"\n# tamper\n"
    )
    with pytest.raises(ValueError, match="config_sha256"):
        load_rtsnet_history(checkpoint, receipt_path, settings, source_config)
