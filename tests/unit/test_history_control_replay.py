"""Fixed-ego diagnostics are causal and cannot claim closed-loop benefit."""

from pathlib import Path

from leader_following.config import load_benchmark
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement
from scripts.diagnostics.diagnose_history_control import replay_observations


def observations(count=32, speed=1.0):
    result = []
    for i in range(count):
        t = i * 0.2
        measurement = ObjectMeasurement(
            t,
            t,
            1,
            (2.0, 0.02 * (-1) ** i),
            True,
            "ego_actor_origin_xy_left",
            "leader_actor_origin",
            "",
            i,
        )
        result.append(
            ObjectRuntimeObservation(EgoTelemetry(i, t, speed, 0.0, 0.0, yaw_rate_interval_s=0.2, steering_is_actual=True), measurement)
        )
    return result


def replay(rows, **kwargs):
    return replay_observations(
        rows,
        load_benchmark(Path("configs/benchmark.toml")),
        lag_seconds=0.6,
        acquisition_timeout_s=4.0,
        association_distance_m=0.25,
        **kwargs,
    )


def test_replay_retains_mutable_tail_and_produces_shared_control_diagnostics():
    report = replay(observations())
    assert report["closed_loop"] is False
    for arm in ("raw_matched", "kf_matched", "rts_matched"):
        rows = report["arms"][arm]
        assert any(r["status"] == "supported" for r in rows)
        assert any(r["baseline_request"] is not None for r in rows)
        assert rows[-1]["mutable_observed_points"] > 0
        assert len(rows) == 32
    for rows in zip(*report["arms"].values(), strict=True):
        assert len({r["shared_latest_speed_mps"] for r in rows}) == 1


def test_future_observations_and_oracle_labels_cannot_change_prefix_outputs():
    source = observations()
    oracle = {row.ego.timestamp: (row.ego.timestamp + 2.0, 0.0) for row in source}
    prefix = replay(source[:20], oracle_positions=oracle)
    changed = dict(oracle)
    for t in changed:
        if t > source[19].ego.timestamp:
            changed[t] = (1000.0, 1000.0)
    full = replay(source, oracle_positions=changed)
    for arm in prefix["arms"]:
        assert prefix["arms"][arm] == full["arms"][arm][:20]


def test_stationary_ego_cannot_acquire_unobserved_ingress_by_braking_forever():
    report = replay(observations(speed=0.0))
    for rows in report["arms"].values():
        assert not any(r["status"] == "supported" for r in rows)
        assert rows[-1]["status"] == "acquisition_failure"
        assert all(r["baseline_request"] is None for r in rows)
