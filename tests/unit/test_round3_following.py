"""Round3 Method D wiring remains causal and delegates loss to shared fallback."""

import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from leader_following.config import load_benchmark
from leader_following.control.following import FollowingController
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


def test_d_requires_qualified_neural_history_before_solver():
    with pytest.raises(ValueError, match="not qualified"):
        FollowingController(
            load_benchmark(Path("configs/benchmark.toml")), method="rtsnet_ltv_mpc"
        )


def test_d_invalid_measurement_notifies_solver_without_running_pi(monkeypatch):
    from leader_following.estimation.rtsnet_history import RTSNetHistoryAdapter
    from leader_following.models.rtsnet import RTSNet1, BoundedRTSNetSmoother

    cfg = load_benchmark(Path("configs/benchmark.toml"))
    smoother = RTSNetHistoryAdapter(
        BoundedRTSNetSmoother(RTSNet1(), lag_seconds=1.0, max_samples=256),
        config=cfg,
        checkpoint_sha256="a" * 64,
    )
    smoother.qualification_receipt_sha256 = "b" * 64
    calls = []

    class Solver:
        def __init__(self, config):
            pass

        def reset(self):
            pass

        def notify_fallback(self, command, ego):
            calls.append(command)

    monkeypatch.setitem(
        sys.modules,
        "leader_following.control.ltv_mpc",
        SimpleNamespace(LTVMPCController=Solver),
    )
    controller = FollowingController(
        cfg, method="rtsnet_ltv_mpc", history_smoother=smoother
    )

    def no_pi(*args, **kwargs):
        raise AssertionError("D must not run PI")

    controller.baseline.longitudinal.command = no_pi
    ego = EgoTelemetry(
        1,
        0.0,
        0.0,
        0.0,
        steering=0.0,
        steering_is_actual=True,
        yaw_rate_interval_s=0.05,
    )
    measurement = ObjectMeasurement(0.0, 0.0, 1, None, False, capture_frame=1)
    result = controller.step(ObjectRuntimeObservation(ego, measurement))
    assert result.used_fallback
    assert calls == [result.command]


@pytest.mark.parametrize("method", ["baseline", "classical_rts", "rtsnet_history"])
def test_round3_abc_runtime_does_not_import_osqp(monkeypatch, method):
    import builtins
    from leader_following.estimation.rtsnet_history import RTSNetHistoryAdapter
    from leader_following.models.rtsnet import RTSNet1, BoundedRTSNetSmoother

    cfg = load_benchmark(Path("configs/benchmark.toml"))
    smoother = None
    if method == "rtsnet_history":
        smoother = RTSNetHistoryAdapter(
            BoundedRTSNetSmoother(RTSNet1(), lag_seconds=1.0, max_samples=256),
            config=cfg,
            checkpoint_sha256="a" * 64,
        )
        smoother.qualification_receipt_sha256 = "b" * 64
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] == "osqp":
            raise AssertionError("A/B/C imported osqp")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    controller = FollowingController(cfg, method=method, history_smoother=smoother)
    ego = EgoTelemetry(
        1,
        0.0,
        0.0,
        0.0,
        steering=0.0,
        steering_is_actual=True,
        yaw_rate_interval_s=0.05,
    )
    result = controller.step(
        ObjectRuntimeObservation(
            ego, ObjectMeasurement(0.0, 0.0, 1, None, False, capture_frame=1)
        )
    )
    assert result.used_fallback


@pytest.mark.parametrize("error", [ValueError, AssertionError])
def test_d_association_failure_enters_shared_fallback(monkeypatch, error):
    import numpy as np
    import leader_following.control.following as following
    from leader_following.control.ltv_mpc import LTVMPCController

    controller = FollowingController(load_benchmark(Path("configs/benchmark.toml")))
    controller.mpc = LTVMPCController(load_benchmark(Path("configs/benchmark.toml")))
    controller.mpc.x_prev = np.ones(controller.mpc.nz)
    controller.mpc.y_prev = np.ones(controller.mpc.A_template.shape[0])
    controller.history_adapter = SimpleNamespace(_near_station=0.0)

    def failed(*args, **kwargs):
        raise error("association_projection_failed")

    monkeypatch.setattr(following, "compute_path_associations_and_gap", failed)
    ego = EgoTelemetry(
        1,
        0.0,
        2.0,
        0.0,
        steering=0.0,
        steering_is_actual=True,
        yaw_rate_interval_s=0.05,
    )
    estimate = SimpleNamespace(
        ego_odometry=(0.0, 0.0, 0.0),
        raw=SimpleNamespace(position_xy_m=(10.0, 0.0)),
        leader_speed_mps=2.0,
        leader_heading_rad=0.0,
    )
    decision = controller._decide_mpc(
        estimate, ego, SimpleNamespace(ready=True), None, ()
    )
    assert decision.used_fallback and decision.status == "invalid_association"
    assert controller.mpc.x_prev is None and controller.mpc.y_prev is None
