"""Round 3 mathematical MPC contracts, independent of CARLA and neural weights."""

from dataclasses import replace
import importlib.util
from math import atan, atan2, cos, pi, sin, tan
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from leader_following.control.baseline import SplineSegment
from leader_following.models.kinematic_bicycle import BicycleControl


def mpc_module():
    assert importlib.util.find_spec("leader_following.control.ltv_mpc") is not None, (
        "Round 3 mathematical solver has not been implemented"
    )
    from leader_following.control import ltv_mpc

    return ltv_mpc


@pytest.fixture(autouse=True)
def mathematical_clock(request, monkeypatch):
    """Separate functional QP assertions from the explicit real-time tests."""
    if request.node.name == "test_200_step_cpu_solver_latency":
        return
    import itertools

    clock = itertools.count(0.0, 1e-6)
    monkeypatch.setattr(mpc_module(), "perf_counter", lambda: next(clock))


def line(length=100.0, scale=1.0):
    return (
        SplineSegment(
            0.0,
            length / scale,
            np.array(
                [
                    [0.0, 0.0],
                    [length, 0.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ]
            ),
        ),
    )


def step(controller, **kwargs):
    arguments = dict(
        segments=line(),
        ego_position=(0.0, 0.0),
        yaw=0.0,
        speed=5.0,
        actual_steering=0.0,
        leader_speed=5.0,
        along_path_gap=10.0,
        ego_station=0.0,
        previous=BicycleControl(0.0, 0.0),
        dt=0.05,
    )
    arguments.update(kwargs)
    return controller.step(**arguments)


def test_config_validation_and_benchmark_loading():
    module = mpc_module()
    import tomllib
    from pathlib import Path

    config = tomllib.loads(Path("configs/benchmark.toml").read_text())
    cfg = module.LTVMPCConfig.from_config(config)
    assert cfg.horizon_steps == 30
    assert cfg.w_y == 6.0 and cfg.acceleration_min_mps2 == -6.0
    for fields in (
        {"tau_accel_s": 0},
        {"w_y": float("nan")},
        {"horizon_steps": 0},
        {"steering_max_rad": pi / 2},
    ):
        with pytest.raises(ValueError):
            replace(cfg, **fields)


@pytest.mark.parametrize(
    "speed,acceleration", [(0.0, -2), (0.05, -2), (5, 0.3), (15, -1), (30, 2)]
)
@pytest.mark.parametrize("yaw,steering", [(-pi, -0.35), (0.2, 0.0), (pi, 0.35)])
def test_exact_model_and_piecewise_analytic_jacobian(
    speed, acceleration, yaw, steering
):
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    cfg = controller.config
    state = np.array([2, -3, yaw, speed, acceleration, steering, 8.0])
    control = np.array([0.7, -0.1])
    result = controller.transition(state, control, 3.0)
    beta = atan(cfg.rear_axle_to_actor_origin_m / cfg.wheelbase_m * tan(steering))
    expected = state + np.array(
        [
            0.05 * speed * cos(yaw + beta),
            0.05 * speed * sin(yaw + beta),
            0.05 * speed / cfg.wheelbase_m * tan(steering),
            np.clip(speed + 0.05 * acceleration, 0, 30) - speed,
            0.25 * (control[0] - acceleration),
            (control[1] - steering) / 3,
            0.05 * (3 - speed),
        ]
    )
    np.testing.assert_allclose(result, expected, atol=1e-12)
    a, b = controller.analytic_jacobian(state, control, 3.0)
    eps = 1e-6
    for j in range(7):
        shift = np.zeros(7)
        shift[j] = eps
        if j == 3 and speed == 0:
            numeric = (result - controller.transition(state - shift, control, 3)) / eps
        elif j == 3 and speed == 30:
            numeric = (controller.transition(state + shift, control, 3) - result) / eps
        else:
            numeric = (
                controller.transition(state + shift, control, 3)
                - controller.transition(state - shift, control, 3)
            ) / (2 * eps)
        np.testing.assert_allclose(a[:, j], numeric, atol=1e-7)
    for j in range(2):
        shift = np.zeros(2)
        shift[j] = eps
        numeric = (
            controller.transition(state, control + shift, 3)
            - controller.transition(state, control - shift, 3)
        ) / (2 * eps)
        np.testing.assert_allclose(b[:, j], numeric, atol=1e-8)
    assert np.isfinite(a).all() and np.isfinite(b).all()


@pytest.mark.parametrize("speed", [0.03, 0.0])
def test_stop_brake_hold_and_post_fallback_remain_feasible(speed):
    controller = mpc_module().LTVMPCController(mpc_module().LTVMPCConfig())
    previous = BicycleControl(-2.0, 0.0)
    controller.handoff(previous)
    result = step(
        controller, speed=speed, leader_speed=0, along_path_gap=5, previous=previous
    )
    assert result.command is not None, result
    assert result.command.acceleration <= 1e-5
    controller.notify_fallback(
        previous, SimpleNamespace(follower_speed_mps=speed, steering=0)
    )
    assert controller.x_prev is None and controller.y_prev is None
    result = step(
        controller, speed=speed, leader_speed=0, along_path_gap=5, previous=previous
    )
    assert result.command is not None, result
    assert np.isfinite(result.planned_trajectory_ego_xy).all()


def test_references_use_physical_distance_terminal_tangent_and_unwrapped_heading():
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    states = np.tile([0, 0, 0, 10, 0, 0, 10], (31, 1)).astype(float)
    refs = controller.sample_references(line(length=8, scale=2), 0, states, 10)
    assert refs.stations[1] == pytest.approx(0.25)
    assert max(refs.stations) <= 4
    assert refs.outside_support[-1]
    assert refs.steering[-1] == 0
    # Heading near +pi must stay in that chart when the raw tangent crosses -pi.
    segment = SplineSegment(
        0, 100, np.array([[0.0, 0.0], [-100.0, -0.01], [0.0, 0.0], [0.0, 0.0]])
    )
    states[:, 2] = pi - 0.01
    refs = controller.sample_references((segment,), 0, states, 10)
    assert np.max(np.abs(refs.heading - pi)) < 0.02
    assert np.max(np.abs(np.diff(refs.heading))) < 0.01


def test_lateral_convergence_and_fixed_csc_sparsity():
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    state = np.array([0, 0.8, 0.08, 5, 0, 0, 10.0])
    previous = BicycleControl(0, 0)
    patterns = None
    errors = []
    for _ in range(100):
        result = step(
            controller,
            ego_position=state[:2],
            yaw=state[2],
            speed=state[3],
            actual_steering=state[5],
            along_path_gap=state[6],
            ego_station=state[0],
            previous=previous,
        )
        assert result.command is not None, result
        current_patterns = tuple(
            matrix.indices.tobytes() + matrix.indptr.tobytes()
            for matrix in (controller.P_template, controller.A_template)
        )
        if patterns is None:
            patterns = current_patterns
        assert current_patterns == patterns
        previous = result.command
        state = controller.transition(
            state, [previous.acceleration, previous.steering], 5
        )
        errors.append(abs(state[1]))
    assert errors[-1] < 0.15 and errors[-1] < errors[0] / 3
    assert controller.P_template.shape == (337, 337)
    p = controller.P_template
    for k in range(1, 31):
        assert 7 * k in p.indices[p.indptr[7 * k + 1] : p.indptr[7 * k + 2]]


def test_acceleration_observer_rejects_spikes_and_corrects_drift():
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    controller.handoff(BicycleControl(0, 0))
    for _ in range(30):
        controller.notify_fallback(
            BicycleControl(0, 0),
            SimpleNamespace(
                follower_speed_mps=5, steering=0, follower_acceleration_mps2=11.7
            ),
        )
    assert controller.a_state == pytest.approx(0)
    # Persistent measured speed disagreement must correct an open-loop actuator state.
    for index in range(30):
        controller.notify_fallback(
            BicycleControl(0, 0),
            SimpleNamespace(
                follower_speed_mps=5 + 0.05 * (index + 1),
                steering=0,
                follower_acceleration_mps2=11.7,
            ),
        )
    assert controller.a_state > 0.1
    assert controller.a_state <= controller.config.acceleration_max_mps2


def test_emergency_braking_respects_hard_slew_without_minimum_gap_rejection():
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    previous = BicycleControl(-5.8, 0.1)
    controller.handoff(previous)
    result = step(
        controller,
        speed=15,
        leader_speed=0,
        along_path_gap=0.8,
        actual_steering=0.1,
        previous=previous,
    )
    assert result.command is not None, result
    assert result.command.acceleration < -2
    assert result.predicted_minimum_clearance_m < 1.2
    assert result.maximum_clearance_slack_m > 0
    commands = result.planned_commands
    controls = np.array([[x["acceleration"], x["steering"]] for x in commands])
    differences = np.diff(
        np.vstack([[previous.acceleration, previous.steering], controls]), axis=0
    )
    assert np.max(np.abs(differences[:, 0])) <= 0.40001
    assert np.max(np.abs(differences[:, 1])) <= 0.07501
    assert controls[:, 0].min() >= -6.00001
    assert controls[:, 0].max() <= 2.50001
    assert np.max(np.abs(controls[:, 1])) <= 0.38001


def test_fault_short_support_and_nonfinite_state_clear_warm_start(monkeypatch):
    controller = mpc_module().LTVMPCController(mpc_module().LTVMPCConfig())
    assert step(controller).command is not None
    assert controller.x_prev is not None

    def timeout():
        return SimpleNamespace(
            info=SimpleNamespace(
                status_val=8,
                status="run time limit reached",
                iter=1,
                pri_res=1.0,
                dua_res=1.0,
            ),
            x=None,
            y=None,
        )

    monkeypatch.setattr(controller.prob, "solve", timeout)
    result = step(controller)
    assert result.command is None
    assert controller.x_prev is None and controller.y_prev is None
    assert step(controller, segments=line(3)).failure_reason == "short_support"
    assert step(controller, speed=float("nan")).failure_reason == "nonfinite_state"

    def failed():
        raise ValueError("OSQP failure")

    monkeypatch.setattr(controller.prob, "solve", failed)
    assert step(controller).command is None


def test_200_step_cpu_solver_latency(monkeypatch):
    controller = mpc_module().LTVMPCController(mpc_module().LTVMPCConfig())
    # Warm setup outside the steady-state timing sample; real runtime still
    # rejects cold setup overruns, as the deterministic deadline test verifies.
    with monkeypatch.context() as cold_clock:
        import itertools

        clock = itertools.count(0.0, 1e-6)
        cold_clock.setattr(mpc_module(), "perf_counter", lambda: next(clock))
        assert step(controller).command is not None
    previous = BicycleControl(0, 0)
    durations, wall = [], []
    for index in range(200):
        start = perf_counter()
        result = step(
            controller,
            ego_position=(index * 0.25, 0),
            ego_station=index * 0.25,
            previous=previous,
        )
        wall.append(perf_counter() - start)
        assert result.command is not None, result
        previous = result.command
        durations.append(result.solve_seconds)
    median, p95 = np.percentile(durations, [50, 95])
    print(
        f"solver seconds median={median:.6f} p95={p95:.6f}; full step p95={np.percentile(wall, 95):.6f}"
    )
    assert median < 0.002
    assert p95 < 0.005


@pytest.mark.parametrize("second,third", [(0.012, 0.0), (0.025, -0.0006)])
def test_curve_and_s_curve_track_tangent_with_actor_origin_sideslip(second, third):
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    length = 80.0
    segment = SplineSegment(
        0,
        length,
        np.array(
            [
                [0.0, 0.0],
                [length, 0.0],
                [0.0, second * length**2],
                [0.0, third * length**3],
            ]
        ),
    )
    state = np.array([0, 0.5, 0.05, 5, 0, 0, 10.0])
    previous = BicycleControl(0, 0)
    lateral_errors, heading_errors, steering_errors = [], [], []
    for _ in range(140):
        station = state[0]
        result = step(
            controller,
            segments=(segment,),
            ego_position=state[:2],
            yaw=state[2],
            speed=state[3],
            actual_steering=state[5],
            along_path_gap=state[6],
            ego_station=station,
            previous=previous,
        )
        assert result.command is not None, result
        previous = result.command
        state = controller.transition(
            state, [previous.acceleration, previous.steering], 5
        )
        tangent = segment.tangent(state[0])
        reference = segment.sample(state[0])
        lateral_errors.append(abs(np.cross(tangent, state[:2] - reference)))
        curvature = (2 * second + 6 * third * state[0]) / (
            1 + (2 * second * state[0] + 3 * third * state[0] ** 2) ** 2
        ) ** 1.5
        ff = atan(controller.config.wheelbase_m * curvature)
        beta = atan(
            controller.config.rear_axle_to_actor_origin_m
            / controller.config.wheelbase_m
            * tan(ff)
        )
        heading_errors.append(abs(state[2] - atan2(tangent[1], tangent[0]) + beta))
        steering_errors.append(abs(state[5] - ff))
    assert np.mean(lateral_errors[-20:]) < 0.15
    assert np.mean(heading_errors[-20:]) < 0.04
    assert np.mean(steering_errors[-20:]) < 0.03


def test_qp_cost_matches_exact_objective_including_cross_terms_and_terminal_scale():
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    c = controller.config
    initial = np.array([0, 1, 0.3, 5, 0, 0, 8.0])
    control = np.tile([0.2, 0.1], (30, 1))
    states = controller._rollout(initial, control, 4.0)
    segment = SplineSegment(
        0, 100, np.array([[0.0, 0.0], [100.0, 60.0], [0.0, 0.0], [0.0, 0.0]])
    )
    refs = controller.sample_references((segment,), 0, states, 4.0)
    previous = BicycleControl(-0.1, 0.02)
    controller._assemble(initial, states, control, refs, 4.0, previous)
    p = controller.P_template.toarray()
    p = p + p.T - np.diag(p.diagonal())
    rng = np.random.default_rng(276)
    first, second = rng.normal(size=(2, 337))

    def exact(z):
        x = z[:217].reshape(31, 7)
        u = z[217:277].reshape(30, 2)
        eps, sv = z[277:307], z[307:]
        norm = np.column_stack([-np.sin(refs.raw_heading), np.cos(refs.raw_heading)])
        ey = np.sum(norm * (x[1:, :2] - refs.position), axis=1)
        stage = (
            c.w_y * ey**2
            + c.w_psi * (x[1:, 2] - refs.heading) ** 2
            + c.w_g * (x[1:, 6] - 8) ** 2
            + c.w_v * (x[1:, 3] - 4) ** 2
            + c.w_delta_ff * (x[1:, 5] - refs.steering) ** 2
            + c.w_eps2 * eps**2
            + c.w_eps1 * eps
            + c.w_sv2 * sv**2
            + c.w_sv1 * sv
        )
        stage[-1] *= c.terminal_weight_scale
        du = np.diff(np.vstack([[previous.acceleration, previous.steering], u]), axis=0)
        return (
            stage.sum()
            + c.w_a * np.sum(u[:, 0] ** 2)
            + c.w_da * np.sum(du[:, 0] ** 2)
            + c.w_ddelta * np.sum(du[:, 1] ** 2)
        )

    def qp(z):
        return 0.5 * z @ p @ z + controller._q @ z

    assert exact(second) - exact(first) == pytest.approx(
        qp(second) - qp(first), abs=1e-8
    )
    assert np.linalg.eigvalsh(p).min() > -1e-8


@pytest.mark.parametrize(
    "fault",
    ["inaccurate_dual", "nonfinite_dual", "exception", "solved_primal", "solved_dual"],
)
def test_solver_faults_never_leave_reusable_warm_start(monkeypatch, fault):
    controller = mpc_module().LTVMPCController(mpc_module().LTVMPCConfig())
    assert step(controller).command is not None
    real = controller.prob.solve()
    if fault == "exception":

        def solve():
            raise TimeoutError("external solver timeout")
    else:
        info = SimpleNamespace(
            status_val=2 if fault == "inaccurate_dual" else 1,
            status="solved inaccurate",
            iter=5,
            pri_res=0.1 if fault == "solved_primal" else 0.001,
            dua_res=0.001 if fault == "solved_primal" else 0.1,
        )
        dual = real.y.copy()
        if fault == "nonfinite_dual":
            dual[0] = float("nan")

        def solve():
            return SimpleNamespace(x=real.x, y=dual, info=info)

    monkeypatch.setattr(controller.prob, "solve", solve)
    assert step(controller).command is None
    assert controller.x_prev is None and controller.y_prev is None


def test_failed_solve_then_fallback_observes_actuator_once(monkeypatch):
    controller = mpc_module().LTVMPCController(mpc_module().LTVMPCConfig())
    assert step(controller, previous=BicycleControl(0.4, 0.01)).command is not None

    def failed():
        raise TimeoutError("controlled solver failure")

    monkeypatch.setattr(controller.prob, "solve", failed)
    result = step(
        controller, speed=5.1, actual_steering=0.02, previous=BicycleControl(0.8, 0.04)
    )
    assert result.command is None
    observed = (controller.a_state, controller.delta_state, controller.v_prev)
    fallback = BicycleControl(0.4, 0.04)
    controller.notify_fallback(
        fallback,
        SimpleNamespace(
            follower_speed_mps=5.1, steering=0.02, follower_acceleration_mps2=11.7
        ),
    )
    assert (controller.a_state, controller.delta_state, controller.v_prev) == observed
    assert controller.previous == fallback
    assert controller.x_prev is None and controller.y_prev is None


def test_acceleration_telemetry_spike_has_zero_command_kick():
    module = mpc_module()
    results = []
    for measured_acceleration in (0.0, 11.7):
        controller = module.LTVMPCController(module.LTVMPCConfig())
        previous = BicycleControl(0.4, 0.02)
        controller.handoff(previous)
        for speed in (5.0, 5.02):
            controller.notify_fallback(
                previous,
                SimpleNamespace(
                    follower_speed_mps=speed,
                    steering=0.02,
                    follower_acceleration_mps2=measured_acceleration,
                ),
            )
        results.append(
            step(controller, speed=5.04, actual_steering=0.02, previous=previous)
        )
    assert all(result.command is not None for result in results)
    assert results[0].command == results[1].command


def test_standstill_suppresses_feedforward_and_holds_brakes_from_neutral():
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    curved = (
        SplineSegment(
            0, 100, np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 10.0], [0.0, 0.0]])
        ),
    )
    states = np.tile([0, 0, 0, 0, 0, 0, 5.0], (31, 1))
    refs = controller.sample_references(curved, 0, states, 0.0)
    assert np.array_equal(refs.steering, np.zeros(30))
    result = step(
        controller, segments=curved, speed=0, leader_speed=0, along_path_gap=5
    )
    assert result.command is not None
    assert result.command.acceleration <= 1e-6
    assert abs(result.command.steering) < 1e-6


def test_ego_plan_is_relative_to_current_ego_pose():
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    # Rotating and translating the same straight experiment preserves the local plan.
    angle = 0.7
    origin = np.array([12.0, -3.0])
    direction = np.array([cos(angle), sin(angle)])
    transformed = (
        SplineSegment(
            0, 100, np.array([origin, 100 * direction, [0.0, 0.0], [0.0, 0.0]])
        ),
    )
    result = step(controller, segments=transformed, ego_position=origin, yaw=angle)
    straight = step(module.LTVMPCController(module.LTVMPCConfig()))
    assert result.command is not None and straight.command is not None
    np.testing.assert_allclose(
        result.planned_trajectory_ego_xy, straight.planned_trajectory_ego_xy, atol=3e-4
    )


@pytest.mark.parametrize("length,scale,accepted", [(3.0, 0.5, False), (6.0, 2.0, True)])
def test_forward_support_uses_physical_metres(length, scale, accepted):
    controller = mpc_module().LTVMPCController(mpc_module().LTVMPCConfig())
    result = step(
        controller,
        segments=line(length, scale),
        speed=0.0,
        leader_speed=0.0,
        along_path_gap=5.0,
    )
    assert (result.command is not None) == accepted
    if not accepted:
        assert result.failure_reason == "short_support"


def test_cold_sqp_passes_share_acceptance_time_budget(monkeypatch):
    import itertools

    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    assert controller.config.osqp_time_limit_s == 0.008
    assert step(controller).command is not None
    controller.reset()
    clock = itertools.count(0.0, 0.005)
    monkeypatch.setattr(module, "perf_counter", lambda: next(clock))
    result = step(controller)
    assert result.command is None
    assert result.failure_reason == "solver_budget_exhausted"
    assert controller.x_prev is None


def test_qp_solution_is_independent_of_odometry_translation_and_recovers_after_braking():
    module = mpc_module()
    results = []
    for offset in (np.array([0.0, 0.0]), np.array([5000.0, -3000.0])):
        controller = module.LTVMPCController(module.LTVMPCConfig())
        segment = line()[0]
        coefficients = segment.coefficients.copy()
        coefficients[0] += offset
        shifted = SplineSegment(segment.start, segment.stop, coefficients)
        previous = BicycleControl(-2.0, 0.0)
        controller.handoff(previous)
        result = step(controller, segments=(shifted,), ego_position=offset,
                      speed=2.0, leader_speed=5.0, along_path_gap=48.0,
                      previous=previous)
        assert result.command is not None, result
        assert abs(result.command.acceleration - previous.acceleration) <= 0.4 + 1e-10
        results.append(result.command)
    assert results[0].acceleration == pytest.approx(results[1].acceleration, abs=2e-3)
    assert results[0].steering == pytest.approx(results[1].steering, abs=2e-3)


def test_archived_gentle_curve_recovers_after_first_timeout_without_relaxing_slew():
    import json
    from pathlib import Path
    rows = json.loads(Path("tests/fixtures/r4_mpc_recovery.json").read_text())["inputs"]
    module = mpc_module()
    controller = module.LTVMPCController(module.LTVMPCConfig())
    for i, row in enumerate(rows):
        args = dict(row)
        args["previous"] = BicycleControl(**row["previous"])
        args["segments"] = tuple(SplineSegment(s["start"], s["stop"],
            np.array(s["coefficients"]), s["start"] + s["parameter_span"])
            for s in row["segments"])
        result = controller.step(**args)
        assert result.command is not None, (i, result)
        assert abs(result.command.acceleration - args["previous"].acceleration) <= 0.4 + 1e-10
        if i == 0:
            controller.notify_fallback(BicycleControl(**rows[1]["previous"]),
                SimpleNamespace(follower_speed_mps=row["speed"], steering=row["actual_steering"]))
