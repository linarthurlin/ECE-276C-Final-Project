"""Causal seven-state LTV MPC in ego-odometry forward/left coordinates.

Only path segments and ego/object estimates enter this module. OSQP is loaded
when a predictive-control method (D/E/F) workspace is first needed, never on import by another method.
"""

from dataclasses import dataclass, fields
from math import atan, atan2, cos, isfinite, pi, sin, tan
from time import perf_counter
from collections.abc import Mapping

import numpy as np
from scipy import sparse

from leader_following.control.path_distance import advance_station, path_distance
from leader_following.models.kinematic_bicycle import BicycleControl


@dataclass(frozen=True)
class LTVMPCConfig:
    horizon_steps: int = 30
    period_s: float = 0.05
    wheelbase_m: float = 2.5064858902
    rear_axle_to_actor_origin_m: float = 1.2566728800279972
    acceleration_min_mps2: float = -6.0
    acceleration_max_mps2: float = 2.5
    acceleration_rate_max_mps3: float = 8.0
    steering_max_rad: float = 0.38
    steering_rate_max_radps: float = 1.5
    speed_max_mps: float = 30.0
    minimum_bumper_gap_m: float = 5.0
    headway_seconds: float = 2.0
    tau_accel_s: float = 0.2
    tau_steer_s: float = 0.15
    sqp_cold_start_iters: int = 2
    w_y: float = 6.0
    w_psi: float = 12.0
    w_g: float = 1.5
    w_v: float = 0.8
    w_delta_ff: float = 1.0
    w_a: float = 0.05
    w_da: float = 1.5
    w_ddelta: float = 25.0
    terminal_weight_scale: float = 2.0
    w_eps2: float = 500.0
    w_eps1: float = 200.0
    w_sv2: float = 1000.0
    w_sv1: float = 500.0
    safety_gap_floor_m: float = 2.5
    safety_brake_time_s: float = 0.2
    minimum_forward_support_m: float = 4.0
    osqp_max_iter: int = 150
    osqp_time_limit_s: float = 0.008
    osqp_eps_abs: float = 0.001
    osqp_eps_rel: float = 0.001
    osqp_rho: float = 30.0
    osqp_adaptive_rho_interval: int = 25
    osqp_scaled_termination: bool = True

    def __post_init__(self):
        values = vars(self)
        if not all(isfinite(value) for value in values.values()):
            raise ValueError("MPC configuration must be finite")
        if type(self.osqp_scaled_termination) is not bool:
            raise ValueError("osqp_scaled_termination must be boolean")
        for name in (
            "horizon_steps",
            "sqp_cold_start_iters",
            "osqp_max_iter",
            "osqp_adaptive_rho_interval",
        ):
            if type(values[name]) is not int or values[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        positive = (
            "period_s",
            "wheelbase_m",
            "tau_accel_s",
            "tau_steer_s",
            "acceleration_rate_max_mps3",
            "steering_rate_max_radps",
            "speed_max_mps",
            "terminal_weight_scale",
            "osqp_time_limit_s",
            "osqp_eps_abs",
            "osqp_eps_rel",
            "osqp_rho",
        )
        if any(values[name] <= 0 for name in positive):
            raise ValueError("MPC time constants, scales and limits must be positive")
        nonnegative = [name for name in values if name.startswith("w_")] + [
            "rear_axle_to_actor_origin_m",
            "minimum_bumper_gap_m",
            "headway_seconds",
            "safety_gap_floor_m",
            "safety_brake_time_s",
            "minimum_forward_support_m",
        ]
        if any(values[name] < 0 for name in nonnegative):
            raise ValueError("MPC weights and geometry must be nonnegative")
        if not (
            self.acceleration_min_mps2 < 0 < self.acceleration_max_mps2
            and 0 < self.steering_max_rad < pi / 2
        ):
            raise ValueError("Invalid acceleration or steering bounds")

    @classmethod
    def from_config(cls, config):
        """Read the shared benchmark, retaining a single source of limits."""
        if "controller" not in config:
            return cls(**config)
        controller = config["controller"]
        values = dict(controller.get("ltv_mpc", {}))
        values["period_s"] = controller["period_s"]
        names = {field.name for field in fields(cls)}
        for section in ("limits", "spacing", "vehicle"):
            values.update(
                {
                    key: value
                    for key, value in config.get(section, {}).items()
                    if key in names
                }
            )
        estimation = config.get("estimation", {})
        if "odometry_rear_axle_to_actor_origin_m" in estimation:
            values["rear_axle_to_actor_origin_m"] = estimation[
                "odometry_rear_axle_to_actor_origin_m"
            ]
        return cls(**values)


@dataclass(frozen=True)
class LTVMPCResult:
    command: BicycleControl | None = None
    planned_trajectory_ego_xy: tuple = ()
    planned_commands: tuple = ()
    predicted_minimum_clearance_m: float | None = None
    maximum_clearance_slack_m: float | None = None
    solver_status: str | None = None
    solver_iterations: int | None = None
    solve_seconds: float = 0.0
    failure_reason: str | None = None


@dataclass(frozen=True)
class PathReferences:
    stations: np.ndarray
    position: np.ndarray
    raw_heading: np.ndarray
    heading: np.ndarray
    steering: np.ndarray
    outside_support: np.ndarray


def _csc_template(rows, cols, shape):
    """Keep explicit zeros, including every lateral XY cross term."""
    pairs = sorted(set(zip(rows, cols)), key=lambda pair: (pair[1], pair[0]))
    matrix = sparse.csc_matrix(
        (np.zeros(len(pairs)), ([p[0] for p in pairs], [p[1] for p in pairs])),
        shape=shape,
    )
    lookup = {
        (int(row), col): index
        for col in range(shape[1])
        for index, row in enumerate(
            matrix.indices[matrix.indptr[col] : matrix.indptr[col + 1]],
            matrix.indptr[col],
        )
    }
    return matrix, lookup


class LTVMPCController:
    def __init__(self, config):
        # This constructor is reached only for explicit predictive-control methods (D/E/F). Load the
        # solver before live control timing, keeping A/B/C imports isolated.
        import osqp

        self._solver_factory = osqp.OSQP
        self.config = (
            LTVMPCConfig.from_config(config) if isinstance(config, Mapping) else config
        )
        if not isinstance(self.config, LTVMPCConfig):
            raise TypeError("LTVMPCConfig or benchmark mapping required")
        self.n = self.config.horizon_steps
        self.nx = 7 * (self.n + 1)
        self.nu = 2 * self.n
        self.neps = self.nx + self.nu
        self.nsv = self.neps + self.n
        self.nz = self.nsv + self.n
        self.prob = None
        self.a_state = self.delta_state = 0.0
        self.v_prev = None
        self.previous = BicycleControl(0.0, 0.0)
        self._initialized = False
        self._segment_key = None
        self._observed_on_failed_step = False
        self.reset()
        self._build_templates()

    def reset(self):
        """Discard solver history without erasing the physical actuator state."""
        self.x_prev = self.y_prev = None

    def handoff(self, previous):
        self.previous = previous
        c = self.config
        self.a_state = float(
            np.clip(
                previous.acceleration, c.acceleration_min_mps2, c.acceleration_max_mps2
            )
        )
        self.delta_state = float(
            np.clip(previous.steering, -c.steering_max_rad, c.steering_max_rad)
        )
        self.v_prev = None
        self._initialized = True
        self._observed_on_failed_step = False
        self.reset()

    def _observe_actuators(self, speed, steering, previous, dt):
        c = self.config
        if not self._initialized:
            self.handoff(previous)
        alpha = min(dt / c.tau_accel_s, 1.0)
        predicted = (1 - alpha) * self.a_state + alpha * previous.acceleration
        if self.v_prev is not None:
            residual = np.clip(
                (speed - (self.v_prev + dt * self.a_state)) / dt,
                c.acceleration_min_mps2,
                c.acceleration_max_mps2,
            )
            predicted += 0.1 * (residual - predicted)
        self.a_state = float(
            np.clip(predicted, c.acceleration_min_mps2, c.acceleration_max_mps2)
        )
        if speed <= 0.05 and previous.acceleration <= 0:
            self.a_state = max(0.0, self.a_state)
        alpha_steer = min(dt / c.tau_steer_s, 1.0)
        self.delta_state = (
            1 - alpha_steer
        ) * self.delta_state + alpha_steer * previous.steering
        if isfinite(steering):
            self.delta_state = float(
                np.clip(steering, -c.steering_max_rad, c.steering_max_rad)
            )
        self.v_prev = speed
        self.previous = previous

    def notify_fallback(self, command, ego):
        """Track the same ego-only actuator observer during SafeController use."""
        if not self._observed_on_failed_step:
            speed = ego.follower_speed_mps
            if isfinite(speed):
                self._observe_actuators(
                    max(0.0, speed), ego.steering, self.previous, self.config.period_s
                )
        self.previous = command
        self._observed_on_failed_step = False
        self.reset()

    def transition(self, state, control, leader_speed):
        c = self.config
        dt, length = c.period_s, c.wheelbase_m
        x, y, psi, v, a, delta, gap = state
        speed = min(c.speed_max_mps, max(0.0, v))
        beta = atan(c.rear_axle_to_actor_origin_m / length * tan(delta))
        alpha_a, alpha_d = min(dt / c.tau_accel_s, 1), min(dt / c.tau_steer_s, 1)
        return np.array(
            [
                x + dt * speed * cos(psi + beta),
                y + dt * speed * sin(psi + beta),
                psi + dt * speed / length * tan(delta),
                min(c.speed_max_mps, max(0.0, v + dt * a)),
                (1 - alpha_a) * a + alpha_a * control[0],
                (1 - alpha_d) * delta + alpha_d * control[1],
                gap + dt * (max(0.0, leader_speed) - speed),
            ]
        )

    def analytic_jacobian(self, state, control, leader_speed):
        c = self.config
        dt, length = c.period_s, c.wheelbase_m
        _, _, psi, v, a, delta, _ = state
        speed = min(c.speed_max_mps, max(0.0, v))
        eta = c.rear_axle_to_actor_origin_m / length
        beta = atan(eta * tan(delta))
        beta_prime = eta / (cos(delta) ** 2 * (1 + (eta * tan(delta)) ** 2))
        gamma = float(0 < v < c.speed_max_mps)
        sigma = float(0 < v + dt * a < c.speed_max_mps)
        alpha_a, alpha_d = min(dt / c.tau_accel_s, 1), min(dt / c.tau_steer_s, 1)
        a_matrix, b_matrix = np.eye(7), np.zeros((7, 2))
        a_matrix[0, 2] = -dt * speed * sin(psi + beta)
        a_matrix[0, 3] = gamma * dt * cos(psi + beta)
        a_matrix[0, 5] = a_matrix[0, 2] * beta_prime
        a_matrix[1, 2] = dt * speed * cos(psi + beta)
        a_matrix[1, 3] = gamma * dt * sin(psi + beta)
        a_matrix[1, 5] = a_matrix[1, 2] * beta_prime
        a_matrix[2, 3] = gamma * dt / length * tan(delta)
        a_matrix[2, 5] = dt * speed / length / cos(delta) ** 2
        a_matrix[3, 3], a_matrix[3, 4] = sigma, sigma * dt
        a_matrix[4, 4], b_matrix[4, 0] = 1 - alpha_a, alpha_a
        a_matrix[5, 5], b_matrix[5, 1] = 1 - alpha_d, alpha_d
        a_matrix[6, 3] = -gamma * dt
        return a_matrix, b_matrix

    def _rollout(self, initial, controls, leader_speed):
        states = np.empty((self.n + 1, 7))
        states[0] = initial
        for k in range(self.n):
            states[k + 1] = self.transition(states[k], controls[k], leader_speed)
        return states

    def sample_references(self, segments, ego_station, states, leader_speed):
        c = self.config
        stations = np.empty(self.n + 1)
        stations[0] = np.clip(ego_station, segments[0].start, segments[-1].stop)
        position = np.empty((self.n, 2))
        raw, heading, steering = np.empty((3, self.n))
        outside = np.zeros(self.n, dtype=bool)
        previous_heading = states[0, 2]
        past_boundary = False
        stopped = leader_speed < 0.3 and states[0, 3] < 0.3
        segment_index = 0
        for k in range(self.n):
            station = advance_station(
                segments,
                stations[k],
                np.clip(states[k, 3], 0, c.speed_max_mps) * c.period_s,
            )
            past_boundary = past_boundary or station is None
            stations[k + 1] = segments[-1].stop if station is None else station
            outside[k] = past_boundary
            while (
                segment_index + 1 < len(segments)
                and stations[k + 1] > segments[segment_index].stop
            ):
                segment_index += 1
            segment = segments[segment_index]
            s = stations[k + 1]
            position[k] = segment.sample(s)
            tangent = segment.tangent(s)
            raw[k] = atan2(tangent[1], tangent[0])
            u = (s - segment.start) / segment.parameter_span
            _, first, second, third = segment.coefficients
            derivative = first + 2 * u * second + 3 * u * u * third
            second_derivative = 2 * second + 6 * u * third
            denominator = float(derivative @ derivative) ** 1.5
            curvature = (
                (
                    derivative[0] * second_derivative[1]
                    - derivative[1] * second_derivative[0]
                )
                / denominator
                if denominator > 1e-9
                else 0.0
            )
            steering[k] = (
                0.0
                if stopped or past_boundary
                else np.clip(
                    atan(c.wheelbase_m * curvature),
                    -c.steering_max_rad,
                    c.steering_max_rad,
                )
            )
            beta = atan(
                c.rear_axle_to_actor_origin_m / c.wheelbase_m * tan(steering[k])
            )
            target = raw[k] - beta
            heading[k] = previous_heading + atan2(
                sin(target - previous_heading), cos(target - previous_heading)
            )
            previous_heading = heading[k]
        return PathReferences(stations, position, raw, heading, steering, outside)

    def _build_templates(self):
        n, nx, nz = self.n, self.nx, self.nz
        state = np.arange(7, nx).reshape(n, 7)
        controls = np.arange(nx, nx + self.nu).reshape(n, 2)
        eps, sv = np.arange(self.neps, self.nsv), np.arange(self.nsv, nz)
        self._state_indices, self._control_indices = state, controls
        pr = list(range(nz))
        pc = list(range(nz))
        pr.extend(state[:, 0])
        pc.extend(state[:, 1])
        pr.extend(controls[:-1].ravel())
        pc.extend(controls[1:].ravel())
        self.P_template, pmap = _csc_template(pr, pc, (nz, nz))
        self._pdiag = np.array([pmap[i, i] for i in range(nz)])
        self._pxy = np.array([pmap[x, y] for x, y in state[:, :2]])
        self._pdu = np.array(
            [pmap[x, y] for x, y in zip(controls[:-1].ravel(), controls[1:].ravel())]
        )
        rows, cols, data = [], [], []

        def add(row, col, value):
            rows.append(row)
            cols.append(col)
            data.append(value)

        for j in range(7):
            add(j, j, 1)
        # Exact structural support of the piecewise seven-state Jacobian.
        ai, aj = np.nonzero(
            np.array(
                [
                    [1, 0, 1, 1, 0, 1, 0],
                    [0, 1, 1, 1, 0, 1, 0],
                    [0, 0, 1, 1, 0, 1, 0],
                    [0, 0, 0, 1, 1, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0],
                    [0, 0, 0, 1, 0, 0, 1],
                ]
            )
        )
        self._ai, self._aj = ai, aj
        dynamic_pairs = []
        b_pairs = []
        for k in range(n):
            row = 7 + 7 * k
            for j in range(7):
                add(row + j, 7 * (k + 1) + j, 1)
            for i, j in zip(ai, aj):
                add(row + i, 7 * k + j, 0)
                dynamic_pairs.append((row + i, 7 * k + j))
            for j, state_index in enumerate((4, 5)):
                add(row + state_index, controls[k, j], 0)
                b_pairs.append((row + state_index, controls[k, j]))
        cursor = 7 + 7 * n
        self._speed_rows = np.arange(cursor, cursor + 3 * n).reshape(n, 3)
        for k, (r0, r1, r2) in enumerate(self._speed_rows):
            add(r0, state[k, 3], 1)
            add(r0, sv[k], 1)
            add(r1, state[k, 3], -1)
            add(r1, sv[k], 1)
            add(r2, sv[k], 1)
        cursor += 3 * n
        self._actuator_rows = np.arange(cursor, cursor + 2 * (n + 1)).reshape(n + 1, 2)
        for k, (ra, rd) in enumerate(self._actuator_rows):
            add(ra, 7 * k + 4, 1)
            add(rd, 7 * k + 5, 1)
        cursor += 2 * (n + 1)
        self._input_rows = np.arange(cursor, cursor + 2 * n).reshape(n, 2)
        for row, col in zip(self._input_rows.ravel(), controls.ravel()):
            add(row, col, 1)
        cursor += 2 * n
        self._slew_rows = np.arange(cursor, cursor + 2 * n).reshape(n, 2)
        for k in range(n):
            for j in range(2):
                add(self._slew_rows[k, j], controls[k, j], 1)
                if k:
                    add(self._slew_rows[k, j], controls[k - 1, j], -1)
        cursor += 2 * n
        self._gap_rows = np.arange(cursor, cursor + 2 * n).reshape(n, 2)
        for k, (rg, re) in enumerate(self._gap_rows):
            add(rg, state[k, 6], 1)
            add(rg, state[k, 3], -self.config.safety_brake_time_s)
            add(rg, eps[k], 1)
            add(re, eps[k], 1)
        cursor += 2 * n
        self.A_template, amap = _csc_template(rows, cols, (cursor, nz))
        for row, col, value in zip(rows, cols, data):
            self.A_template.data[amap[row, col]] = value
        self._adyn = np.array([amap[pair] for pair in dynamic_pairs]).reshape(n, -1)
        self._bdyn = np.array([amap[pair] for pair in b_pairs]).reshape(n, 2)
        self._q = np.zeros(nz)
        self._lower = np.full(cursor, -np.inf)
        self._upper = np.full(cursor, np.inf)
        c = self.config
        self._lower[self._speed_rows[:, 0]] = 0
        self._lower[self._speed_rows[:, 1]] = -c.speed_max_mps
        self._lower[self._speed_rows[:, 2]] = 0
        for block in (self._actuator_rows, self._input_rows):
            self._lower[block] = (c.acceleration_min_mps2, -c.steering_max_rad)
            self._upper[block] = (c.acceleration_max_mps2, c.steering_max_rad)
        self._slew = c.period_s * np.array(
            [c.acceleration_rate_max_mps3, c.steering_rate_max_radps]
        )
        self._lower[self._slew_rows] = -self._slew
        self._upper[self._slew_rows] = self._slew
        self._lower[self._gap_rows[:, 0]] = c.safety_gap_floor_m
        self._lower[self._gap_rows[:, 1]] = 0
        self._dual_shift = np.arange(cursor)
        for block in (
            np.arange(7, 7 + 7 * n).reshape(n, 7),
            self._speed_rows,
            self._actuator_rows,
            self._input_rows,
            self._slew_rows,
            self._gap_rows,
        ):
            self._dual_shift[block[:-1]] = block[1:]

    def _assemble(self, initial, nominal, controls, references, leader_speed, previous):
        c, n = self.config, self.n
        scale = np.ones(n)
        scale[-1] = c.terminal_weight_scale
        px = self.P_template.data
        px.fill(0)
        q = self._q
        q.fill(0)
        state = self._state_indices
        ss, cc = np.sin(references.raw_heading), np.cos(references.raw_heading)
        # Lateral residual = [-sin, cos] . (position - reference).
        normal = np.column_stack((-ss, cc))
        projection = np.sum(normal * references.position, axis=1)
        px[self._pdiag[state[:, 0]]] = 2 * c.w_y * scale * ss**2
        px[self._pdiag[state[:, 1]]] = 2 * c.w_y * scale * cc**2
        px[self._pxy] = -2 * c.w_y * scale * ss * cc
        q[state[:, :2]] = -2 * c.w_y * scale[:, None] * projection[:, None] * normal
        target_gap = max(c.minimum_bumper_gap_m, c.headway_seconds * leader_speed)
        for index, weight, target in (
            (2, c.w_psi, references.heading),
            (3, c.w_v, leader_speed),
            (5, c.w_delta_ff, references.steering),
            (6, c.w_g, target_gap),
        ):
            px[self._pdiag[state[:, index]]] = 2 * weight * scale
            q[state[:, index]] = -2 * weight * scale * target
        px[self._pdiag[self.neps : self.nsv]] = 2 * c.w_eps2 * scale
        px[self._pdiag[self.nsv :]] = 2 * c.w_sv2 * scale
        q[self.neps : self.nsv] = c.w_eps1 * scale
        q[self.nsv :] = c.w_sv1 * scale
        control_indices = self._control_indices
        rates = np.array([c.w_da, c.w_ddelta])
        control_weights = np.tile(2 * rates, (n, 1))
        control_weights[:-1] += 2 * rates
        control_weights[:, 0] += 2 * c.w_a
        px[self._pdiag[control_indices]] = control_weights
        px[self._pdu] = np.tile(-2 * rates, n - 1)
        prior = np.array([previous.acceleration, previous.steering])
        q[control_indices[0]] = -2 * rates * prior
        self._lower[:7] = self._upper[:7] = initial
        self._lower[self._slew_rows[0]] = prior - self._slew
        self._upper[self._slew_rows[0]] = prior + self._slew
        ax = self.A_template.data
        for k in range(n):
            a, b = self.analytic_jacobian(nominal[k], controls[k], leader_speed)
            ax[self._adyn[k]] = -a[self._ai, self._aj]
            ax[self._bdyn[k]] = (-b[4, 0], -b[5, 1])
            offset = (
                self.transition(nominal[k], controls[k], leader_speed)
                - a @ nominal[k]
                - b @ controls[k]
            )
            start = 7 + 7 * k
            self._lower[start : start + 7] = self._upper[start : start + 7] = offset

    def _setup(self):
        c = self.config
        self.prob = self._solver_factory()
        self.prob.setup(
            P=self.P_template,
            q=self._solver_q,
            A=self._solver_a,
            l=self._solver_lower,
            u=self._solver_upper,
            verbose=False,
            warm_start=True,
            max_iter=c.osqp_max_iter,
            time_limit=c.osqp_time_limit_s,
            eps_abs=c.osqp_eps_abs,
            eps_rel=c.osqp_eps_rel,
            polish=False,
            # Match the SI-scaled exact slack penalties without a slow rho ramp.
            rho=c.osqp_rho,
            adaptive_rho_interval=c.osqp_adaptive_rho_interval,
            scaled_termination=c.osqp_scaled_termination,
        )

    def _cold_controls(self, initial, references, leader_speed, previous):
        c = self.config
        controls = np.empty((self.n, 2))
        state = initial.copy()
        prior = np.array([previous.acceleration, previous.steering])
        target_gap = max(c.minimum_bumper_gap_m, c.headway_seconds * leader_speed)
        for k in range(self.n):
            # Curvature feedforward plus causal tangent and lateral feedback.
            dx, dy = state[:2] - references.position[k]
            lateral = (
                -sin(references.raw_heading[k]) * dx
                + cos(references.raw_heading[k]) * dy
            )
            yaw_error = atan2(
                sin(references.heading[k] - state[2]),
                cos(references.heading[k] - state[2]),
            )
            steer = references.steering[k] + 0.7 * yaw_error - 0.25 * lateral
            acceleration = 0.6 * (state[6] - target_gap) + 1.2 * (
                leader_speed - state[3]
            )
            desired = np.array(
                [
                    np.clip(
                        acceleration, c.acceleration_min_mps2, c.acceleration_max_mps2
                    ),
                    np.clip(steer, -c.steering_max_rad, c.steering_max_rad),
                ]
            )
            controls[k] = np.clip(desired, prior - self._slew, prior + self._slew)
            prior = controls[k]
            state = self.transition(state, prior, leader_speed)
        return controls

    def _failure(
        self, reason, *, status=None, iterations=None, seconds=0.0, observed=False
    ):
        self.reset()
        self._observed_on_failed_step = observed
        return LTVMPCResult(
            failure_reason=reason,
            solver_status=status,
            solver_iterations=iterations,
            solve_seconds=seconds,
        )

    def step(
        self,
        *,
        segments,
        ego_position,
        yaw,
        speed,
        actual_steering,
        leader_speed,
        along_path_gap,
        ego_station,
        previous,
        dt=0.05,
        segment_key=None,
    ):
        c = self.config
        values = (
            *ego_position,
            yaw,
            speed,
            leader_speed,
            along_path_gap,
            ego_station,
            previous.acceleration,
            previous.steering,
            dt,
        )
        if not all(isfinite(value) for value in values):
            return self._failure("nonfinite_state")
        if dt <= 0 or abs(dt - c.period_s) > 1e-8:
            return self._failure("invalid_dt")
        if not segments:
            return self._failure("invalid_association")
        if (
            ego_station < segments[0].start - 1e-6
            or ego_station > segments[-1].stop + 1e-6
        ):
            return self._failure("invalid_association")
        forward_support = path_distance(segments, ego_station, segments[-1].stop)
        if (
            forward_support is None
            or not isfinite(forward_support)
            or forward_support < c.minimum_forward_support_m
        ):
            return self._failure("short_support")
        if segment_key != self._segment_key:
            self.reset()
            self._segment_key = segment_key
        self._observe_actuators(max(0.0, speed), actual_steering, previous, dt)
        initial = np.array(
            [
                *ego_position,
                yaw,
                max(0.0, speed),
                self.a_state,
                self.delta_state,
                along_path_gap,
            ]
        )
        leader_speed = max(0.0, leader_speed)
        # Solve the identical QP in translated position/gap coordinates. Large
        # odometry positions and following gaps otherwise inflate OSQP's
        # relative stopping tolerance beyond the physical slew acceptance gate.
        shift = np.zeros(self.nz)
        shift[:self.nx].reshape(-1, 7)[:, [0, 1, 6]] = initial[[0, 1, 6]]
        cold = self.x_prev is None
        if cold:
            controls = np.tile([previous.acceleration, previous.steering], (self.n, 1))
            states = self._rollout(initial, controls, leader_speed)
            references = self.sample_references(
                segments, ego_station, states, leader_speed
            )
            controls = self._cold_controls(initial, references, leader_speed, previous)
        else:
            prior_controls = self.x_prev[self.nx : self.neps].reshape(self.n, 2)
            controls = np.vstack((prior_controls[1:], prior_controls[-1:]))
        seconds = 0.0
        solution = None
        try:
            for iteration in range(c.sqp_cold_start_iters if cold else 1):
                states = self._rollout(initial, controls, leader_speed)
                references = self.sample_references(
                    segments, ego_station, states, leader_speed
                )
                start = perf_counter()
                self._assemble(
                    initial, states, controls, references, leader_speed, previous
                )
                p = self.P_template
                self._solver_q = self._q + p @ shift + p.T @ shift - p.diagonal() * shift
                constraint_shift = self.A_template @ shift
                self._solver_lower = self._lower - constraint_shift
                self._solver_upper = self._upper - constraint_shift
                # Express hard actuator/slew residuals in units of their
                # existing 0.01 acceptance tolerance, without changing bounds.
                row_scale = np.ones(self.A_template.shape[0])
                row_scale[self._input_rows] = 100.0
                row_scale[self._slew_rows] = 100.0
                self._solver_a = self.A_template.copy()
                self._solver_a.data *= row_scale[self._solver_a.indices]
                self._solver_lower *= row_scale
                self._solver_upper *= row_scale
                if self.prob is None:
                    self._setup()
                else:
                    self.prob.update(
                        Px=self.P_template.data,
                        Ax=self._solver_a.data,
                        q=self._solver_q,
                        l=self._solver_lower,
                        u=self._solver_upper,
                    )
                if iteration == 0:
                    if cold:
                        primal = np.zeros(self.nz)
                        primal[: self.nx] = states.ravel()
                        primal[self.nx : self.neps] = controls.ravel()
                        primal[self.neps : self.nsv] = np.maximum(
                            0,
                            c.safety_gap_floor_m
                            + c.safety_brake_time_s * states[1:, 3]
                            - states[1:, 6],
                        )
                        dual = np.zeros(self.A_template.shape[0])
                    else:
                        primal = self.x_prev.copy()
                        primal[: self.nx] = np.vstack(
                            (
                                self.x_prev[7 : self.nx].reshape(self.n, 7),
                                self.x_prev[self.nx - 7 : self.nx],
                            )
                        ).ravel()
                        primal[self.nx : self.neps] = controls.ravel()
                        for low, high in ((self.neps, self.nsv), (self.nsv, self.nz)):
                            primal[low : high - 1] = self.x_prev[low + 1 : high]
                        dual = self.y_prev[self._dual_shift].copy()
                        dual[:7] = 0
                    self.prob.warm_start(x=primal - shift, y=dual)
                self.prob.update_settings(
                    time_limit=max(1e-6, c.osqp_time_limit_s - seconds),
                    # OSQP 0.6.7 updates time_limit but its Python guard
                    # rejects a time_limit-only call; retain warm_start too.
                    warm_start=True,
                )
                solution = self.prob.solve()
                if solution.x is not None:
                    solution.x[:] += shift
                seconds += perf_counter() - start
                info = solution.info
                if seconds > c.osqp_time_limit_s:
                    return self._failure(
                        "solver_budget_exhausted",
                        status=info.status,
                        iterations=info.iter,
                        seconds=seconds,
                        observed=True,
                    )
                finite = (
                    solution.x is not None
                    and solution.y is not None
                    and np.isfinite(solution.x).all()
                    and np.isfinite(solution.y).all()
                )
                residual_ok = info.pri_res < 5e-2 and info.dua_res < 5e-2
                final_pass = iteration == (c.sqp_cold_start_iters - 1 if cold else 0)
                if (
                    info.status_val not in (1, 2)
                    or not finite
                    or (final_pass and not residual_ok)
                ):
                    return self._failure(
                        "solver_rejected",
                        status=info.status,
                        iterations=info.iter,
                        seconds=seconds,
                        observed=True,
                    )
                controls = solution.x[self.nx : self.neps].reshape(self.n, 2)
                prior = np.array([previous.acceleration, previous.steering])
                differences = np.diff(np.vstack((prior, controls)), axis=0)
                violation = max(
                    float(np.max(np.abs(differences) - self._slew)),
                    float(np.max(controls[:, 0] - c.acceleration_max_mps2)),
                    float(np.max(c.acceleration_min_mps2 - controls[:, 0])),
                    float(np.max(np.abs(controls[:, 1]) - c.steering_max_rad)),
                )
                if final_pass and violation >= 1e-2:
                    return self._failure(
                        "hard_constraint_violation",
                        status=info.status,
                        iterations=info.iter,
                        seconds=seconds,
                        observed=True,
                    )
        except Exception as error:
            return self._failure(
                "solver_error", status=str(error), seconds=seconds, observed=True
            )
        # Remove numerical solver tolerances before the shared final slew limiter.
        prior = np.array([previous.acceleration, previous.steering])
        for k in range(self.n):
            controls[k] = np.clip(
                controls[k],
                [c.acceleration_min_mps2, -c.steering_max_rad],
                [c.acceleration_max_mps2, c.steering_max_rad],
            )
            controls[k] = np.clip(controls[k], prior - self._slew, prior + self._slew)
            prior = controls[k]
        self.x_prev, self.y_prev = solution.x.copy(), solution.y.copy()
        self.x_prev[self.nx : self.neps] = controls.ravel()
        prediction = self._rollout(initial, controls, leader_speed)
        difference = prediction[1:, :2] - initial[:2]
        rotation = np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])
        trajectory = difference @ rotation
        self._observed_on_failed_step = False
        self.previous = BicycleControl(*map(float, controls[0]))
        return LTVMPCResult(
            command=self.previous,
            planned_trajectory_ego_xy=tuple(map(tuple, trajectory)),
            planned_commands=tuple(
                {"acceleration": float(a), "steering": float(d)} for a, d in controls
            ),
            predicted_minimum_clearance_m=float(prediction[1:, 6].min()),
            maximum_clearance_slack_m=max(
                0.0, float(solution.x[self.neps : self.nsv].max())
            ),
            solver_status=solution.info.status,
            solver_iterations=solution.info.iter,
            solve_seconds=seconds,
        )
