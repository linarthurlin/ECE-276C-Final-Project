"""Shared object-measurement path following; no simulator or RGB dependencies."""

from dataclasses import dataclass
from math import isfinite
import numpy as np

from leader_following.control.baseline import (
    BaselineConfig,
    BaselineController,
    BaselineLongitudinal,
    HistoryConfig,
    LateralConfig,
    LongitudinalConfig,
    PathConfig,
    compute_path_associations_and_gap,
)
from leader_following.control.safe_control import ControlRateLimits, SafeController
from leader_following.control.live_history import (
    HistoryDiagnostics,
    HistoryReadiness,
    LiveHistoryAdapter,
)
from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.models.kinematic_bicycle import (
    BicycleControl,
    BicycleLimits,
)
from leader_following.runtime import ObjectRuntimeObservation


@dataclass(frozen=True)
class Decision:
    command: BicycleControl
    status: str
    history: tuple = ()
    used_fallback: bool = False
    baseline_longitudinal: BaselineLongitudinal | None = None
    readiness: HistoryReadiness | None = None
    history_diagnostics: HistoryDiagnostics | None = None
    planned_trajectory_ego_xy: tuple = ()
    planned_commands: tuple = ()
    predicted_minimum_clearance_m: float | None = None
    maximum_clearance_slack_m: float | None = None
    solver_status: str | None = None
    solver_iterations: int | None = None
    solve_seconds: float | None = None


class FollowingController:
    """Method A inserts raw compensated positions; latest velocity is shared.

    B remains gated on its real network and commitment qualification. There is
    no fallback that impersonates RTSNet using a classical or truth trajectory.
    """

    def __init__(
        self, config, method="baseline", *, enforce_support=False, history_smoother=None
    ):
        if method in ("rtsnet_history", "rtsnet_ltv_mpc"):
            if history_smoother is None:
                raise ValueError(
                    "RTSNet history is not qualified; no accepted checkpoint exists"
                )
            from leader_following.estimation.rtsnet_history import RTSNetHistoryAdapter

            if not isinstance(history_smoother, RTSNetHistoryAdapter):
                raise TypeError("RTSNet requires a validated history adapter")
            if not history_smoother.qualification_receipt_sha256:
                raise ValueError("RTSNet requires an accepted checkpoint receipt")
        elif history_smoother is not None:
            raise ValueError("Custom history smoother is reserved for qualified RTSNet")
        if method not in (
            "baseline",
            "raw_matched",
            "classical_kf",
            "classical_rts",
            "rtsnet_history",
            "raw_ltv_mpc",
            "classical_rts_ltv_mpc",
            "rtsnet_ltv_mpc",
        ):
            raise ValueError(f"Method {method!r} is retired")
        if type(enforce_support) is not bool:
            raise TypeError("enforce_support must be a bool")
        if method != "baseline" and "history" not in config:
            raise ValueError("History settings are required for matched methods")
        self.dt = config["controller"]["period_s"]
        self.estimator = ObjectStateEstimator(config["estimation"])
        limits, vehicle, spacing = (config[k] for k in ("limits", "vehicle", "spacing"))
        self.bounds = BicycleLimits(
            limits["acceleration_min_mps2"],
            limits["acceleration_max_mps2"],
            limits["steering_max_rad"],
            limits["speed_max_mps"],
        )
        rates = ControlRateLimits(
            limits["acceleration_rate_max_mps3"], limits["steering_rate_max_radps"]
        )
        self.acceleration_slew = self.dt * rates.acceleration_rate_max_mps3
        self.safe = SafeController(
            self.bounds,
            rates,
            sample_period_seconds=self.dt,
            braking_acceleration_mps2=config["controller"][
                "fallback_acceleration_mps2"
            ],
        )
        self.baseline = BaselineController(
            BaselineConfig(
                history=HistoryConfig(
                    stationary_distance_m=config["controller"]["history_spacing_m"]
                ),
                path=PathConfig(
                    backward_retention_m=config.get("path", {}).get(
                        "backward_retention_m", 50.0
                    )
                ),
                lateral=LateralConfig(
                    sample_time_s=self.dt,
                    front_axle_m=vehicle["wheelbase_m"] / 2,
                    rear_axle_m=vehicle["wheelbase_m"] / 2,
                    steering_max_rad=limits["steering_max_rad"],
                    steering_rate_max_rad_s=limits["steering_rate_max_radps"],
                ),
                longitudinal=LongitudinalConfig(
                    min_gap_m=spacing["minimum_bumper_gap_m"],
                    headway_s=spacing["headway_seconds"],
                    acceleration_min_mps2=limits["acceleration_min_mps2"],
                    acceleration_max_mps2=limits["acceleration_max_mps2"],
                ),
                ego_front_offset_m=vehicle["ego_front_offset_m"],
                leader_rear_offset_m=vehicle["leader_rear_offset_m"],
            )
        )
        self.previous = BicycleControl(0.0, 0.0)
        self.segment = None
        self.last_estimate = None
        self.last_observation = None
        self._last_timestamp = None
        self._pending = False
        self.method = method
        self.enforce_support = enforce_support
        self.history_adapter = None
        _history_strategy_map = {
            "baseline": "raw_matched",
            "raw_ltv_mpc": "raw_matched",
            "classical_rts_ltv_mpc": "classical_rts",
            "rtsnet_ltv_mpc": "rtsnet_history",
        }
        if method != "baseline" or enforce_support:
            strategy = _history_strategy_map.get(method, method)
            self.history_adapter = LiveHistoryAdapter(
                strategy,
                config,
                history_config=self.baseline.config.history,
                preview_time_s=self.baseline.config.lateral.preview_time_s,
                projection_radius_m=self.baseline.config.path.station_search_m,
                backward_retention_m=self.baseline.config.path.backward_retention_m,
                smoother=history_smoother,
            )

        self.mpc = None
        if method in ("raw_ltv_mpc", "classical_rts_ltv_mpc", "rtsnet_ltv_mpc"):
            from leader_following.control.ltv_mpc import LTVMPCController

            self.mpc = LTVMPCController(config)

    def observe(self, observation: ObjectRuntimeObservation) -> HistoryReadiness:
        self.baseline.last_reference = None
        if type(observation) is not ObjectRuntimeObservation:
            raise TypeError("Controller requires ObjectRuntimeObservation")
        estimate = self.estimator.update(observation)
        raw, ego = estimate.raw, observation.ego
        segment = (raw.odometry_epoch, raw.target_id, raw.acquisition_id)
        if segment != self.segment:
            self.baseline.reset()
            if self.mpc is not None:
                self.mpc.reset()
            self.segment = segment
        dt = (
            self.dt
            if self._last_timestamp is None
            else ego.timestamp - self._last_timestamp
        )
        self._last_timestamp = ego.timestamp
        if self.history_adapter is not None:
            readiness = self.history_adapter.update(estimate, ego, dt=dt)
            # During common acquisition this builds A's original raw path only;
            # no PI/LQR state advances until decide_prepared().
            if self.method == "baseline" and estimate.valid:
                self.baseline.path.add(raw.position_xy_m)
        else:
            readiness = HistoryReadiness(
                estimate.valid,
                "" if estimate.valid else estimate.reason,
                None,
                None,
                len(self.baseline.path.history.points),
                "valid_measurement" if estimate.valid else estimate.reason,
            )
        self.last_estimate = estimate
        self.last_observation = observation
        self._prepared_dt = dt
        self._pending = True
        return readiness

    def handoff(self, previous: BicycleControl) -> None:
        """Reset control-loop memory while retaining acquired estimator/history state."""
        if (
            type(previous) is not BicycleControl
            or not all(
                isfinite(value) for value in (previous.acceleration, previous.steering)
            )
            or not (
                self.bounds.acceleration_min_mps2
                <= previous.acceleration
                <= self.bounds.acceleration_max_mps2
                and abs(previous.steering) <= self.bounds.steering_max_rad
            )
        ):
            raise ValueError("Invalid handoff control")
        self.baseline.longitudinal.reset()
        self.baseline._ego_station = None
        self.baseline._preview_station = None
        self.previous = previous
        if self.mpc is not None:
            self.mpc.handoff(previous)

    def decide_prepared(self) -> Decision:
        self.baseline.last_reference = None
        if (
            not self._pending
            or self.last_estimate is None
            or self.last_observation is None
        ):
            raise RuntimeError("A fresh observation is required before deciding")
        self._pending = False
        estimate, observation = self.last_estimate, self.last_observation
        raw, ego = estimate.raw, observation.ego
        readiness = self._readiness_for_last_observation
        diagnostics = (
            None if self.history_adapter is None else self.history_adapter.diagnostics
        )
        if not estimate.valid or (
            (self.enforce_support or self.method != "baseline") and not readiness.ready
        ):
            self.previous = self.safe.stop_for_tracking_loss(
                self.previous, follower_speed_mps=ego.follower_speed_mps
            )
            if self.mpc is not None:
                self.mpc.notify_fallback(self.previous, ego)
            return Decision(
                self.previous,
                estimate.reason or readiness.reason,
                self._history_points(),
                True,
                readiness=readiness,
                history_diagnostics=diagnostics,
            )
        x, y, yaw = estimate.ego_odometry
        external_segments = (
            None
            if self.method == "baseline"
            else self.history_adapter.reference_segments
        )
        if self.mpc is not None:
            return self._decide_mpc(
                estimate, ego, readiness, diagnostics, external_segments
            )
        result = self.baseline.step(
            ego_position=(x, y),
            ego_yaw=yaw,
            ego_speed=ego.follower_speed_mps,
            ego_yaw_rate=ego.follower_yaw_rate_rps,
            ego_acceleration=ego.follower_acceleration_mps2,
            ego_steering=ego.steering,
            leader_position=raw.position_xy_m,
            leader_speed=estimate.leader_speed_mps,
            leader_yaw=estimate.leader_heading_rad,
            measured=self.method == "baseline",
            dt=self._prepared_dt,
            reference_segments=external_segments,
            physical_station_metric=self.history_adapter is not None,
        )
        acceleration = float(
            np.clip(
                result.acceleration_mps2,
                self.previous.acceleration - self.acceleration_slew,
                self.previous.acceleration + self.acceleration_slew,
            )
        )
        if ego.follower_speed_mps >= self.bounds.speed_max_mps:
            acceleration = min(acceleration, 0.0)
        self.previous = BicycleControl(acceleration, result.steering_rad)
        return Decision(
            self.previous,
            self.method,
            self._history_points(),
            baseline_longitudinal=result.longitudinal,
            readiness=readiness,
            history_diagnostics=diagnostics,
        )

    def _decide_mpc(self, estimate, ego, readiness, diagnostics, segments):
        x, y, yaw = estimate.ego_odometry
        try:
            trace, gap = compute_path_associations_and_gap(
                segments,
                config=self.baseline.config,
                ego_position=(x, y),
                ego_yaw=yaw,
                ego_speed=ego.follower_speed_mps,
                leader_position=estimate.raw.position_xy_m,
                leader_speed=estimate.leader_speed_mps,
                leader_yaw=estimate.leader_heading_rad,
                near_ego_station=self.history_adapter._near_station,
                near_preview_station=self.baseline._preview_station,
                physical_station_metric=True,
            )
        except (AssertionError, ValueError, FloatingPointError, np.linalg.LinAlgError):
            self.baseline.last_reference = None
            self.previous = self.safe.stop_for_tracking_loss(
                self.previous, follower_speed_mps=ego.follower_speed_mps
            )
            self.mpc.notify_fallback(self.previous, ego)
            return Decision(
                self.previous,
                "invalid_association",
                self._history_points(),
                True,
                readiness=readiness,
                history_diagnostics=diagnostics,
                solver_status="not_run",
            )
        self.baseline.last_reference = trace
        self.baseline._ego_station = trace.ego_station
        self.baseline._preview_station = trace.preview_station
        result = self.mpc.step(
            segments=segments,
            ego_position=(x, y),
            yaw=yaw,
            speed=ego.follower_speed_mps,
            actual_steering=ego.steering,
            leader_speed=estimate.leader_speed_mps,
            along_path_gap=gap,
            ego_station=trace.ego_station,
            previous=self.previous,
            dt=self._prepared_dt,
            segment_key=self.segment,
        )
        telemetry = {
            name: getattr(result, name)
            for name in (
                "planned_trajectory_ego_xy",
                "planned_commands",
                "predicted_minimum_clearance_m",
                "maximum_clearance_slack_m",
                "solver_status",
                "solver_iterations",
                "solve_seconds",
            )
        }
        failed = result.command is None
        if failed:
            self.previous = self.safe.stop_for_tracking_loss(
                self.previous, follower_speed_mps=ego.follower_speed_mps
            )
            self.mpc.notify_fallback(self.previous, ego)
        else:
            self.previous = result.command
        longitudinal = BaselineLongitudinal(
            gap,
            max(
                self.baseline.config.longitudinal.min_gap_m,
                self.baseline.config.longitudinal.headway_s * estimate.leader_speed_mps,
            ),
            estimate.leader_speed_mps,
            estimate.leader_speed_mps - ego.follower_speed_mps,
            self.previous.acceleration,
            0.0,
            0.0,
        )
        return Decision(
            self.previous,
            result.failure_reason if failed else self.method,
            self._history_points(),
            failed,
            longitudinal,
            readiness,
            diagnostics,
            **telemetry,
        )

    def step(self, observation: ObjectRuntimeObservation) -> Decision:
        self.observe(observation)
        return self.decide_prepared()

    @property
    def _readiness_for_last_observation(self):
        if self.history_adapter is not None:
            return self.history_adapter.readiness
        estimate = self.last_estimate
        return HistoryReadiness(
            estimate.valid,
            "" if estimate.valid else estimate.reason,
            None,
            None,
            len(self.baseline.path.history.points),
            "valid_measurement" if estimate.valid else estimate.reason,
        )

    def _history_points(self):
        if self.method != "baseline" or self.enforce_support:
            return self.history_adapter.path.reduced_points
        return self.baseline.path.history.points
