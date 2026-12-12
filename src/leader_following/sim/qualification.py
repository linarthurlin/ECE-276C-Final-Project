"""Owned object-sensor qualification; RGB is optional observer-only output."""

import argparse
import base64
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from leader_following.config import file_digest, load_benchmark, sensor_profile
from leader_following.sim.scoring_geometry import capture_geometry_receipt
from leader_following.sim.ego_motion import (
    TELEMETRY_CONTRACT,
    front_wheel_angle_sample,
    planar_speed_mps,
)
from leader_following.control.action_mapping import (
    ActionCalibration,
    ActionMapper,
    AccelerationServo,
)
from leader_following.control.following import FollowingController
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import (
    PlanarPose,
    SensorTruth,
    VirtualMobileye,
)
from leader_following.sim.carla_session import CarlaSession
from leader_following.sim.offscreen_smoke import verify_offscreen_smoke
from leader_following.sim.server_manager import (
    ManagedServer,
    ServerOptions,
    port_available,
)

from leader_following.sim.vehicle_physics import (
    ScenarioDriver,
    observer_geometry,
    settled,
    apply_vehicle_controls,
    validate_timestep,
    control_stride,
    tick_control_interval,
)

AVAILABLE_METHODS = ("baseline", "raw_matched", "classical_kf", "classical_rts")
DIAGNOSTIC_METHODS = ("oracle_observed",)
NEURAL_METHODS = ("rtsnet_history", "rtsnet_ltv_mpc")
MPC_METHODS = ("raw_ltv_mpc", "classical_rts_ltv_mpc")
CAMERA_WARMUP_TICKS = 3
SHARED_PATH_POLICY_FILES = (
    "control/baseline.py",
    "control/following.py",
    "control/live_history.py",
    "control/path_distance.py",
)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_SEALED_ROUTE_ID = "Town05-0197b37e50f4"
_SEALED_FAMILY_ID = "Town05-family-3aa99dadefe6"
_SEALED_ROUTE_SHA256 = "0197b37e50f42125d819a33d86a9d1b0d9fa0086df5e0f3eef90d7281ecd84c7"


def _camera_sensor_tick(camera_config, world_dt):
    period = camera_config.get("period_seconds")
    if (
        not isinstance(period, (int, float))
        or isinstance(period, bool)
        or not math.isfinite(period)
        or period <= 0
        or not math.isclose(period, world_dt, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError("camera period must equal physics timestep")
    return float(period)


def _bounded_unscored_warmup(session):
    """Advance all modes by the same bounded, unarchived physics warmup."""
    frames = [session.tick() for _ in range(CAMERA_WARMUP_TICKS)]
    return {
        "ticks": len(frames),
        "first_frame": frames[0] if frames else None,
        "last_frame": frames[-1] if frames else None,
    }


def _shared_path_policy_sha256(repository_root=None):
    root = (
        Path(repository_root)
        if repository_root is not None
        else Path(__file__).resolve().parents[3]
    )
    entries = {
        relative: file_digest(root / "src" / "leader_following" / relative)
        for relative in SHARED_PATH_POLICY_FILES
    }
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _archive_control_reference(controller, decision):
    """Serialize the used reference after timing, in its estimated odometry frame.

    No fit or ground-truth alignment is performed here. In particular a restricted
    segment keeps its original polynomial normalization, not its published stop.
    """
    trace = controller.baseline.last_reference
    if decision is None or decision.used_fallback or trace is None:
        return None
    estimate, observation = controller.last_estimate, controller.last_observation
    raw = estimate.raw
    diagnostics = decision.history_diagnostics
    return {
        "schema_version": 1,
        "coordinate_frame": "ego_odometry_forward_left",
        "units": {"position": "m", "yaw": "rad"},
        "ego_pose": list(estimate.ego_odometry),
        "segment_key": [raw.odometry_epoch, raw.target_id, raw.acquisition_id],
        "capture_frame": observation.ego.frame,
        "capture_timestamp_s": observation.ego.timestamp,
        "polynomial_basis": "ascending_power",
        "parameterization": "u=(station-start)/(parameter_stop-start)",
        "segments": [
            {
                "start": segment.start,
                "stop": segment.stop,
                "parameter_stop": segment.start + segment.parameter_span,
                "coefficients": segment.coefficients.tolist(),
            }
            for segment in trace.segments
        ],
        "association": {
            "station": trace.ego_station,
            "point_xy_m": trace.ego_segment.sample(trace.ego_station).tolist(),
        },
        "leader_association": {
            "station": trace.leader_station,
            "point_xy_m": trace.leader_segment.sample(trace.leader_station).tolist(),
        },
        "preview": {
            "station": trace.preview_station,
            "point_xy_m": trace.preview_point.tolist(),
            "tangent_xy": trace.preview_tangent.tolist(),
            "ego_preview_xy_m": trace.ego_preview_point.tolist(),
        },
        "raw_observation_xy_m": raw.position_xy_m,
        "reduced_history_xy_m": decision.history,
        "committed_this_update": [
            asdict(point) for point in diagnostics.committed_points
        ]
        if diagnostics
        else None,
        "mutable_history": None,
        "refined_history": None,
    }


def load_development_scenario(path, scenario_id, config_sha256):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("config_sha256") != config_sha256:
        raise ValueError("Scenario roster must bind the same shared config")
    scenario = next((s for s in payload["scenarios"] if s["id"] == scenario_id), None)
    if scenario is None:
        raise ValueError("Unknown development scenario")
    if scenario.get("split") != "development" or scenario.get("map") not in (
        "Town01",
        "Town10HD",
    ):
        raise ValueError("Only isolated development maps may be selected")
    if any(
        key in scenario
        for key in (
            "controller",
            "history",
            "sensor",
            "limits",
            "spacing",
            "vehicle",
            "method",
        )
    ):
        raise ValueError("Scenario cannot override shared method components")
    if set(scenario.get("acceptance_criteria", {})) - {
        "scoring_duration_s",
        "minimum_scoring_progress_m",
    }:
        raise ValueError("Scenario cannot override shared safety/support criteria")
    return scenario


def _sealed_path(value, *, relative=False):
    """Confine new explicit-base references and legacy receipt paths to Project."""
    if not isinstance(value, str) or not value:
        raise ValueError("Sealed artifact needs a nonempty path")
    path = Path(value)
    if relative and path.is_absolute():
        raise ValueError("Authorization paths must be relative to project_root")
    path = (path if path.is_absolute() else _REPOSITORY_ROOT / path).resolve()
    if not path.is_relative_to(_REPOSITORY_ROOT.resolve()) or not path.is_file():
        raise ValueError("Sealed artifact must exist inside Project")
    return path


def _sealed_artifact(record):
    if not isinstance(record, dict):
        raise ValueError("Sealed artifact needs path and sha256")
    path = _sealed_path(record.get("path"), relative=True)
    if record.get("sha256") != file_digest(path):
        raise ValueError("Sealed artifact SHA256 mismatch")
    return path


def load_sealed_test_scenario(
    authorization_path, scenario_path, scenario_id, config_path, *, method,
    checkpoint=None, checkpoint_receipt=None,
):
    """Admit only a prebound post-formal-fit Town05 test, before native access.

    Seven explicit Project-relative path/hash records bind runtime_config,
    checkpoint, checkpoint_receipt, training_receipt, dataset_freeze,
    sealed_test_plan and sealed_scenario_roster. A/classical/B share this proof;
    only B receives checkpoint arguments or loads a neural module.
    """
    authorization_path = _sealed_path(str(authorization_path))
    auth = json.loads(authorization_path.read_text(encoding="utf-8"))
    if (type(auth.get("schema_version")) is not int or auth.get("schema_version") != 1
            or auth.get("scope") != "formal_sealed_benchmark"
            or auth.get("path_base") != "project_root"):
        raise ValueError("Explicit formal sealed benchmark authorization required")
    names = ("runtime_config", "checkpoint", "checkpoint_receipt", "training_receipt",
             "dataset_freeze", "sealed_test_plan", "sealed_scenario_roster")
    paths = {name: _sealed_artifact(auth.get(name)) for name in names}
    if paths["runtime_config"] != _sealed_path(str(config_path)):
        raise ValueError("Authorization runtime config does not match run")
    if paths["sealed_scenario_roster"] != _sealed_path(str(scenario_path)):
        raise ValueError("Authorization scenario roster does not match run")
    config = load_benchmark(paths["runtime_config"])
    if config.get("experiment", {}).get("scored_frozen") is not True:
        raise ValueError("Sealed benchmark requires explicit scored_frozen=true")
    if method not in ("baseline", "classical_rts", "rtsnet_history"):
        raise ValueError("Sealed authorization admits only the paired A/classical/B arms")
    if method in NEURAL_METHODS and (
        checkpoint is None or checkpoint_receipt is None
        or _sealed_path(str(checkpoint)) != paths["checkpoint"]
        or _sealed_path(str(checkpoint_receipt)) != paths["checkpoint_receipt"]
    ):
        raise ValueError("Neural checkpoint flags must match sealed authorization")
    if method not in NEURAL_METHODS and (checkpoint is not None or checkpoint_receipt is not None):
        raise ValueError("Non-neural arms cannot receive checkpoint flags")
    def read(name):
        return json.loads(paths[name].read_text(encoding="utf-8"))
    accepted, training, frozen = read("checkpoint_receipt"), read("training_receipt"), read("dataset_freeze")
    if (accepted.get("status") != "PASS" or accepted.get("final_test_read") is not False
            or any(accepted.get("checks", {}).get(k) != "PASS"
                   for k in ("fidelity", "validation", "provenance", "runtime_latency"))):
        raise ValueError("All four post-fit checkpoint gates must PASS before heldout access")
    if (accepted.get("checkpoint_sha256") != auth["checkpoint"]["sha256"]
            or accepted.get("config_sha256") != auth["runtime_config"]["sha256"]
            or accepted.get("model_source_sha256") != file_digest(
                Path(__file__).resolve().parents[1] / "models" / "rtsnet.py")
            or accepted.get("training_receipt_sha256") != auth["training_receipt"]["sha256"]):
        raise ValueError("Accepted checkpoint receipt bindings disagree")
    if (frozen.get("status") != "FROZEN_QA_PASS_READY_FOR_FORMAL_TRAINING"
            or frozen.get("scope") != "Formal Round2 dataset, no additional pilot fits"
            or (_REPOSITORY_ROOT / frozen.get("fit", "")).resolve() != paths["training_receipt"].parent
            or frozen.get("raw_summary_sha256") != training.get("physical_qualification", {}).get("sha256")
            or frozen.get("config_sha256") != training.get("config_sha256")
            or training.get("status") != "candidate_pending_root_fidelity_validation"
            or frozen.get("full_causal_trajectories") is not True
            or training.get("training", {}).get("max_training_rows", False) is not None
            or training.get("training", {}).get("completed_epochs", 0) < 1
            or training.get("execution", {}).get("optimizer_steps", 0) < 1):
        raise ValueError("Training receipt is not bound to the closed formal dataset freeze")
    raw_summary = _sealed_path(frozen.get("raw_summary"))
    if (file_digest(raw_summary) != frozen["raw_summary_sha256"]
            or raw_summary != _sealed_path(training["physical_qualification"].get("path"))
            or _sealed_artifact(frozen.get("scored_runtime_config")) != paths["runtime_config"]):
        raise ValueError("Closed formal source or scored config identity changed")
    train_weights = paths["training_receipt"].parent / training.get("checkpoint", {}).get("path", "")
    if (train_weights.resolve() != paths["checkpoint"]
            or training.get("checkpoint", {}).get("sha256") != auth["checkpoint"]["sha256"]):
        raise ValueError("Formal training checkpoint does not match authorization")
    manifest_hashes = frozen.get("manifest_hashes")
    manifests = training.get("manifests", [])
    if not isinstance(manifest_hashes, dict) or not manifest_hashes or not manifests:
        raise ValueError("Formal manifest identities are required")
    frozen_manifests = {_sealed_path(k): v for k, v in manifest_hashes.items()}
    training_manifests = {_sealed_path(r["path"]): r["sha256"] for r in manifests}
    if (len(frozen_manifests) != len(manifest_hashes) or len(training_manifests) != len(manifests)
            or frozen_manifests != training_manifests
            or any(r.get("split") not in ("train", "validation") for r in manifests)
            or any(file_digest(k) != v for k, v in frozen_manifests.items())):
        raise ValueError("Formal dataset manifest identities disagree")
    training_config_path = _sealed_path(frozen.get("config"))
    training_config = load_benchmark(training_config_path)
    equivalence = accepted.get("configuration_equivalence", {})
    train_digest = file_digest(training_config_path)
    comparable = {**config, "experiment": {**config["experiment"],
        "scored_frozen": training_config.get("experiment", {}).get("scored_frozen")}}
    training_flag = training_config.get("experiment", {}).get("scored_frozen")
    changes = [] if training_flag is True else [
        {"path": "experiment.scored_frozen", "training_value": False, "runtime_value": True}]
    if (train_digest != training.get("config_sha256")
            or train_digest != accepted.get("training_config_sha256")
            or equivalence.get("training_config_sha256") != train_digest
            or equivalence.get("runtime_config_sha256") != auth["runtime_config"]["sha256"]
            or equivalence.get("all_other_fields_identical") is not True
            or type(training_flag) is not bool
            or equivalence.get("administrative_changes") != changes
            or equivalence.get("kind") != ("scored_freeze_only" if changes else "identical_parsed_config")
            or json.dumps(comparable, sort_keys=True) != json.dumps(training_config, sort_keys=True)):
        raise ValueError("Only the accepted administrative scoring freeze may differ")
    for name in ("sealed_test_plan", "sealed_scenario_roster"):
        if _sealed_artifact(frozen.get(name)) != paths[name] or frozen[name]["sha256"] != auth[name]["sha256"]:
            raise ValueError("Sealed geometry was not bound in the formal dataset freeze")
    plan, payload = read("sealed_test_plan"), read("sealed_scenario_roster")
    anchor = plan.get("sealed_anchor", {})
    if (anchor.get("route_id") != _SEALED_ROUTE_ID or anchor.get("family_id") != _SEALED_FAMILY_ID
            or anchor.get("route_sha256") != _SEALED_ROUTE_SHA256
            or payload.get("config_sha256") != auth["runtime_config"]["sha256"]
            or payload.get("sealed_plan_sha256") != auth["sealed_test_plan"]["sha256"]
            or payload.get("final_test_measurements_read") is not False
            or payload.get("scenarios") != plan.get("scenarios")):
        raise ValueError("Scenario roster must preserve the prefrozen sealed plan and anchor")
    scenarios = payload.get("scenarios", [])
    if not scenarios or len({s.get("id") for s in scenarios}) != len(scenarios):
        raise ValueError("Sealed scenario IDs must be unique")
    for scenario in scenarios:
        coordinates = scenario.get("coordinates_carla_xyz")
        geometry_hash = hashlib.sha256(json.dumps(coordinates, separators=(",", ":"),
            allow_nan=False).encode()).hexdigest()
        if (scenario.get("split") != "final_test" or scenario.get("map") != "Town05"
                or scenario.get("route_id") != _SEALED_ROUTE_ID
                or scenario.get("family_id") != _SEALED_FAMILY_ID
                or scenario.get("route_sha256") != _SEALED_ROUTE_SHA256
                or geometry_hash != _SEALED_ROUTE_SHA256):
            raise ValueError("Only the complete original sealed Town05 anchor is admitted")
        if any(k in scenario for k in ("controller", "history", "sensor", "limits", "spacing", "vehicle", "method")):
            raise ValueError("Sealed scenario cannot override shared method components")
        if set(scenario.get("acceptance_criteria", {})) - {"scoring_duration_s", "minimum_scoring_progress_m"}:
            raise ValueError("Sealed scenario cannot override safety/support criteria")
    scenario = next((s for s in scenarios if s["id"] == scenario_id), None)
    if scenario is None:
        raise ValueError("Unknown prefrozen sealed scenario")
    return scenario, {"scope": "final_test", "authorization_sha256": file_digest(authorization_path),
        "authorization_path": str(authorization_path),
        "artifacts": {k: {"path": str(v), "sha256": auth[k]["sha256"]} for k, v in paths.items()},
        "all_four_checkpoint_gates": "PASS", "dataset_freeze_binding": "PASS"}


def _parity_hash(
    config_digest,
    map_name,
    route_digest,
    config,
    scoring_frames,
    profile,
    *,
    path_policy_sha256=None,
):
    """Hash common physical/scoring settings without method or output identity."""
    if path_policy_sha256 is None:
        path_policy_sha256 = _shared_path_policy_sha256()
    history = config["history"]
    payload = {
        "shared_config_sha256": config_digest,
        "shared_path_policy_sha256": path_policy_sha256,
        "map": map_name,
        "route_sha256": route_digest,
        "physics": config["physics_qualification"],
        "vehicle": config["vehicle"],
        "limits": config["limits"],
        "simulator": config["simulator"],
        "sensor": config["sensor"],
        "selected_sensor_profile": profile,
        "seed": config["experiment"]["groups"][0]["paired_seed"],
        "pre_roll_s": history["pre_roll_s"],
        "scoring_frames": scoring_frames,
        "scoring_duration_s": scoring_frames * config["controller"]["period_s"],
        "unscored_warmup_physics_ticks": CAMERA_WARMUP_TICKS,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _handoff_control(capture_control, bounds):
    """Translate captured CARLA actuation into bounded controller coordinates."""
    from leader_following.models.kinematic_bicycle import BicycleControl

    acceleration = (
        capture_control.throttle * bounds["full_throttle_acceleration_mps2"]
        - capture_control.brake * bounds["full_brake_deceleration_mps2"]
    )
    acceleration = float(
        np.clip(
            acceleration,
            bounds["acceleration_min_mps2"],
            bounds["acceleration_max_mps2"],
        )
    )
    steering = float(
        np.clip(
            -capture_control.steer * bounds["full_scale_steering_rad"],
            -bounds["steering_max_rad"],
            bounds["steering_max_rad"],
        )
    )
    return BicycleControl(acceleration, steering)


def _observe_handoff(controller, observation, capture_control, bounds):
    """Observe the fixed-handoff sample once and decide only with common support."""
    readiness = controller.observe(observation)
    if not readiness.ready:
        return readiness, None, None
    previous = _handoff_control(capture_control, bounds)
    controller.handoff(previous)
    return readiness, previous, controller.decide_prepared()


def _controller_for_method(
    config, method, *, config_path=None, checkpoint=None, checkpoint_receipt=None
):
    """Central live-method selection; Oracle evaluation adapters plug in here."""
    if method in NEURAL_METHODS:
        from leader_following.estimation.rtsnet_history import load_rtsnet_history

        smoother = load_rtsnet_history(
            checkpoint,
            checkpoint_receipt,
            config,
            config_path,
            deadline_s=config["controller"]["deadline_seconds"],
        )
        return FollowingController(
            config, method, enforce_support=True, history_smoother=smoother
        )
    if method == "oracle_observed":
        from leader_following.evaluation.live_oracle import ObservedOracleHistory

        controller = FollowingController(config, "raw_matched", enforce_support=True)
        adapter = controller.history_adapter
        controller.history_adapter = ObservedOracleHistory(
            "raw_matched",
            config,
            history_config=controller.baseline.config.history,
            preview_time_s=adapter.preview_time_s,
            projection_radius_m=adapter.projection_radius_m,
        )
        return controller
    return FollowingController(config, method, enforce_support=True)


def _set_oracle_capture_label(controller, snapshot, ego_id, leader_id):
    """Isolated diagnostic boundary: current relative XY, never latest velocity."""
    et = snapshot.find(ego_id).get_transform()
    lt = snapshot.find(leader_id).get_transform()
    dx, dy = lt.location.x - et.location.x, -(lt.location.y - et.location.y)
    yaw = -math.radians(et.rotation.yaw)
    relative = (
        math.cos(yaw) * dx + math.sin(yaw) * dy,
        -math.sin(yaw) * dx + math.cos(yaw) * dy,
    )
    controller.history_adapter.set_capture_label(
        int(snapshot.frame), float(snapshot.timestamp.elapsed_seconds), 1, relative
    )


def measurement_from_snapshot(sensor, snapshot, ego_id, leader_id):
    """Only this simulator boundary sees both actor snapshots; no velocity output."""
    ego, lead = snapshot.find(ego_id), snapshot.find(leader_id)
    if ego is None:
        raise ValueError("Ego actor missing from capture snapshot")

    def pose(actor):
        transform = actor.get_transform()
        return PlanarPose(
            float(transform.location.x),
            -float(transform.location.y),
            -math.radians(transform.rotation.yaw),
        )

    return sensor.sample(
        SensorTruth(
            float(snapshot.timestamp.elapsed_seconds),
            int(snapshot.frame),
            pose(ego),
            None if lead is None else pose(lead),
            1,
        )
    )


class ScenarioRoute:
    """Scenario generation only. Never passed into estimation or control."""

    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)
        self.stations = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(self.points[:, :2], axis=0), axis=1))
        ]
        if len(self.points) < 2 or not np.all(np.diff(self.stations) > 0):
            raise ValueError("Route must contain distinct ordered points")

    def pose(self, station, carla):
        station = float(np.clip(station, 0, self.stations[-1]))
        i = min(
            len(self.points) - 2,
            max(0, int(np.searchsorted(self.stations, station, side="right") - 1)),
        )
        fraction = (station - self.stations[i]) / (
            self.stations[i + 1] - self.stations[i]
        )
        p = self.points[i] + fraction * (self.points[i + 1] - self.points[i])
        dx, dy = self.points[i + 1, :2] - self.points[i, :2]
        return carla.Transform(
            carla.Location(x=float(p[0]), y=float(p[1]), z=float(p[2] + 0.4)),
            carla.Rotation(yaw=math.degrees(math.atan2(dy, dx))),
        )


def run(
    config_path,
    method,
    destination,
    profile=None,
    *,
    mode="batch",
    frames=None,
    live=False,
    third_person=False,
    diagnostic_no_collision_sensor=False,
    checkpoint=None,
    checkpoint_receipt=None,
    scenario_path=None,
    scenario_id=None,
    sealed_test_authorization=None,
    sensor_seed_override=None,
    round_label=None,
    system_version=None,
    experiment_round=None,
):
    if sensor_seed_override is not None and (
        type(sensor_seed_override) is not int or sensor_seed_override < 0
    ):
        raise ValueError("sensor seed must be a nonnegative integer")
    if method in NEURAL_METHODS and (
        checkpoint is None or checkpoint_receipt is None
    ):
        raise ValueError(
            "RTSNet history is not qualified; no accepted checkpoint exists"
        )
    if method not in (*AVAILABLE_METHODS, *DIAGNOSTIC_METHODS, *NEURAL_METHODS, *MPC_METHODS):
        raise ValueError(f"Method {method!r} is retired from live qualification")
    if method not in NEURAL_METHODS and (
        checkpoint is not None or checkpoint_receipt is not None
    ):
        raise ValueError("Checkpoint arguments apply only to RTSNet history")
    if (
        mode not in ("batch", "visualization")
        or (live or third_person)
        and mode != "visualization"
    ):
        raise ValueError("Observer cameras/live dashboard require visualization mode")
    if diagnostic_no_collision_sensor and (
        mode != "batch" or frames is None or frames > 30
    ):
        raise ValueError(
            "Collision-free diagnostic is limited to at most 30 batch frames"
        )
    config_path, destination = Path(config_path), Path(destination)
    config = load_benchmark(config_path)
    sealed_admission = None
    if sealed_test_authorization is not None:
        if scenario_path is None or scenario_id is None:
            raise ValueError("Sealed authorization requires scenario path and id")
        if (diagnostic_no_collision_sensor
                or sensor_seed_override not in (None, config["sensor"]["seed"])
                or profile not in (None, config["sensor"]["profile"])
                or frames not in (None, 500)
                or config["history"]["pre_roll_s"] != 15.
                or config["qualification"]["center_gap_m"] != 13.
                or config["qualification"]["pre_roll_speed_mps"] != 2.
                or config["qualification"]["frames"] != 500):
            raise ValueError("Sealed benchmark cannot override frozen sensing, horizon or safety")
    elif any(g.get("map") == "Town05" for g in config["experiment"]["groups"]):
        raise ValueError("Town05 requires explicit sealed test authorization")
    if sensor_seed_override is not None:
        config["sensor"]["seed"] = sensor_seed_override
    scenario = None
    if scenario_path is not None or scenario_id is not None:
        if scenario_path is None or scenario_id is None:
            raise ValueError("Both scenario path and scenario id are required")
        if sealed_test_authorization is None:
            scenario = load_development_scenario(
                scenario_path, scenario_id, file_digest(config_path)
            )
        else:
            scenario, sealed_admission = load_sealed_test_scenario(
                sealed_test_authorization, scenario_path, scenario_id, config_path,
                method=method, checkpoint=checkpoint, checkpoint_receipt=checkpoint_receipt,
            )
        group = {
            **config["experiment"]["groups"][0],
            "id": scenario["id"],
            "map": scenario["map"],
        }
        config["experiment"]["groups"] = [group]
        config["pilot"]["group"] = group["id"]
        config["qualification"]["leader_speed_schedule_kph"] = scenario[
            "leader_speed_schedule_kph"
        ]
    selected = profile or config["sensor"]["profile"]
    sensor_settings = sensor_profile(config, selected)
    world_dt = config["simulator"]["fixed_delta_seconds"]
    camera_sensor_tick_s = _camera_sensor_tick(config["camera"], world_dt)
    dt = config["controller"]["period_s"]
    stride = control_stride(world_dt, dt)
    if dt != sensor_settings.period_s:
        raise ValueError("Measurement and controller cadence must match")
    if sensor_settings.latency_s != 0:
        raise ValueError("Delayed live sensor operation is not qualified")
    count = config["qualification"]["frames"] if frames is None else frames
    if type(count) is not int or count < 1:
        raise ValueError("Capture frame count must be positive")
    executable = Path(config["simulator"]["executable"])
    verify_offscreen_smoke(Path(config["simulator"]["offscreen_receipt"]), executable)
    history_config = config["history"]
    pre_roll_frames = max(1, round(history_config["pre_roll_s"] / dt))
    acquisition_timeout_frames = max(
        1, round(history_config["acquisition_timeout_s"] / dt)
    )
    if pre_roll_frames > acquisition_timeout_frames:
        raise ValueError("Common pre-roll exceeds the acquisition timeout")
    controller = _controller_for_method(
        config,
        method,
        config_path=config_path,
        checkpoint=checkpoint,
        checkpoint_receipt=checkpoint_receipt,
    )
    controller.baseline.capture_reference = True
    checkpoint_sha256 = file_digest(checkpoint) if checkpoint is not None else None
    checkpoint_receipt_sha256 = (
        file_digest(checkpoint_receipt) if checkpoint_receipt is not None else None
    )
    reference_source_sha256 = {
        name: file_digest(Path(__file__).resolve().parents[1] / name)
        for name in (
            "control/baseline.py",
            "control/following.py",
            "sim/qualification.py",
        )
    }
    sensor = VirtualMobileye(sensor_settings, config["sensor"]["seed"])
    bounds = config["limits"]
    handoff_bounds = bounds
    mapper = ActionMapper(
        ActionCalibration(
            bounds["full_throttle_acceleration_mps2"],
            bounds["full_brake_deceleration_mps2"],
            bounds["full_scale_steering_rad"],
            -1,
            speed_knots_mps=tuple(
                config.get("actuation", {}).get("speed_knots_mps", ())
            ),
            drag_acceleration_mps2=tuple(
                config.get("actuation", {}).get("drag_acceleration_mps2", ())
            ),
            throttle_acceleration_mps2=tuple(
                config.get("actuation", {}).get("throttle_acceleration_mps2", ())
            ),
            brake_deceleration_mps2=tuple(
                config.get("actuation", {}).get("brake_deceleration_mps2", ())
            ),
        )
    )
    feedback_enabled = config.get("actuation", {}).get(
        "acceleration_feedback_enabled", False
    )
    if type(feedback_enabled) is not bool:
        raise ValueError("acceleration_feedback_enabled must be a bool")
    acceleration_servo = (
        AccelerationServo(
            mapper,
            gain_s_per_m=config["actuation"].get(
                "acceleration_feedback_gain_s_per_m", 1.0
            ),
        )
        if feedback_enabled
        else None
    )
    route_path = Path(scenario_path or config["qualification"]["route_path"])
    route_data = scenario or json.loads(route_path.read_text(encoding="utf-8"))
    first, last = (
        (0, len(route_data["coordinates_carla_xyz"]))
        if scenario
        else config["qualification"]["route_indices"]
    )
    route = ScenarioRoute(route_data["coordinates_carla_xyz"][first:last])
    route_digest = (
        hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
        if scenario
        else file_digest(route_path)
    )
    parity_hash = None
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, destination / "config.toml")
    if scenario:
        (destination / "scenario.json").write_text(
            json.dumps(scenario, indent=2), encoding="utf-8"
        )
    if sealed_admission is not None:
        shutil.copyfile(sealed_test_authorization, destination / "sealed-test-authorization.json")
    execution = config["execution"]
    manager = ManagedServer(
        ServerOptions(
            executable,
            port=execution["rpc_port"],
            traffic_manager_port=execution["traffic_manager_port"],
            startup_timeout=execution["startup_timeout_seconds"],
            offscreen_verified=True,
            log_path=destination / "server.log",
            temp_directory=destination / "temp",
        )
    )
    recorded, pre_roll_recorded, scoring_recorded = 0, 0, 0
    valid_count, fallback_count = 0, 0
    collisions = []
    outcome = "simulation_failure"
    runtime_settings = {}
    acquisition = {
        "outcome": "not_started",
        "reason": None,
        "guard_parameter": None,
        "association_distance_m": None,
        "distinct_points": 0,
        "latest_status": None,
        "handoff_frame": None,
        "handoff_timestamp": None,
    }
    phase_frame_bounds = {
        "pre_roll": {"first_frame": None, "last_frame": None},
        "scoring": {"first_frame": None, "last_frame": None},
    }
    scoring_positions, scoring_route_indices = [], []
    scoring_ego_speeds = []
    scoring_geometry = {"status": "REJECT", "reason": "scoring window not completed"}
    timings = []
    camera_timing = []
    third_person_timing = []
    camera_warmup = {"ticks": 0, "first_frame": None, "last_frame": None}
    path_policy_sha256 = _shared_path_policy_sha256()
    import carla

    def phase(message):
        with (destination / "phases.log").open("a", encoding="utf-8") as log:
            log.write(message + "\n")
        print(message, flush=True)

    phase("session.enter")
    try:
        with (
            CarlaSession(
                manager,
                config,
                config["pilot"]["group"],
                fixed_delta_seconds=world_dt,
                no_rendering_mode=mode == "batch",
                connection_timeout=120.0,
                rpc_timeout=120.0,
                phase_logger=phase,
            ) as session,
            ExitStack() as stack,
        ):
            phase("session.ready")
            session.prepare_episode()
            world = session.world
            settings = world.get_settings()
            runtime_settings = {
                key: getattr(settings, key)
                for key in (
                    "synchronous_mode",
                    "fixed_delta_seconds",
                    "no_rendering_mode",
                    "substepping",
                    "max_substep_delta_time",
                    "max_substeps",
                )
            }
            world.set_weather(carla.WeatherParameters.ClearNoon)
            library = world.get_blueprint_library()
            # Town11 streams tiles around the hero. An ordinary vehicle can
            # become dormant, disabling physics and blocking sensor attachment.
            ego_blueprint = library.find(config["vehicle"]["blueprint"])
            ego_blueprint.set_attribute("role_name", "hero")
            ego = session.own_actor(
                world.spawn_actor(ego_blueprint, route.pose(0, carla))
            )
            for _ in range(10):
                session.tick()
            phase("ego.state=" + str(ego.actor_state))
            if not ego.is_active:
                raise RuntimeError("Ego must be active before sensor attachment")
            gap = config["qualification"]["center_gap_m"]
            leader = session.own_actor(
                world.spawn_actor(
                    library.find(config["vehicle"]["leader_blueprint"]),
                    route.pose(gap, carla),
                )
            )
            phase("actors.ready")
            session.tick()
            if not diagnostic_no_collision_sensor:
                phase("collision.spawn.start")
                detector = session.own_actor(
                    world.spawn_actor(
                        library.find("sensor.other.collision"),
                        carla.Transform(),
                        attach_to=ego,
                    ),
                    sensor=True,
                )
                phase("collision.spawn.done")
                detector.listen(lambda event: collisions.append(event.frame))
            synchronizers = []
            camera = config["camera"]
            if mode == "visualization":
                from leader_following.sim.sensor_sync import FrameSynchronizer

                mounts = [
                    carla.Transform(
                        carla.Location(x=camera["forward_m"], z=camera["height_m"])
                    )
                ]
                if third_person:
                    mounts.append(
                        carla.Transform(
                            carla.Location(x=-6, z=4), carla.Rotation(pitch=-18)
                        )
                    )
                    (destination / "third_person").mkdir()
                for mount in mounts:
                    bp = library.find("sensor.camera.rgb")
                    for key, value in {
                        "image_size_x": camera["width"],
                        "image_size_y": camera["height"],
                        "fov": camera["fov_degrees"],
                        "sensor_tick": camera_sensor_tick_s,
                    }.items():
                        bp.set_attribute(key, str(value))
                    actor = session.own_actor(
                        world.spawn_actor(
                            bp,
                            mount,
                            attach_to=ego,
                            attachment_type=carla.AttachmentType.Rigid,
                        ),
                        sensor=True,
                    )
                    sync = FrameSynchronizer()
                    session.own_cleanup(sync.close)
                    actor.listen(sync.push)
                    synchronizers.append(sync)
            phase("capture.warmup.start")
            warmup_control = carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0)
            apply_vehicle_controls(
                session.client,
                [(actor, warmup_control) for actor in (ego, leader)],
            )
            camera_warmup = _bounded_unscored_warmup(session)
            phase(
                "capture.warmup.done ticks={} frames={}-{}".format(
                    camera_warmup["ticks"],
                    camera_warmup["first_frame"],
                    camera_warmup["last_frame"],
                )
            )
            dashboard = None
            if live:
                from leader_following.visualization.live_dashboard import LiveDashboard

                dashboard = stack.enter_context(LiveDashboard(mode="live-grid"))
            metadata = dict(
                group=config["pilot"]["group"],
                method=method,
                map=session.group["map"],
                weather="clear_dry",
                illumination="day",
                seed=session.group["paired_seed"],
                configuration_hash=file_digest(config_path),
                lifecycle="object sensor development",
            )
            parity_hash = _parity_hash(
                file_digest(config_path),
                session.group["map"],
                route_digest,
                config,
                count,
                selected,
                path_policy_sha256=path_policy_sha256,
            )
            # Both actors settle under normal physics. No pose/velocity
            # overwrites are allowed after initialization.
            for actor in (ego, leader):
                actor.set_simulate_physics(True)
                actor.set_enable_gravity(True)
            apply_vehicle_controls(
                session.client,
                [(actor, carla.VehicleControl(brake=1.0)) for actor in (ego, leader)],
            )
            physics = config["physics_qualification"]
            settling_rows = []
            window = max(2, round(physics["settle_window_s"] / world_dt))
            for _ in range(round(physics["settle_timeout_s"] / world_dt)):
                session.tick()
                snapshot = world.get_snapshot()
                row = {}
                for name, actor in (("ego", ego), ("leader", leader)):
                    state = snapshot.find(actor.id)
                    transform = state.get_transform()
                    row[name] = dict(
                        z_m=transform.location.z,
                        vertical_speed_mps=state.get_velocity().z,
                        pitch_deg=transform.rotation.pitch,
                        roll_deg=transform.rotation.roll,
                        active=bool(actor.is_active),
                    )
                settling_rows.append(row)
                if all(
                    settled(
                        [r[name] for r in settling_rows],
                        window,
                        physics["settle_vertical_speed_mps"],
                        physics["settle_vertical_drift_m"],
                        physics["attitude_limit_deg"],
                    )
                    for name in ("ego", "leader")
                ):
                    break
            else:
                raise RuntimeError("Physical settling timeout")
            (destination / "settling.json").write_text(
                json.dumps(settling_rows), encoding="utf-8"
            )
            settings = world.get_settings()
            settings.no_rendering_mode = mode == "batch"
            world.apply_settings(settings)
            session.tick()
            runtime_settings = {
                key: getattr(world.get_settings(), key) for key in runtime_settings
            }
            validate_timestep(runtime_settings)
            phase("measurement.mode.ready")
            previous_speed = None
            leader_driver = ScenarioDriver(
                route.points,
                config["vehicle"]["leader_wheelbase_m"],
                config["limits"]["full_scale_steering_rad"],
                maximum_throttle=config.get("scenario_driver", {}).get(
                    "leader_maximum_throttle", 0.65
                ),
            )
            ego_driver = ScenarioDriver(
                route.points,
                config["vehicle"]["wheelbase_m"],
                config["limits"]["full_scale_steering_rad"],
                maximum_throttle=config.get("scenario_driver", {}).get(
                    "ego_maximum_throttle", 0.65
                ),
            )
            schedule = np.asarray(
                config["qualification"]["leader_speed_schedule_kph"], dtype=float
            )
            with (
                (destination / "snapshots.jsonl").open(
                    "w", encoding="utf-8"
                ) as archive,
                (destination / "observations.jsonl").open(
                    "w", encoding="utf-8"
                ) as observations,
                (destination / "labels.jsonl").open("w", encoding="utf-8") as labels,
            ):
                acquisition["outcome"] = "pending"
                handoff_control = None
                for index in range(pre_roll_frames + count):
                    phase_name = "pre_roll" if index < pre_roll_frames else "scoring"
                    if phase_name == "pre_roll":
                        ego_speed_target = config["qualification"]["pre_roll_speed_mps"]
                        ego_pose = ego.get_transform()
                        ego_control = ego_driver.command(
                            (ego_pose.location.x, ego_pose.location.y),
                            ego_pose.rotation.yaw,
                            planar_speed_mps(ego),
                            ego_speed_target,
                            dt_s=dt,
                        )
                    else:
                        ego_control = None
                    schedule_time = (
                        max(0.0, (index - pre_roll_frames) * dt)
                        if scenario
                        else index * dt
                    )
                    speed = (
                        float(np.interp(schedule_time, schedule[:, 0], schedule[:, 1]))
                        / 3.6
                    )
                    leader_pose = leader.get_transform()
                    leader_control = leader_driver.command(
                        (leader_pose.location.x, leader_pose.location.y),
                        leader_pose.rotation.yaw,
                        planar_speed_mps(leader),
                        speed,
                        dt_s=dt,
                    )
                    commands = [(leader, carla.VehicleControl(**leader_control))]
                    if ego_control is not None:
                        commands.append((ego, carla.VehicleControl(**ego_control)))
                    apply_vehicle_controls(session.client, commands)
                    if leader_driver.index >= len(route.points) - 3:
                        outcome = "route_end"
                        break
                    if phase_name == "scoring" and not scoring_positions:
                        boundary = leader.get_transform().location
                        scoring_positions.append([boundary.x, boundary.y, boundary.z])
                        scoring_ego_speeds.append(float(planar_speed_mps(ego)))
                        scoring_route_indices.append(leader_driver.index)
                    if index == 0:
                        phase("tick.start")
                    frame, snapshot, averaged_yaw_rate, gyro_samples = (
                        tick_control_interval(session, stride, ego_id=ego.id)
                    )
                    if snapshot.frame != frame:
                        raise RuntimeError("Snapshot/capture frame mismatch")
                    es, ls = snapshot.find(ego.id), snapshot.find(leader.id)
                    capture_control = ego.get_control()
                    measured_speed = planar_speed_mps(es)
                    time = float(snapshot.timestamp.elapsed_seconds)
                    ego_input = EgoTelemetry(
                        frame,
                        time,
                        measured_speed,
                        averaged_yaw_rate,
                        front_wheel_angle_sample(ego, world, frame)["steering"],
                        0.0
                        if previous_speed is None
                        else (measured_speed - previous_speed) / dt,
                        float(capture_control.throttle),
                        float(capture_control.brake),
                        yaw_rate_interval_s=dt,
                        steering_is_actual=True,
                    )
                    previous_speed = measured_speed
                    measurement = measurement_from_snapshot(
                        sensor, snapshot, ego.id, leader.id
                    )
                    started = perf_counter()
                    observation = ObjectRuntimeObservation(ego_input, measurement)
                    if method == "oracle_observed":
                        _set_oracle_capture_label(
                            controller, snapshot, ego.id, leader.id
                        )
                    decision = None
                    elapsed = 0.0
                    mapped = None
                    if phase_name == "scoring":
                        if acquisition["outcome"] == "pending":
                            readiness, handoff_control, decision = _observe_handoff(
                                controller,
                                observation,
                                capture_control,
                                handoff_bounds,
                            )
                            acquisition.update(
                                outcome="ready" if readiness.ready else "failed",
                                reason=readiness.reason,
                                guard_parameter=readiness.guard_parameter,
                                association_distance_m=readiness.association_distance_m,
                                distinct_points=readiness.distinct_points,
                                latest_status=readiness.latest_status,
                                handoff_frame=frame,
                                handoff_timestamp=time,
                            )
                            if not readiness.ready:
                                outcome = "acquisition_failure"
                                break
                        else:
                            readiness = controller.observe(observation)
                            decision = controller.decide_prepared()
                        elapsed = perf_counter() - started
                        mapped = (
                            acceleration_servo.map(
                                decision.command,
                                measured_speed_mps=measured_speed,
                                measured_acceleration_mps2=ego_input.follower_acceleration_mps2,
                                applied_throttle=ego_input.throttle,
                                applied_brake=ego_input.brake,
                                dt_s=dt,
                            )
                            if acceleration_servo
                            else mapper.map(
                                decision.command, measured_speed_mps=measured_speed
                            )
                        )
                        apply_vehicle_controls(
                            session.client,
                            [(ego, carla.VehicleControl(**asdict(mapped)))],
                        )
                    else:
                        readiness = controller.observe(observation)
                        mapped = None
                    applied = capture_control
                    estimate = controller.last_estimate
                    valid_count += int(measurement.valid)
                    fallback_count += int(decision.used_fallback) if decision else 0
                    et, lt = es.get_transform(), ls.get_transform()
                    geometry = observer_geometry(
                        world,
                        ego,
                        leader,
                        snapshot,
                        physics["road_layer_tolerance_m"],
                    )
                    geometry["physical"]["ego"]["applied_control"] = {
                        key: getattr(capture_control, key)
                        for key in (
                            "throttle",
                            "brake",
                            "steer",
                            "hand_brake",
                            "reverse",
                        )
                    }
                    geometry["physical"]["ego"]["applied_control_source"] = (
                        "control captured with archived frame"
                    )
                    ego_position = [et.location.x, et.location.y, et.location.z]
                    lead_position = [lt.location.x, lt.location.y, lt.location.z]
                    if phase_name == "scoring":
                        scoring_positions.append(lead_position)
                        scoring_ego_speeds.append(float(planar_speed_mps(es)))
                        scoring_route_indices.append(leader_driver.index)
                    ox, oy, oyaw = estimate.ego_odometry
                    theta = -math.radians(et.rotation.yaw) - oyaw
                    c, s = math.cos(theta), math.sin(theta)

                    def to_world(point):
                        dx, dy = point[0] - ox, point[1] - oy
                        return [
                            ego_position[0] + c * dx - s * dy,
                            ego_position[1] - s * dx - c * dy,
                        ]

                    observed = {
                        "episode": destination.name,
                        "phase": phase_name,
                        "ego": asdict(ego_input),
                        "measurement": asdict(measurement),
                    }
                    label = {
                        "frame": frame,
                        "timestamp_s": time,
                        "ego_actor_origin_xyz_m": ego_position,
                        "leader_actor_origin_xyz_m": lead_position,
                        "ego_carla_yaw_rad": math.radians(et.rotation.yaw),
                        "leader_carla_yaw_rad": math.radians(lt.rotation.yaw),
                        "reference_point": "leader_actor_origin",
                    }
                    rgb = None
                    camera_pair = None
                    if synchronizers:
                        image = synchronizers[0].read(frame, timeout=10)
                        if (
                            abs(image.timestamp - time)
                            > camera["time_tolerance_seconds"]
                        ):
                            raise RuntimeError("Observer camera exposure mismatch")
                        camera_pair = {
                            "capture_frame": frame,
                            "capture_timestamp_s": time,
                            "front_frame": image.frame,
                            "front_timestamp_s": image.timestamp,
                        }
                        camera_timing.append(camera_pair.copy())
                        rgb = (
                            np.frombuffer(image.raw_data, np.uint8)
                            .reshape(camera["height"], camera["width"], 4)[:, :, 2::-1]
                            .tobytes()
                        )
                    chase = None
                    if len(synchronizers) > 1:
                        import cv2

                        image = synchronizers[1].read(frame, timeout=10)
                        if (
                            abs(image.timestamp - time)
                            > camera["time_tolerance_seconds"]
                        ):
                            raise RuntimeError("Chase exposure mismatch")
                        camera_pair.update(
                            chase_frame=image.frame,
                            chase_timestamp_s=image.timestamp,
                        )
                        third_person_timing.append([frame, time, image.timestamp])
                        bgr = np.frombuffer(image.raw_data, np.uint8).reshape(
                            camera["height"], camera["width"], 4
                        )[:, :, :3]
                        chase = f"third_person/{frame:06d}.jpg"
                        if not cv2.imwrite(str(destination / chase), bgr):
                            raise RuntimeError("Observer image write failed")
                    recorded_snapshot = {
                        "control_reference": _archive_control_reference(
                            controller, decision
                        ),
                        "phase": phase_name,
                        "scoring_frame": (
                            index - pre_roll_frames + 1
                            if phase_name == "scoring"
                            else None
                        ),
                        "camera": {
                            "frame": frame,
                            "timestamp": time,
                            "width": camera["width"],
                            "height": camera["height"],
                            "rgb": {"rgb_base64": base64.b64encode(rgb).decode()}
                            if rgb
                            else None,
                        },
                        "observation": {**asdict(ego_input), "phase": phase_name},
                        "measurement": {**asdict(measurement), "phase": phase_name},
                        "observer": {
                            "follower_position": ego_position,
                            "leader_position": lead_position,
                            "follower_heading_rad": math.radians(et.rotation.yaw),
                            "leader_heading_rad": math.radians(lt.rotation.yaw),
                            "leader_speed_mps": float(planar_speed_mps(ls)),
                            "center_distance_m": math.dist(ego_position, lead_position),
                            "body_rectangles": geometry["body_rectangles"],
                            "physical": geometry["physical"],
                            "ego_gyro_interval_samples_rps": gyro_samples,
                        },
                        "controller": {
                            "status": "pre_roll_observe_only"
                            if decision is None
                            else decision.status,
                            "used_fallback": False
                            if decision is None
                            else decision.used_fallback,
                            "total_seconds": elapsed,
                            "solve_seconds": decision.solve_seconds if decision else None,
                            "planned_commands": decision.planned_commands if decision else (),
                            "deadline_missed": decision is not None
                            and elapsed > config["controller"]["deadline_seconds"],
                            "acceleration_request_mps2": None
                            if decision is None
                            else decision.command.acceleration,
                            "steering_request_rad": None
                            if decision is None
                            else decision.command.steering,
                            "readiness": asdict(readiness),
                            "handoff_previous_control": asdict(handoff_control)
                            if phase_name == "scoring"
                            and acquisition["handoff_frame"] == frame
                            else None,
                            "history_diagnostics": asdict(decision.history_diagnostics)
                            if decision and decision.history_diagnostics
                            else None,
                            "baseline_longitudinal": asdict(
                                decision.baseline_longitudinal
                            )
                            if decision and decision.baseline_longitudinal
                            else None,
                            "applied": {
                                key: getattr(applied, key)
                                for key in ("throttle", "brake", "steer")
                            },
                            "command_sent": None if mapped is None else asdict(mapped),
                            "command_sent_frame": None if mapped is None else frame,
                            "earliest_effect_frame": None
                            if mapped is None
                            else frame + 1,
                            "applied_capture_frame": frame,
                            "application_frame": None,
                            "application_timestamp": None,
                            "diagnostics": {
                                "observation_age_s": time
                                - measurement.measurement_timestamp,
                                "estimated_leader_speed_mps": estimate.leader_speed_mps,
                                "predicted_minimum_clearance_m": decision.predicted_minimum_clearance_m if decision else None,
                                "maximum_clearance_slack_m": decision.maximum_clearance_slack_m if decision else None,
                                "solver_status": decision.solver_status if decision else None,
                                "solver_iterations": decision.solver_iterations if decision else None,
                                "planned_trajectory_ego_xy": decision.planned_trajectory_ego_xy if decision else (),
                                "acquisition_reason": readiness.reason,
                                "guard_parameter": readiness.guard_parameter,
                                "association_distance_m": readiness.association_distance_m,
                                "distinct_points": readiness.distinct_points,
                                "latest_status": readiness.latest_status,
                            },
                        },
                        "bev": {
                            "route": route.points[:, :2].tolist(),
                            "historical": [to_world(p) for p in decision.history]
                            if decision
                            else [],
                            "forecast": [],
                            "ego_plan": [to_world((ox + math.cos(oyaw)*px - math.sin(oyaw)*py,
                                                    oy + math.sin(oyaw)*px + math.cos(oyaw)*py))
                                         for px,py in decision.planned_trajectory_ego_xy] if decision else [],
                        },
                        "estimated_leader_speed_mps": estimate.leader_speed_mps,
                        "estimated_leader_position_xy": estimate.raw.position_xy_m,
                        "lead_pose": [*measurement.relative_position_xy, 0]
                        if measurement.valid
                        else None,
                        "controller_mode": "object-sensor Unified LTV-MPC + CTH"
                        if method in (*MPC_METHODS, "rtsnet_ltv_mpc")
                        else "object-sensor LQR + CTH",
                        "experiment_round": int(experiment_round)
                        if experiment_round is not None
                        else (
                            5
                            if method in MPC_METHODS
                            else (
                                3
                                if "rtsnet_ltv_mpc"
                                in config.get("research", {}).get("official_methods", [])
                                else 2
                            )
                        ),
                        "third_person_path": chase,
                    }
                    archive.write(
                        json.dumps({"schema_version": 2, "snapshot": recorded_snapshot})
                        + "\n"
                    )
                    observations.write(json.dumps(observed) + "\n")
                    label["phase"] = phase_name
                    labels.write(json.dumps(label) + "\n")
                    recorded += 1
                    if phase_frame_bounds[phase_name]["first_frame"] is None:
                        phase_frame_bounds[phase_name]["first_frame"] = frame
                    phase_frame_bounds[phase_name]["last_frame"] = frame
                    if phase_name == "pre_roll":
                        pre_roll_recorded += 1
                    else:
                        scoring_recorded += 1
                    timings.append(elapsed)
                    if dashboard:
                        from leader_following.visualization.live_adapter import (
                            object_snapshot,
                        )
                        from leader_following.visualization.snapshot import CameraFrame

                        dashboard.publish(
                            object_snapshot(
                                CameraFrame(
                                    frame, time, rgb, camera["width"], camera["height"]
                                ),
                                ego_input,
                                measurement,
                                recorded_snapshot,
                                metadata,
                            )
                        )
                    if (index + 1) % 100 == 0:
                        print(
                            f"{recorded}/{pre_roll_frames + count} captures; scoring={scoring_recorded}/{count}, fallback={fallback_count}",
                            flush=True,
                        )
                    if collisions:
                        outcome = "collision"
                        break
                    if (
                        phase_name == "scoring"
                        and readiness.reason == "acquisition_timeout"
                    ):
                        outcome = "support_timeout"
                        break
                else:
                    outcome = "horizon_reached"
    finally:
        scoring_geometry = capture_geometry_receipt(
            route.points.tolist(),
            scoring_positions,
            scenario or {"geometry_class": "straight"},
            route_index_hints=scoring_route_indices,
            ego_speed_mps=scoring_ego_speeds,
        )
        if scoring_geometry["status"] != "PASS" and outcome == "horizon_reached":
            outcome = "geometry_rejected"
        manifest = {
            "schema_version": 2,
            "method": method,
            "round_label": round_label,
            "experiment_round": int(experiment_round)
            if experiment_round is not None
            else (
                5
                if method in MPC_METHODS
                else (
                    3
                    if "rtsnet_ltv_mpc"
                    in config.get("research", {}).get("official_methods", [])
                    else 2
                )
            ),
            "system_version": system_version,
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_receipt_sha256": checkpoint_receipt_sha256,
            "profile": selected,
            "scope": "sensor_smoke_unqualified"
            if diagnostic_no_collision_sensor
            else "final_test" if sealed_admission is not None else "development",
            "sealed_test_admission": sealed_admission,
            "group": config["pilot"]["group"],
            "map": config["experiment"]["groups"][0]["map"],
            "scenario": scenario,
            "scoring_geometry": scoring_geometry,
            "acceptance_criteria": scenario.get("acceptance_criteria", {})
            if scenario
            else {},
            "frames": recorded,
            "total_archive_frames": recorded,
            "pre_roll_frames": pre_roll_recorded,
            "scoring_frames": scoring_recorded,
            "pre_roll_duration_s": pre_roll_recorded * dt,
            "scoring_duration_s": scoring_recorded * dt,
            "expected_scoring_frames": count,
            "expected_scoring_duration_s": count * dt,
            "phase_frame_bounds": phase_frame_bounds,
            "fixed_horizon_completed": scoring_recorded == count
            and outcome == "horizon_reached",
            "acquisition": acquisition,
            "acquisition_timeout_frames": acquisition_timeout_frames,
            "parity_hash": parity_hash,
            "shared_path_policy_sha256": path_policy_sha256,
            "control_reference_archive": {
                "schema_version": 1,
                "coordinate_frame": "ego_odometry_forward_left",
                "source": "exact segments consumed by BaselineController.step",
                "serialization_timing": "after full controller timer",
                "unavailable": "null for pre-roll, fallback or no used reference",
                "source_sha256": reference_source_sha256,
            },
            "method_independent_parity": parity_hash is not None,
            "outcome": outcome,
            "collisions": None if diagnostic_no_collision_sensor else collisions,
            "collision_sensor_enabled": not diagnostic_no_collision_sensor,
            "sensor_model_version": config["sensor"]["model_version"],
            "capture_frame_stride": stride,
            "observer_camera": {
                "enabled": mode == "visualization",
                "configured_period_s": config["camera"]["period_seconds"],
                "sensor_tick_s": camera_sensor_tick_s
                if mode == "visualization"
                else None,
                "world_period_s": world_dt,
                "world_ticks_per_image": 1,
                "unscored_warmup": camera_warmup,
                "timestamp_tolerance_s": config["camera"]["time_tolerance_seconds"],
                "archived_frame_pairs": camera_timing,
            },
            "ego_telemetry_contract": TELEMETRY_CONTRACT,
            "ego_yaw_rate_source": "mean of ego angular velocity across physics ticks; no pose-derived correction",
            "sensor_profile": asdict(sensor_settings),
            "sensor_seed": config["sensor"]["seed"],
            "simulation_seed": config["experiment"]["groups"][0]["paired_seed"],
            "configuration_hash": file_digest(destination / "config.toml"),
            "route_sha256": route_digest,
            "runtime_settings": runtime_settings,
            "rendering_mode": mode,
            "camera_is_observer_only": True,
            "leader_motion_source": "scenario-only route driver through throttle/brake/steering; both vehicles use physics/gravity",
            "valid_measurements": valid_count,
            "fallback_frames": fallback_count,
            "control_latency_max_s": max(timings, default=None),
            "third_person": {
                "frames": len(third_person_timing),
                "frame_front_s_chase_s": third_person_timing,
                "attachment": "Rigid",
                "exposure_mode": "histogram",
                "settings": {
                    "relative_x": -6.0,
                    "relative_y": 0.0,
                    "relative_z": 4.0,
                    "pitch": -18.0,
                    "yaw": 0.0,
                    "roll": 0.0,
                    "fov": config["camera"]["fov_degrees"],
                    "image_width": config["camera"]["width"],
                    "image_height": config["camera"]["height"],
                },
            }
            if third_person
            else None,
            "server": {
                "pid": manager.pid,
                "exit_verified": manager.exit_verified,
                "ports_released": {str(p): port_available(p) for p in manager.ports},
            },
        }
        for name in ("snapshots.jsonl", "observations.jsonl", "labels.jsonl"):
            if (destination / name).exists():
                manifest[name.replace(".jsonl", "") + "_sha256"] = file_digest(
                    destination / name
                )
        (destination / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    parser.add_argument(
        "--method",
        default="baseline",
        choices=(*AVAILABLE_METHODS, *DIAGNOSTIC_METHODS, *NEURAL_METHODS, *MPC_METHODS),
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-receipt", type=Path)
    parser.add_argument("--scenario-path", type=Path)
    parser.add_argument("--scenario-id")
    parser.add_argument("--sealed-test-authorization", type=Path,
                        help="Post-formal-fit frozen Town05 benchmark authorization")
    parser.add_argument("--profile", choices=("zero", "low", "nominal", "high"))
    parser.add_argument("--sensor-seed", type=int)
    parser.add_argument("--round-label", help="Optional archival round label")
    parser.add_argument("--system-version", help="Optional frozen system identity")
    parser.add_argument("--experiment-round", type=int, default=None, help="Optional experiment round metadata override")
    parser.add_argument("--mode", choices=("batch", "visualization"), default="batch")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--third-person", action="store_true")
    parser.add_argument(
        "--diagnostic-no-collision-sensor",
        action="store_true",
        help="Unqualified bounded native-sensor diagnosis only",
    )
    args = parser.parse_args()
    manifest = run(
        args.config,
        args.method,
        args.output,
        args.profile,
        mode=args.mode,
        frames=args.frames,
        live=args.live,
        third_person=args.third_person,
        diagnostic_no_collision_sensor=args.diagnostic_no_collision_sensor,
        checkpoint=args.checkpoint,
        checkpoint_receipt=args.checkpoint_receipt,
        scenario_path=args.scenario_path,
        scenario_id=args.scenario_id,
        sealed_test_authorization=args.sealed_test_authorization,
        sensor_seed_override=args.sensor_seed,
        round_label=args.round_label,
        system_version=args.system_version,
        experiment_round=args.experiment_round,
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "method",
                    "group",
                    "frames",
                    "scoring_frames",
                    "outcome",
                    "acquisition",
                    "server",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
