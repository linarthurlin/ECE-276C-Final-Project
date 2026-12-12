from types import SimpleNamespace

import leader_following.sim.qualification as qualification
from leader_following.models.kinematic_bicycle import BicycleControl
from leader_following.sim.qualification import (
    _handoff_control,
    _observe_handoff,
    _parity_hash,
    load_development_scenario,
)


def test_scenario_selection_preserves_base_config_and_rejects_sealed_maps(tmp_path):
    import json
    import pytest

    path = tmp_path / "scenarios.json"
    definition = {
        "id": "curve",
        "split": "development",
        "map": "Town01",
        "acceptance_criteria": {
            "scoring_duration_s": 25.0,
            "minimum_scoring_progress_m": 20.0,
        },
    }
    payload = {"config_sha256": "a" * 64, "scenarios": [definition]}
    path.write_text(json.dumps(payload))
    assert load_development_scenario(path, "curve", "a" * 64) == definition
    definition["map"] = "Town05"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="development maps"):
        load_development_scenario(path, "curve", "a" * 64)
    definition["map"] = "Town01"
    definition["controller"] = {"gain": 999}
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="override"):
        load_development_scenario(path, "curve", "a" * 64)


def _bounds():
    return {
        "full_throttle_acceleration_mps2": 4.0,
        "full_brake_deceleration_mps2": 8.0,
        "full_scale_steering_rad": 0.5,
        "acceleration_min_mps2": -5.0,
        "acceleration_max_mps2": 2.0,
        "steering_max_rad": 0.3,
    }


def test_handoff_control_uses_actual_pedals_and_signed_steering():
    control = SimpleNamespace(throttle=0.25, brake=0.1, steer=-0.2)

    result = _handoff_control(control, _bounds())
    assert abs(result.acceleration - 0.2) < 1e-12
    assert result.steering == 0.1


def test_failed_common_handoff_does_not_decide_or_advance_controller():
    class Controller:
        def __init__(self):
            self.calls = []

        def observe(self, observation):
            self.calls.append(("observe", observation))
            return SimpleNamespace(ready=False)

        def handoff(self, previous):
            self.calls.append(("handoff", previous))

        def decide_prepared(self):
            self.calls.append(("decide",))
            return "decision"

    controller = Controller()
    readiness, previous, decision = _observe_handoff(
        controller,
        "handoff observation",
        SimpleNamespace(throttle=0.0, brake=0.0, steer=0.0),
        _bounds(),
    )

    assert not readiness.ready
    assert previous is None
    assert decision is None
    assert controller.calls == [("observe", "handoff observation")]


def test_ready_handoff_preserves_current_sample_and_decides_exactly_once():
    class Controller:
        calls = []

        def observe(self, observation):
            self.calls.append(("observe", observation))
            return SimpleNamespace(ready=True)

        def handoff(self, previous):
            self.calls.append(("handoff", previous))

        def decide_prepared(self):
            self.calls.append(("decide",))
            return "scoring decision"

    controller = Controller()
    readiness, previous, decision = _observe_handoff(
        controller,
        "handoff observation",
        SimpleNamespace(throttle=0.25, brake=0.0, steer=0.1),
        _bounds(),
    )

    assert readiness.ready
    assert previous == BicycleControl(1.0, -0.05)
    assert decision == "scoring decision"
    assert controller.calls == [
        ("observe", "handoff observation"),
        ("handoff", previous),
        ("decide",),
    ]


def test_parity_hash_is_common_configuration_and_horizon_only():
    config = {
        "history": {"pre_roll_s": 15.0},
        "physics_qualification": {"settle_timeout_s": 5.0},
        "vehicle": {"blueprint": "vehicle.a"},
        "limits": {"steering_max_rad": 0.3},
        "simulator": {"fixed_delta_seconds": 0.1},
        "controller": {"period_s": 0.1},
        "sensor": {"profile": "nominal", "seed": 276},
        "experiment": {"groups": [{"paired_seed": 7}]},
    }
    args = ("shared-config", "Town01", "route-hash", config)

    assert _parity_hash(*args, 250, "nominal") == _parity_hash(*args, 250, "nominal")
    assert _parity_hash(*args, 250, "nominal") != _parity_hash(*args, 60, "nominal")
    assert _parity_hash(*args, 250, "nominal") != _parity_hash(*args, 250, "low")
    sensor_seed_hash = _parity_hash(*args, 250, "nominal")
    config["sensor"]["seed"] = 277
    assert _parity_hash(*args, 250, "nominal") != sensor_seed_hash
    assert _parity_hash(*args, 250, "nominal", path_policy_sha256="a" * 64) != (
        _parity_hash(*args, 250, "nominal", path_policy_sha256="b" * 64)
    )


def test_camera_sensor_tick_uses_and_validates_world_frame_period():
    import pytest

    assert callable(getattr(qualification, "_camera_sensor_tick", None))
    assert qualification._camera_sensor_tick({"period_seconds": 0.01}, 0.01) == 0.01
    with pytest.raises(ValueError, match="camera period must equal physics timestep"):
        qualification._camera_sensor_tick({"period_seconds": 0.05}, 0.01)


def test_camera_warmup_is_bounded_and_reports_unscored_frames():
    class Session:
        def __init__(self):
            self.frame = 40
            self.ticks = []

        def tick(self):
            self.frame += 1
            self.ticks.append(self.frame)
            return self.frame

    session = Session()
    assert callable(getattr(qualification, "_bounded_unscored_warmup", None))
    result = qualification._bounded_unscored_warmup(session)

    assert session.ticks == [41, 42, 43]
    assert result == {"ticks": 3, "first_frame": 41, "last_frame": 43}


def test_path_policy_digest_covers_all_shared_path_files(tmp_path):
    paths = (
        "control/baseline.py",
        "control/following.py",
        "control/live_history.py",
        "control/path_distance.py",
    )
    for index, relative in enumerate(paths):
        path = tmp_path / "src" / "leader_following" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"policy-{index}", encoding="utf-8")

    assert callable(getattr(qualification, "_shared_path_policy_sha256", None))
    first = qualification._shared_path_policy_sha256(tmp_path)
    assert first == qualification._shared_path_policy_sha256(tmp_path)
    changed = tmp_path / "src" / "leader_following" / paths[-1]
    changed.write_text("changed-policy", encoding="utf-8")
    assert first != qualification._shared_path_policy_sha256(tmp_path)
    assert len(qualification._shared_path_policy_sha256()) == 64


def test_sensor_seed_override_is_validated_before_external_effects(tmp_path):
    import pytest

    missing_config = tmp_path / "missing.toml"
    for seed in (-1, True, 1.5):
        destination = tmp_path / f"invalid-{seed}"
        with pytest.raises(ValueError, match="sensor seed must be a nonnegative integer"):
            qualification.run(
                missing_config, "baseline", destination, sensor_seed_override=seed
            )
        assert not destination.exists()
