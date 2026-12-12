"""Snapshot boundary and live-run gates, with no simulator process."""

from types import SimpleNamespace
from pathlib import Path

import pytest

from leader_following.config import load_benchmark, sensor_profile
from leader_following.sensors.virtual_mobileye import VirtualMobileye


def test_snapshot_adapter_changes_carla_right_to_runtime_left_once():
    from leader_following.sim.qualification import measurement_from_snapshot

    def actor(x, y, yaw):
        return SimpleNamespace(
            get_transform=lambda: SimpleNamespace(
                location=SimpleNamespace(x=x, y=y), rotation=SimpleNamespace(yaw=yaw)
            )
        )

    actors = {10: actor(0, 0, 0), 20: actor(10, -1, 0)}
    snapshot = SimpleNamespace(
        frame=7, timestamp=SimpleNamespace(elapsed_seconds=0.7), find=actors.get
    )
    config = load_benchmark(Path("configs/benchmark.toml"))
    result = measurement_from_snapshot(
        VirtualMobileye(sensor_profile(config, "zero"), 1), snapshot, 10, 20
    )
    assert result.relative_position_xy == pytest.approx((10, 1))
    assert result.track_id == 1
    assert result.capture_frame == 7
    assert result.measurement_timestamp == 0.7


def test_missing_leader_is_invalid_instead_of_truth_coasting():
    from leader_following.sim.qualification import measurement_from_snapshot

    actor = SimpleNamespace(
        get_transform=lambda: SimpleNamespace(
            location=SimpleNamespace(x=0, y=0), rotation=SimpleNamespace(yaw=0)
        )
    )
    snap = SimpleNamespace(
        frame=1,
        timestamp=SimpleNamespace(elapsed_seconds=0.1),
        find=lambda actor_id: actor if actor_id == 10 else None,
    )
    config = load_benchmark(Path("configs/benchmark.toml"))
    result = measurement_from_snapshot(
        VirtualMobileye(sensor_profile(config, "zero"), 1), snap, 10, 20
    )
    assert not result.valid
    assert result.relative_position_xy is None


@pytest.mark.parametrize(
    "method", ["proposed_method", "ctra_mpc", "no_light_features", "historical_mpc"]
)
def test_retired_run_fails_before_config_access(method, tmp_path):
    from leader_following.sim.qualification import run

    with pytest.raises(ValueError, match="retired"):
        run(Path("not-a-config.toml"), method, tmp_path / "no-run")


def test_rtsnet_without_checkpoint_cannot_start_server(tmp_path):
    from leader_following.sim.qualification import run

    with pytest.raises(ValueError, match="not qualified"):
        run(Path("not-a-config.toml"), "rtsnet_history", tmp_path / "no-run")


def test_incomplete_collision_diagnostic_cannot_become_large_benchmark(tmp_path):
    from leader_following.sim.qualification import run

    with pytest.raises(ValueError, match="at most 30"):
        run(
            Path("not-a-config.toml"),
            "baseline",
            tmp_path / "no-run",
            frames=31,
            diagnostic_no_collision_sensor=True,
        )


@pytest.mark.parametrize("inactive", [False, True])
def test_qualification_marks_ego_as_hero_before_large_map_spawn(monkeypatch, tmp_path, inactive):
    """Exercise the runner setup without a server; tiles must follow the ego."""
    from contextlib import nullcontext
    import sys
    from leader_following.sim import qualification

    class SpawnChecked(Exception):
        pass

    attributes = {}
    blueprint = SimpleNamespace(set_attribute=attributes.__setitem__)

    def spawn_actor(bp, transform):
        assert attributes.get("role_name") == "hero", "Large-map ego needs hero role"
        if inactive:
            return SimpleNamespace(actor_state="Dormant", is_active=False)
        raise SpawnChecked

    world = SimpleNamespace(
        get_settings=lambda: SimpleNamespace(
            synchronous_mode=True, fixed_delta_seconds=0.1,
            no_rendering_mode=True, substepping=True,
            max_substep_delta_time=0.01, max_substeps=10,
        ),
        set_weather=lambda value: None,
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: blueprint),
        spawn_actor=spawn_actor,
    )
    session = SimpleNamespace(world=world, prepare_episode=lambda: None,
                              own_actor=lambda actor: actor, tick=lambda: None)
    manager = SimpleNamespace(pid=None, exit_verified=True, ports=())
    monkeypatch.setattr(qualification, "verify_offscreen_smoke", lambda *args: True)
    monkeypatch.setattr(qualification, "ManagedServer", lambda *args: manager)
    monkeypatch.setattr(qualification, "CarlaSession", lambda *a, **kw: nullcontext(session))
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(
        WeatherParameters=SimpleNamespace(ClearNoon=None),
        Transform=lambda *args: args,
        Location=lambda **kwargs: kwargs,
        Rotation=lambda **kwargs: kwargs,
    ))
    expected = RuntimeError if inactive else SpawnChecked
    with pytest.raises(expected, match="active" if inactive else None):
        qualification.run(Path("configs/benchmark.toml"), "baseline", tmp_path / "run", frames=1)


def test_live_qualification_has_no_kinematic_vehicle_motion():
    import ast
    import inspect
    from leader_following.sim.qualification import run
    tree=ast.parse(inspect.getsource(run))
    prohibited=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
            name=node.func.attr
            if name in {"set_transform","set_location","set_target_velocity","enable_constant_velocity"}:
                prohibited.append(name)
            if name=="set_simulate_physics" and node.args and isinstance(node.args[0],ast.Constant) and node.args[0].value is False:
                prohibited.append("physics_disabled")
    assert prohibited==[]
