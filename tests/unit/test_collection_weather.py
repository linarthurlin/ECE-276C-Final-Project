"""Offline collector weather selection and readback; no simulator required."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.collect_numeric_pilot import collection_weather_preset
from leader_following.sim.trajectory_collection import _prepare_collection_world


@pytest.mark.parametrize("preset", ["ClearNoon", "WetNoon", "HardRainSunset"])
def test_roster_weather_allowlist_preserves_other_collection_inputs(preset):
    route = {
        "collection": {"weather_preset": preset, "seed": 7, "maximum_speed_mps": 10}
    }
    original = deepcopy(route)
    assert collection_weather_preset(route) == preset
    assert route == original


def test_default_weather_is_explicit_clear_noon():
    assert collection_weather_preset({}) == "ClearNoon"
    assert collection_weather_preset({"collection": {}}) == "ClearNoon"


@pytest.mark.parametrize(
    "preset", [None, "clear_dry", "CloudyNoon", "../WetNoon", 1, []]
)
def test_invalid_weather_rejected(preset):
    with pytest.raises(ValueError, match="weather_preset"):
        collection_weather_preset({"collection": {"weather_preset": preset}})


class FakeWorld:
    def __init__(self, actual):
        self.actual = actual
        self.calls = []

    def set_weather(self, preset):
        self.calls.append(("set", preset))

    def get_weather(self):
        self.calls.append(("get",))
        return self.actual


def fake_weather(**overrides):
    values = dict.fromkeys(
        (
            "cloudiness",
            "precipitation",
            "precipitation_deposits",
            "wind_intensity",
            "sun_azimuth_angle",
            "sun_altitude_angle",
            "fog_density",
            "fog_distance",
            "wetness",
            "fog_falloff",
            "scattering_intensity",
            "mie_scattering_scale",
            "rayleigh_scattering_scale",
            "dust_storm",
        ),
        0.0,
    )
    return SimpleNamespace(**{**values, **overrides})


@pytest.mark.parametrize("preset", ["ClearNoon", "WetNoon", "HardRainSunset"])
def test_weather_applied_to_reloaded_world_and_actual_readback_archived(preset):
    old_world = FakeWorld(fake_weather())
    expected = fake_weather(
        precipitation=80.0 if preset == "HardRainSunset" else 0.0,
        wetness=0.0 if preset == "ClearNoon" else 90.0,
    )
    final_world = FakeWorld(expected)
    presets = SimpleNamespace(**{preset: expected})

    class ResettingSession:
        world = old_world

        def prepare_episode(self):
            self.world = final_world

        def tick(self):
            pass

    provenance = {"source_id": "unique-source"}
    world = _prepare_collection_world(ResettingSession(), preset, presets, provenance)
    assert world is final_world
    assert old_world.calls == []
    assert final_world.calls == [("set", expected), ("get",)]
    assert provenance["weather"]["preset"] == preset
    assert provenance["weather"]["actual"] == vars(expected)
    assert provenance["weather"]["preset_match"] is True
    assert provenance["source_id"] == "unique-source"


def test_weather_readback_mismatch_fails_with_actual_evidence():
    actual = fake_weather(wetness=70.0)
    world = FakeWorld(actual)
    session = SimpleNamespace(world=world, prepare_episode=lambda: None, tick=lambda: None)
    provenance = {}
    with pytest.raises(RuntimeError, match="readback"):
        _prepare_collection_world(
            session, "ClearNoon", SimpleNamespace(ClearNoon=fake_weather()), provenance
        )
    assert provenance["weather"]["actual"]["wetness"] == 70
    assert provenance["weather"]["preset_match"] is False


def test_weather_setup_does_not_change_object_sensor_noise_or_rng():
    from leader_following.sensors.virtual_mobileye import (
        PlanarPose,
        SensorProfile,
        SensorTruth,
        VirtualMobileye,
    )

    truth = [
        SensorTruth(
            index * 0.05,
            index,
            PlanarPose(0, 0, 0),
            PlanarPose(12 + index * 0.1, 0.5, 0),
            7,
        )
        for index in range(8)
    ]
    profile = SensorProfile()
    reference = VirtualMobileye(profile, seed=123)
    expected = [reference.sample(row) for row in truth]
    for preset in ("ClearNoon", "WetNoon", "HardRainSunset"):
        sensor = VirtualMobileye(profile, seed=123)
        weather = fake_weather()
        session = SimpleNamespace(
            world=FakeWorld(weather), prepare_episode=lambda: None, tick=lambda: None
        )
        _prepare_collection_world(
            session, preset, SimpleNamespace(**{preset: weather}), {}
        )
        assert [sensor.sample(row) for row in truth] == expected


def test_weather_readback_waits_for_synchronous_world_to_apply_command():
    expected = fake_weather(precipitation=100.0, cloudiness=100.0)

    class DeferredWorld(FakeWorld):
        def set_weather(self, preset):
            self.pending = preset

    world = DeferredWorld(fake_weather())

    class DeferredSession:
        def __init__(self):
            self.world = world
            self.ticks = 0

        def prepare_episode(self):
            pass

        def tick(self):
            self.ticks += 1
            self.world.actual = self.world.pending

    session = DeferredSession()
    evidence = {}
    _prepare_collection_world(session, "HardRainSunset",
                              SimpleNamespace(HardRainSunset=expected), evidence)
    assert session.ticks == 1
    assert evidence["weather"]["preset_match"] is True
