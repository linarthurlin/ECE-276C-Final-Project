from types import SimpleNamespace

from leader_following.sim.vehicle_physics import actor_telemetry, wheel_telemetry


def test_wheel_telemetry_preserves_finite_values_and_nulls_nonfinite_values():
    actor = SimpleNamespace(
        get_telemetry_data=lambda: SimpleNamespace(wheels=[
            SimpleNamespace(
                tire_load=1234.0,
                normalized_tire_load=float("inf"),
                long_force=-42.5,
                lat_force=5.25,
                tire_friction=0.8,
                lat_slip=0.04,
                long_slip=float("nan"),
                omega=12.0,
                torque=99.0,
            )
        ])
    )

    result = wheel_telemetry(actor)

    assert result["api_available"] is True
    assert result["raw_available"] is True
    assert result["wheel_count"] == 1
    wheel = result["wheels"][0]
    assert wheel["values_raw"]["tire_load"] == 1234.0
    assert wheel["finite"]["tire_load"] is True
    assert wheel["values_raw"]["normalized_tire_load"] is None
    assert wheel["finite"]["normalized_tire_load"] is False
    assert wheel["values_raw"]["long_slip"] is None
    assert wheel["finite"]["long_slip"] is False


def test_wheel_telemetry_marks_missing_api_and_call_failure():
    unavailable = wheel_telemetry(SimpleNamespace())
    failed = wheel_telemetry(SimpleNamespace(
        get_telemetry_data=lambda: (_ for _ in ()).throw(RuntimeError("unavailable"))
    ))

    assert unavailable == {
        "api_available": False,
        "raw_available": False,
        "reason": "api_method_unavailable",
        "wheel_count": 0,
        "wheels": [],
    }
    assert failed["api_available"] is True
    assert failed["raw_available"] is False
    assert failed["reason"] == "call_failed:RuntimeError"


def test_wheel_telemetry_marks_absent_fields_nonfinite_without_inference():
    result = wheel_telemetry(SimpleNamespace(
        get_telemetry_data=lambda: [SimpleNamespace(lat_slip=0.0, long_slip=0.0, omega=0.0)]
    ))

    wheel = result["wheels"][0]
    assert result["raw_available"] is True
    assert wheel["values_raw"]["omega"] == 0.0
    assert wheel["finite"]["omega"] is True
    assert wheel["values_raw"]["tire_load"] is None
    assert wheel["finite"]["tire_load"] is False
    assert "contact" not in result
    assert "contact" not in wheel


def test_actor_telemetry_includes_wheel_values_as_observer_data():
    transform = SimpleNamespace(
        location=SimpleNamespace(x=1.0, y=2.0, z=3.0),
        rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0),
    )
    box = SimpleNamespace(
        location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        extent=SimpleNamespace(x=2.0, y=1.0, z=0.5),
        get_world_vertices=lambda current: [SimpleNamespace(z=2.0)],
    )
    state = SimpleNamespace(
        get_transform=lambda: transform,
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0, length=lambda: 0.0),
        get_angular_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )
    actor = SimpleNamespace(
        id=1,
        type_id="vehicle.test",
        attributes={"role_name": "hero"},
        is_active=True,
        actor_state="Active",
        get_control=lambda: SimpleNamespace(
            throttle=0.0, brake=0.0, steer=0.0, hand_brake=False, reverse=False,
        ),
        get_telemetry_data=lambda: [],
        bounding_box=box,
    )

    result = actor_telemetry(actor, state, {"height_m": None})

    assert result["wheel_telemetry"]["api_available"] is True
    assert result["wheel_telemetry"]["raw_available"] is True
    assert result["wheel_telemetry"]["wheel_count"] == 0
