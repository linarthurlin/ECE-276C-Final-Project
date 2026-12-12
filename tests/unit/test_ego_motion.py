from types import SimpleNamespace

import pytest

from leader_following.sim.ego_motion import planar_speed_mps


def test_planar_speed_excludes_vertical_velocity_without_reading_pose():
    class State:
        def get_velocity(self):
            return SimpleNamespace(x=3.0, y=4.0, z=12.0)

        def get_transform(self):
            raise AssertionError("ego motion must not read perfect localization")

    assert planar_speed_mps(State()) == 5.0


@pytest.mark.parametrize("xy", [(float("nan"), 0), (0, float("inf"))])
def test_planar_speed_rejects_nonfinite_values(xy):
    class State:
        def get_velocity(self):
            return SimpleNamespace(x=xy[0], y=xy[1])

    with pytest.raises(ValueError, match="finite"):
        planar_speed_mps(State())


def test_actual_wheel_pair_uses_ackermann_equivalence_and_single_sign_conversion():
    from math import atan, degrees, tan
    from leader_following.sim.ego_motion import equivalent_front_wheel_angle_rad

    assert equivalent_front_wheel_angle_rad(0.0, -0.0) == 0.0
    assert equivalent_front_wheel_angle_rad(10.0, 10.0) == pytest.approx(
        -10 * 3.141592653589793 / 180
    )
    expected = atan(2 * tan(0.2) * tan(0.3) / (tan(0.2) + tan(0.3)))
    assert equivalent_front_wheel_angle_rad(
        degrees(0.2), degrees(0.3)
    ) == pytest.approx(-expected)
    with pytest.raises(ValueError, match="wheel"):
        equivalent_front_wheel_angle_rad(10.0, -10.0)


@pytest.mark.parametrize("frames", [(4, 4), (5, 6)])
def test_actual_encoder_refuses_stale_or_advancing_physics_frame(monkeypatch, frames):
    import sys
    from leader_following.sim.ego_motion import front_wheel_angle_sample

    monkeypatch.setitem(
        sys.modules,
        "carla",
        SimpleNamespace(VehicleWheelLocation=SimpleNamespace(FL_Wheel=0, FR_Wheel=1)),
    )
    snapshots = iter(frames)
    world = SimpleNamespace(get_snapshot=lambda: SimpleNamespace(frame=next(snapshots)))
    actor = SimpleNamespace(get_wheel_steer_angle=lambda _wheel: 0.0)
    with pytest.raises(RuntimeError, match="frame|advanced"):
        front_wheel_angle_sample(actor, world, capture_frame=5)
