from types import SimpleNamespace
import pytest
from leader_following.sim.vehicle_physics import control_stride, tick_control_interval


def test_stride_requires_integer_physics_steps_per_sample():
    assert control_stride(0.01, 0.05) == 5
    assert control_stride(0.05, 0.05) == 1
    with pytest.raises(ValueError):
        control_stride(0.03, 0.05)


def test_control_tick_averages_all_ego_gyro_samples_without_pose_inputs():
    samples = iter((2.0, -2.0, 2.0, -2.0, 0.0))
    frames = []

    def tick():
        frames.append(len(frames) + 1)
        return frames[-1]

    def snapshot():
        angular = next(samples)
        return SimpleNamespace(
            frame=frames[-1],
            find=lambda actor_id: SimpleNamespace(
                get_angular_velocity=lambda: SimpleNamespace(z=angular)
            ),
        )

    session = SimpleNamespace(tick=tick, world=SimpleNamespace(get_snapshot=snapshot))
    frame, state, rate, gyro = tick_control_interval(session, 5, ego_id=7)
    assert frame == state.frame == 5
    assert rate == 0.0
    assert len(gyro) == 5
    assert frames == [1, 2, 3, 4, 5]
