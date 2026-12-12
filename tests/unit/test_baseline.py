from importlib import import_module

import numpy as np
import pytest


@pytest.fixture
def baseline():
    return import_module("leader_following.control.baseline")


def test_straight_history_replaces_tail_and_ignores_stationary_points(baseline):
    history = baseline.MeasuredHistory(baseline.HistoryConfig(area_threshold_m2=0.01))
    for point in [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 0.0)]:
        history.add(point)
    assert history.points == ((0.0, 0.0), (2.0, 0.0))


def test_full_history_evicts_smallest_interior_triangle(baseline):
    history = baseline.MeasuredHistory(
        baseline.HistoryConfig(max_points=4, area_threshold_m2=0.01)
    )
    for point in [(0.0, 0.0), (1.0, 0.1), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]:
        history.add(point)
    assert history.points == ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))


def test_history_prunes_behind_ego_and_keeps_a_tail_tangent(baseline):
    history = baseline.MeasuredHistory(
        baseline.HistoryConfig(area_threshold_m2=0.0, prune_behind_m=5.0)
    )
    for point in [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0)]:
        history.add(point)
    history.prune((8.0, 0.0), 0.0)
    assert history.points == ((2.0, 0.0), (3.0, 1.0))


def test_growing_least_squares_tail_preserves_committed_segment(baseline):
    path = baseline.BaselinePath(
        baseline.HistoryConfig(area_threshold_m2=0.0),
        baseline.PathConfig(points_per_segment=5),
    )
    for point in [(0, 0), (1, 1), (2, 0), (3, 1), (4, 0), (5, 1)]:
        path.add(point)
    first, tail = path.segments
    boundary = first.stop
    np.testing.assert_allclose(first.sample(boundary), tail.sample(boundary))
    assert first.sample(np.sqrt(2))[1] == pytest.approx(9 / 17)
    before = first.sample(2.0)
    path.add((6, 0))
    assert len(path.segments) == 2
    np.testing.assert_allclose(path.segments[0].sample(2.0), before)
    np.testing.assert_allclose(
        path.segments[1].sample(boundary), path.segments[0].sample(boundary)
    )


def step(controller, **overrides):
    state = dict(
        ego_position=(0.0, 0.0),
        ego_yaw=0.0,
        ego_speed=5.0,
        ego_yaw_rate=0.0,
        ego_acceleration=0.0,
        ego_steering=0.0,
        leader_position=(10.0, 0.0),
        leader_speed=5.0,
        leader_yaw=0.0,
        measured=True,
        dt=0.05,
    )
    return controller.step(**(state | overrides))


def test_preview_intersection_and_straight_fallback_steer_toward_path(baseline):
    controller = baseline.BaselineController(baseline.BaselineConfig())
    assert step(controller, leader_position=(10.0, 1.0)).steering_rad > 0.0
    assert step(controller, leader_position=(11.0, 1.0)).steering_rad > 0.0
    controller.reset()
    assert step(controller, leader_position=(10.0, -1.0)).steering_rad < 0.0


def test_coasting_estimate_does_not_mutate_measured_history(baseline):
    controller = baseline.BaselineController(baseline.BaselineConfig())
    step(controller)
    step(controller, leader_position=(11.0, 1.0), measured=False)
    assert controller.path.history.points == ((10.0, 0.0),)


def test_gain_scheduling_interpolates_and_clamps_low_speed(baseline):
    config = baseline.LateralConfig(speed_grid_mps=(2.0, 8.0))
    schedule = baseline.SteeringLQR(config)
    assert schedule.gain(2.0).shape == (5,)
    assert not np.allclose(schedule.gain(2.0), schedule.gain(8.0))
    np.testing.assert_allclose(schedule.gain(5.0), (schedule.gain(2.0) + schedule.gain(8.0)) / 2)
    np.testing.assert_allclose(schedule.gain(0.0), schedule.gain(2.0))


def test_cth_equilibrium_uses_bumper_clearance_and_leader_speed(baseline):
    controller = baseline.BaselineController(
        baseline.BaselineConfig(
            longitudinal=baseline.LongitudinalConfig(min_gap_m=5.0, headway_s=2.0),
            ego_front_offset_m=1.5,
            leader_rear_offset_m=2.5,
        )
    )
    assert step(controller, leader_position=(14.0, 0.0)).acceleration_mps2 == pytest.approx(0.0)
    controller.reset()
    assert step(controller, leader_position=(14.0, 0.0), ego_speed=6.0).acceleration_mps2 < 0.0


def test_acceleration_anti_windup_recovers_after_saturation(baseline):
    config = baseline.LongitudinalConfig(
        acceleration_min_mps2=-2.0,
        acceleration_max_mps2=1.0,
        min_gap_m=4.0,
        headway_s=2.0,
        gap_gain=0.5,
        speed_gain=1.0,
        acceleration_kp=0.25,
        acceleration_ki=1.0,
    )
    controller = baseline.LongitudinalController(config)
    for _ in range(100):
        assert controller.command(20.0, 5.0, 5.0, 0.0, 0.05) == 1.0
    assert controller.command(10.0, 5.0, 5.0, 0.0, 0.05) == pytest.approx(0.0)
    assert controller.command(10.4, 5.0, 5.0, 0.0, 0.05) > 0.25
    assert controller.command(4.0, 5.0, 5.0, 2.0, 0.05) == -2.0


def test_preview_keeps_the_previous_branch_when_body_normal_crosses_twice(baseline):
    segments = (
        baseline.SplineSegment.fit(((-3.0, 1.0), (3.0, 1.0)), 0.0),
        baseline.SplineSegment.fit(((3.0, 1.0), (3.0, -2.0)), 6.0),
        baseline.SplineSegment.fit(((3.0, -2.0), (-3.0, -2.0)), 9.0),
    )
    station, point, tangent = baseline._preview(
        segments, np.zeros(2), np.array([1.0, 0.0]), 11.5, 20.0
    )
    assert station == pytest.approx(12.0)
    np.testing.assert_allclose(point, [0.0, -2.0])
    np.testing.assert_allclose(tangent, [-1.0, 0.0])


def test_preview_uses_closest_point_when_normal_misses_bounded_path(baseline):
    segment = baseline.SplineSegment.fit(((1.0, 1.0), (3.0, 1.0)), 7.0)
    station, point, tangent = baseline._preview(
        (segment,), np.zeros(2), np.array([1.0, 0.0]), 8.0, 20.0
    )
    assert station == pytest.approx(7.0)
    np.testing.assert_allclose(point, [1.0, 1.0])
    np.testing.assert_allclose(tangent, [1.0, 0.0])


def test_steering_stays_within_rate_and_angle_limits(baseline):
    controller = baseline.BaselineController(
        baseline.BaselineConfig(lateral=baseline.LateralConfig(
            steering_max_rad=0.15, steering_rate_max_rad_s=0.5
        ))
    )
    first = step(controller, leader_position=(10.0, 10.0))
    assert first.steering_rad == pytest.approx(0.025)
    near_limit = step(controller, leader_position=(11.0, 10.0), ego_steering=0.14)
    assert near_limit.steering_rad == pytest.approx(0.15)

def test_backward_preview_does_not_extrapolate_short_range_lateral_noise(baseline):
    controller = baseline.BaselineController(baseline.BaselineConfig())
    step(controller, ego_speed=0.3, leader_position=(14.0, 0.0))
    command = step(controller, ego_speed=0.3, leader_position=(14.08, 0.17))
    assert abs(command.steering_rad) < 0.025

def test_missing_path_prefix_does_not_use_one_biased_leader_yaw(baseline):
    controller = baseline.BaselineController(baseline.BaselineConfig())
    nominal = step(controller, ego_speed=0.3, leader_position=(14.0, 0.02))
    controller.reset()
    biased = step(controller, ego_speed=0.3, leader_position=(14.0, 0.02), leader_yaw=-0.48)
    assert biased.steering_rad == pytest.approx(nominal.steering_rad)


def test_baseline_reference_sensor_compensates_ego_motion():
    from leader_following.control.baseline import BaselineConfig, BaselineController
    from leader_following.control.baseline_reference import step_object_sensor_reference

    for yaw_rate, xy, relative_velocity, ego_velocity, expected_speed in (
        (0.0, (10.0, 2.0), (3.0, 0.0), (0.0, 0.0), 3.0),
        (0.2, (10.0, 2.0), (0.4, -2.0), (0.0, 0.0), 0.0),
        (0.2, (10.0, 2.0), (-0.6, -2.0), (4.0, 0.0), 3.0),
        (-0.2, (10.0, -2.0), (-0.6, 2.0), (4.0, 0.0), 3.0),
    ):
        controller = BaselineController(BaselineConfig())
        result = step_object_sensor_reference(
            controller, ego_position=(0.0, 0.0), ego_yaw=0.0, ego_velocity=ego_velocity,
            ego_yaw_rate=yaw_rate, ego_acceleration=0.0, ego_steering=0.0,
            relative_xy=xy, relative_velocity=relative_velocity, dt=0.1,
        )
        assert result.longitudinal.leader_speed_mps == pytest.approx(expected_speed)
        assert result.longitudinal.along_path_gap_m > 0


def test_tangent_bumper_uses_measured_path_when_historical_yaw_is_noisy():
    from leader_following.control.baseline import BaselineConfig, BaselineController

    gaps = []
    for enabled in (False, True):
        engine = BaselineController(BaselineConfig(
            leader_rear_offset_m=2.0, leader_bumper_path_tangent=enabled,
        ))
        for leader_x in (12.0, 12.6, 13.2):
            result = engine.step(
                ego_position=(2.0, 0.0), ego_yaw=0.0, ego_speed=2.0, ego_yaw_rate=0.0,
                ego_acceleration=0.0, ego_steering=0.0, leader_position=(leader_x, 0.0),
                leader_speed=2.0, leader_yaw=1.2, measured=True, dt=0.1,
            )
        gaps.append(result.longitudinal.along_path_gap_m)
    assert gaps[1] == pytest.approx(9.2)
    assert gaps[1] < gaps[0]


def test_baseline_capacity_never_discards_unpassed_segments(baseline):
    path = baseline.BaselinePath(
        baseline.HistoryConfig(area_threshold_m2=0.0),
        baseline.PathConfig(points_per_segment=4, max_committed_segments=1),
    )
    for i in range(7):
        path.add((float(i), float(i % 2)))
    before = path.segments
    with pytest.raises(ValueError, match="capacity exhausted"):
        path.add((7.0, 1.0))
    assert path.segments[0] is before[0]
    assert path.history.points[-1] == (6.0, 0.0)


def test_baseline_backward_pruning_preserves_forward_fit_and_global_stations(baseline):
    path = baseline.BaselinePath(
        baseline.HistoryConfig(area_threshold_m2=0.0),
        baseline.PathConfig(points_per_segment=4, max_committed_segments=100),
    )
    for i in range(100):
        path.add((float(i), float(i % 2)))
    before = path.segments
    station = before[-2].start
    path.prune((90.0, 0.0), 0.0, station, backward_retention_m=20.0)
    assert path.segments[0].start > 0.0
    retained = tuple(segment for segment in before[:-1] if segment.stop >= path.segments[0].stop)
    assert all(actual is expected for actual, expected in zip(path.segments[:-1], retained, strict=True))
    np.testing.assert_array_equal(path.segments[-1].coefficients, before[-1].coefficients)
    assert path.segments[-1].start == before[-1].start
    frozen = path.segments
    path.prune((500.0, 0.0), 0.0, station - 10.0, backward_retention_m=1.0)
    assert path.segments[:-1] == frozen[:-1]


def test_backward_pruning_uses_whole_segments_and_keeps_required_search_window(baseline):
    from leader_following.control.path_distance import path_distance

    path = baseline.BaselinePath(
        baseline.HistoryConfig(area_threshold_m2=0.0),
        baseline.PathConfig(points_per_segment=4, max_committed_segments=32),
    )
    for i in range(1100):
        path.add((0.5 * i, 0.1 * (i % 2)))
        if not path.segments:
            continue
        station = path.segments[-1].stop - 15.0
        path.prune((0.0, 0.0), 0.0, station, backward_retention_m=1.0)
        if station > 30.0:
            assert path_distance(path.segments, path.segments[0].start, station) >= 20.0 - 1e-7
    assert path.segments[-1].stop > 500.0
    assert path.segments[0].start > 450.0
