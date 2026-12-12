import pytest

from leader_following.sim.route_roster import (
    slice_scoring_route,
    speed_profile_distance_m,
    validate_scoring_geometry,
)
from scripts.prepare_development_scenarios import (
    feasible_sharp_routes,
    prepare_scenario_route,
    usable_curve,
)


def test_sharp_roster_rejects_geometry_beyond_shared_steering_envelope():
    config = {'limits':{'steering_max_rad':.38},'vehicle':{'wheelbase_m':2.5064858902}}
    routes = [{'route_id':str(k),'curvature':{'maximum_abs_curvature_1pm':k}}
              for k in [.02,.1,.223]]
    assert [r['route_id'] for r in feasible_sharp_routes(routes,config)] == ['0.1']


def _turn_route(turns, *, lead=60.0, tail=100.0, step=0.5):
    """Straight lead-in, exact constant-curvature lobes, straight run-out."""
    import math

    points = [[0.0, 0.0, 0.0], [lead, 0.0, 0.0]]
    heading = 0.0
    for length, curvature in turns:
        count = round(length / step)
        for _ in range(count):
            old = heading
            heading += curvature * step
            x, y, _ = points[-1]
            points.append([
                x + (math.sin(heading) - math.sin(old)) / curvature,
                y + (math.cos(old) - math.cos(heading)) / curvature,
                0.0,
            ])
    x, y, _ = points[-1]
    points.append([x + tail * math.cos(heading), y + tail * math.sin(heading), 0.0])
    return points


def test_profile_integrates_interpolated_speeds_and_stop_boundaries():
    profile = [[0, 4], [2, 0], [6, 0], [8, 8]]
    assert speed_profile_distance_m(profile, 0, 8) == pytest.approx(12)
    assert speed_profile_distance_m(profile, 1, 7) == pytest.approx(3)
    assert speed_profile_distance_m(profile, 8, 10) == pytest.approx(16)


@pytest.mark.parametrize('profile', [[], [[1, 2]], [[0, -1]], [[0, 2], [0, 3]], [[0, float('nan')]]])
def test_profile_rejects_invalid_samples(profile):
    with pytest.raises(ValueError, match='REJECT'):
        speed_profile_distance_m(profile, 0, 15)


def test_slice_keeps_complete_curve_in_scoring_with_asymmetric_pre_roll():
    original = _turn_route([(15, 0.02)])
    sliced = slice_scoring_route(
        original, 'gentle_curve', pre_roll_s=10,
        pre_roll_speed_profile_mps=[[0, 1], [10, 3]],
        scoring_duration_s=15, scoring_speed_profile_mps=[[0, 4]],
        initial_station_m=13,
    )
    assert sliced['pre_roll_distance_m'] == pytest.approx(20)
    assert sliced['scoring_start_m'] == pytest.approx(33)
    assert sliced['scoring_end_m'] == pytest.approx(93)
    support = sliced['target_support_m']
    assert sliced['scoring_start_m'] <= support[0] < support[1] <= sliced['scoring_end_m']
    assert sliced['scoring_geometry']['class'] == 'gentle_curve'
    # Every original bend vertex remains, with only interpolated crop endpoints added.
    assert all(point in sliced['xyz'] for point in original[1:-1])
    assert original[0] == [0, 0, 0]


def test_slice_rejects_insufficient_lead_in_and_short_scoring_window():
    arguments = dict(pre_roll_s=15, pre_roll_speed_profile_mps=[[0, 2]],
                     scoring_duration_s=25, scoring_speed_profile_mps=[[0, 2]])
    with pytest.raises(ValueError, match='REJECT.*lead-in'):
        slice_scoring_route(_turn_route([(15, .02)], lead=10), 'gentle_curve', **arguments)
    arguments['scoring_duration_s'] = 2
    with pytest.raises(ValueError, match='REJECT.*complete target'):
        slice_scoring_route(_turn_route([(15, .02)]), 'gentle_curve', **arguments)


def test_validator_rejects_turn_only_in_pre_roll_instead_of_retagging():
    points = _turn_route([(15, .02)], lead=5)
    with pytest.raises(ValueError, match='REJECT.*expected gentle_curve.*straight'):
        validate_scoring_geometry(points, 'gentle_curve', scoring_start_m=40, scoring_distance_m=30)


def test_validator_rejects_incomplete_window_and_partial_target_even_with_matching_label():
    points = _turn_route([(15, .02)])
    with pytest.raises(ValueError, match='REJECT.*route length'):
        validate_scoring_geometry(points, 'gentle_curve', scoring_start_m=60, scoring_distance_m=500)
    with pytest.raises(ValueError, match='REJECT.*complete target'):
        validate_scoring_geometry(points, 'gentle_curve', scoring_start_m=65,
                                  scoring_distance_m=30, target_support_m=(60, 75))


@pytest.mark.parametrize(('turns', 'expected'), [
    ([(15, .02)], 'gentle_curve'),
    ([(10, .1)], 'sharp_turn'),
    ([(10, .03), (10, -.03)], 's_curve'),
    ([(40, .08)], 'roundabout_uturn'),
])
def test_scoring_classifier_checks_complete_geometry_classes(turns, expected):
    points = _turn_route(turns)
    result = validate_scoring_geometry(points, expected, scoring_start_m=55,
                                       scoring_distance_m=sum(t[0] for t in turns) + 10)
    assert result['class'] == expected
    if expected == 's_curve':
        assert result['sign_changes'] >= 1
    if expected == 'roundabout_uturn':
        assert abs(result['net_heading_change_deg']) >= 150


def test_s_curve_requires_robust_opposite_lobes_and_rejects_label_mismatch():
    points = _turn_route([(15, .02), (.5, -.001)])
    with pytest.raises(ValueError, match='REJECT.*expected s_curve'):
        validate_scoring_geometry(points, 's_curve', scoring_start_m=55, scoring_distance_m=30)


def test_stopping_schedule_cannot_fabricate_scoring_distance():
    with pytest.raises(ValueError, match='REJECT.*complete target'):
        slice_scoring_route(_turn_route([(15, .02)]), 'gentle_curve', pre_roll_s=10,
                            pre_roll_speed_profile_mps=[[0, 2]], scoring_duration_s=25,
                            scoring_speed_profile_mps=[[0, 2], [2, 0]])


def test_generator_converts_kph_and_counts_leader_spawn_gap_and_run_out():
    source = {'xyz': _turn_route([(15, .02)]), 'route_id': 'unchanged'}
    crop = prepare_scenario_route(source, 'gentle_curve', maximum=.04, initial_station_m=13)
    assert crop['pre_roll_distance_m'] == pytest.approx(30)
    assert crop['scoring_start_m'] == pytest.approx(43)
    assert crop['scoring_end_m'] == pytest.approx(93)
    assert crop['xyz'][-1] == source['xyz'][-1]
    assert crop['scoring_geometry']['maximum_abs_curvature_1pm'] <= .04
    assert usable_curve(source, .04) == prepare_scenario_route(source, 'gentle_curve', maximum=.04)['xyz']


def test_generator_rejects_legacy_pre_roll_only_turn_and_steering_violation():
    with pytest.raises(ValueError, match='REJECT.*lead-in'):
        usable_curve({'xyz': _turn_route([(15, .02)], lead=10)}, .04)
    with pytest.raises(ValueError, match='REJECT.*steering envelope'):
        prepare_scenario_route({'xyz': _turn_route([(10, .1)])}, 'sharp_turn', maximum=.05)


def test_stop_go_generator_integrates_scoring_schedule_in_its_own_time_frame():
    crop = prepare_scenario_route(
        {'xyz': [[0, 0], [200, 0]]}, 'straight', initial_station_m=13,
        schedule_kph=[[0, 7.2], [6, 7.2], [8, 0], [12, 0], [14, 7.2]],
    )
    assert crop['pre_roll_distance_m'] == pytest.approx(30)
    assert crop['scoring_end_m'] - crop['scoring_start_m'] == pytest.approx(38)


def test_validator_uses_exact_window_and_accepts_inclusive_support_boundaries():
    points = _turn_route([(15, .02)])
    summary = validate_scoring_geometry(points, 'gentle_curve')
    first, last = summary['target_support_m']
    result = validate_scoring_geometry(points, 'gentle_curve', scoring_start_m=first,
                                       scoring_distance_m=last-first, target_support_m=(first, last))
    assert result['class'] == 'gentle_curve'
    with pytest.raises(ValueError, match='REJECT.*complete target'):
        validate_scoring_geometry(points, 'gentle_curve', scoring_start_m=first + .01,
                                  scoring_distance_m=last-first, target_support_m=(first, last))


def test_classifier_ignores_a_turn_exactly_at_scoring_boundary():
    points = [[0, 0], [10, 0], [10, 20], [30, 20]]
    assert validate_scoring_geometry(points, 'straight', scoring_start_m=10,
                                     scoring_distance_m=20)['class'] == 'straight'


def test_observed_xy_with_duplicate_stop_positions_is_supported():
    assert validate_scoring_geometry([[0, 0], [1, 0], [1, 0], [2, 0]], 'straight')['class'] == 'straight'


def test_straight_slice_classifies_scoring_only_even_when_pre_roll_contains_turn():
    points = _turn_route([(10, .1)], lead=1)
    crop = slice_scoring_route(points, 'straight', pre_roll_s=15,
                              pre_roll_speed_profile_mps=[[0, 2]], scoring_duration_s=25,
                              scoring_speed_profile_mps=[[0, 2]])
    assert crop['scoring_geometry']['class'] == 'straight'


@pytest.mark.parametrize('points', [[], [[0, 0]], [[0, 0], [float('nan'), 0]], [[0, 0], [0, 0]]])
def test_geometry_boundary_rejects_invalid_geometry_with_explicit_reason(points):
    with pytest.raises(ValueError, match='REJECT'):
        validate_scoring_geometry(points, 'straight')


def test_capture_geometry_checks_observed_curve_and_complete_route_support():
    from leader_following.sim.route_roster import validate_capture_scoring_geometry

    points = _turn_route([(15, .02)])
    end = points[-2]
    import math
    scoring = [[55, 0], *points[1:-1], [end[0] + 5*math.cos(.3), end[1] + 5*math.sin(.3)]]
    result = validate_capture_scoring_geometry(points, scoring, 'gentle_curve', target_support_m=(59.75, 75.25))
    assert result['scoring_start_m'] == pytest.approx(55)
    assert result['scoring_end_m'] == pytest.approx(80, abs=.001)
    assert result['class'] == 'gentle_curve'
    with pytest.raises(ValueError, match='REJECT.*complete target'):
        validate_capture_scoring_geometry(points, scoring[12:], 'gentle_curve', target_support_m=(59.75, 75.25))


def test_capture_rejects_pre_roll_only_geometry_despite_a_curved_source_route():
    from leader_following.sim.route_roster import validate_capture_scoring_geometry

    points = _turn_route([(15, .02)])
    start, end = points[-2:]
    scoring = [[a + fraction * (b-a) for a, b in zip(start, end)] for fraction in (.1, .2, .3)]
    with pytest.raises(ValueError, match='REJECT.*expected gentle_curve.*straight'):
        validate_capture_scoring_geometry(points, scoring, 'gentle_curve')


def test_capture_self_cross_requires_hints_and_never_uses_arbitrary_nearest_branch():
    from leader_following.sim.route_roster import validate_capture_scoring_geometry

    route = [[0, 0], [10, 10], [0, 10], [10, 0]]
    scoring = [[2, 2], [5, 5], [8, 8]]
    with pytest.raises(ValueError, match='REJECT.*ambiguous'):
        validate_capture_scoring_geometry(route, scoring, 'straight')
    assert validate_capture_scoring_geometry(route, scoring, 'straight', route_index_hints=[0, 0, 1])['class'] == 'straight'


@pytest.mark.parametrize(('positions', 'hints', 'reason'), [
    ([[0, 0], [5, 0], [4, 0]], None, 'backward'),
    ([[0, 20], [5, 20]], None, 'deviation'),
    ([[0, 0], [5, 0]], [0], 'hints'),
    ([[0, 0], [5, 0]], [1, 0], 'hints'),
])
def test_capture_rejects_untrustworthy_projection(positions, hints, reason):
    from leader_following.sim.route_roster import validate_capture_scoring_geometry

    with pytest.raises(ValueError, match='REJECT.*' + reason):
        validate_capture_scoring_geometry([[0, 0], [10, 0]], positions, 'straight', route_index_hints=hints)


def test_capture_checks_actual_shape_even_when_planned_route_and_support_match():
    from leader_following.sim.route_roster import validate_capture_scoring_geometry
    import math

    points = _turn_route([(15, .02)])
    end = points[-2]
    # A straight chord cuts across the planned curve while staying within 5 m.
    first = [55, 0]
    last = [end[0] + 5*math.cos(.3), end[1] + 5*math.sin(.3)]
    actual = [[a + fraction*(b-a) for a, b in zip(first, last)] for fraction in (0, .5, 1)]
    with pytest.raises(ValueError, match='REJECT.*expected gentle_curve.*straight'):
        validate_capture_scoring_geometry(points, actual, 'gentle_curve', target_support_m=(59.75, 75.25))


def test_capture_hints_keep_stopped_samples_aligned_with_original_route():
    from leader_following.sim.route_roster import validate_capture_scoring_geometry

    result = validate_capture_scoring_geometry([[0, 0], [10, 0]], [[0, 0], [0, 0], [5, 0]],
                                               'straight', route_index_hints=[0, 0, 0])
    assert result['scoring_start_m'] == 0
    assert result['scoring_end_m'] == 5


def test_capture_adjacent_fold_is_ambiguous_without_route_hints():
    from leader_following.sim.route_roster import validate_capture_scoring_geometry

    with pytest.raises(ValueError, match='REJECT.*ambiguous'):
        validate_capture_scoring_geometry([[0, 0], [10, 0], [0, 0]], [[2, 0], [5, 0]], 'straight')
    assert validate_capture_scoring_geometry([[0, 0], [10, 0], [0, 0]], [[2, 0], [5, 0]],
                                             'straight', route_index_hints=[0, 0])['class'] == 'straight'


@pytest.mark.parametrize('boundary', ['start', 'end'])
def test_gentle_crop_micro_segment_does_not_amplify_curvature(boundary):
    import math
    points = _turn_route([(20, .06)])
    stations = [0.0]
    for first, second in zip(points, points[1:]):
        stations.append(stations[-1] + math.dist(first[:2], second[:2]))
    if boundary == 'start':
        start, end = stations[2] - .001, stations[20]
    else:
        start, end = stations[5], stations[30] + .001
    geometry = validate_scoring_geometry(points, 'gentle_curve', scoring_start_m=start,
                                         scoring_distance_m=end-start, max_curvature_1pm=.065)
    assert geometry['maximum_abs_curvature_1pm'] == pytest.approx(.06, abs=.001)


def test_collinear_resampling_preserves_labels_and_curvature_envelope():
    points = _turn_route([(20, .06)])
    subdivided = [points[0]]
    for first, second in zip(points, points[1:]):
        for fraction in (.001, .2, 1):
            subdivided.append([a + fraction*(b-a) for a, b in zip(first, second)])
    original = validate_scoring_geometry(points, 'gentle_curve', max_curvature_1pm=.065)
    sampled = validate_scoring_geometry(subdivided, 'gentle_curve', max_curvature_1pm=.065)
    assert sampled['maximum_abs_curvature_1pm'] == pytest.approx(original['maximum_abs_curvature_1pm'], abs=1e-8)
    assert sampled['target_support_m'] == pytest.approx(original['target_support_m'], abs=1e-7)


@pytest.mark.parametrize(('turns', 'expected'), [([(10, .12)], 'sharp_turn'), ([(10, .06), (10, -.06)], 's_curve')])
def test_endpoint_stability_preserves_real_sharp_and_s_geometry(turns, expected):
    points = _turn_route(turns)
    import math
    start = 60 + math.dist(points[1][:2], points[2][:2]) - .001
    geometry = validate_scoring_geometry(points, expected, scoring_start_m=start,
                                         scoring_distance_m=25)
    assert geometry['maximum_abs_curvature_1pm'] <= max(abs(t[1]) for t in turns) + .001
    if expected == 's_curve':
        assert geometry['sign_changes'] >= 1


def test_micro_crop_preserves_an_actual_isolated_corner_without_smoothing():
    points = [[-.001, 0], [0, 0], [0, 2], [.02, 4]]
    geometry = validate_scoring_geometry(points, 'sharp_turn')
    assert geometry['maximum_abs_curvature_1pm'] >= .08


def test_capture_index_synchronizes_28mps_tick_across_original_driver_segment():
    from leader_following.sim.route_roster import synchronized_route_index, validate_capture_scoring_geometry

    route = [[0, 0], [2, 0], [4, 0], [6, 0]]
    before = [.9, 0]
    after = [before[0] + 28*.05, 0]
    assert synchronized_route_index(route, after, previous_index=0) == 1
    hints = [synchronized_route_index(route, point, previous_index=0) for point in (before, after)]
    evidence = validate_capture_scoring_geometry(route, [before, after], 'straight', route_index_hints=hints)
    assert evidence['scoring_end_m'] == pytest.approx(2.3)


def test_capture_index_is_local_and_rejects_tied_nonadjacent_branches():
    from leader_following.sim.route_roster import synchronized_route_index

    with pytest.raises(ValueError, match='REJECT.*ambiguous'):
        synchronized_route_index([[0, 0], [2, 0], [0, 0]], [0, 0], previous_index=0)
    assert synchronized_route_index([[float(x), 0] for x in range(50)], [40, 0], previous_index=0) == 29
