"""Observer metrics and reference layers must keep their distinct meanings."""

import math
from types import SimpleNamespace

import pytest

from leader_following.visualization.path_evaluation import LeaderHistoryProjection
from leader_following.visualization.trajectory_ribbon import recorded_control_geometry, reference_layers


def test_leader_path_uses_observed_actor_origin_history_and_no_endpoint_extension():
    metric = LeaderHistoryProjection()
    assert metric.update((10, 0), (0, 0)) is None
    assert metric.update((11, 0), (0, 0)) is None
    assert metric.update((12, 0), (10.5, 0.2)) == pytest.approx(0.2)
    assert metric.update((13, 0), (11, -0.3)) == pytest.approx(0.3)


def test_leader_path_progress_cannot_jump_to_adjacent_return_branch():
    metric = LeaderHistoryProjection()
    # The return lane is geometrically closer but far ahead in path progress.
    for lead in ((0, 0), (10, 0), (20, 0), (20, 1), (10, 1), (0, 1)):
        metric.update(lead, (-1, 0))
    assert metric.update((0, 1), (1, 0.6)) == pytest.approx(0.6)
    assert metric.update((0, 1), (2, 0.9)) == pytest.approx(0.9)


def test_leader_history_missing_duplicate_and_stop_do_not_fabricate_support():
    metric = LeaderHistoryProjection()
    assert metric.update((0, 0), (0, 0)) is None
    assert metric.update((0, 0), (0, 0)) is None
    assert metric.update((2, 0), (1, 0.2)) == pytest.approx(0.2)
    assert metric.update((2, 0), (1, 0.2)) == pytest.approx(0.2)
    assert metric.update(None, (math.nan, 0)) is None


def test_initial_support_can_be_acquired_after_ego_crosses_first_short_segment():
    metric = LeaderHistoryProjection()
    assert metric.update((10, 0), (0, 0)) is None
    assert metric.update((10.05, 0), (9.98, 0)) is None
    assert metric.update((10.1, 0), (10.08, 0.3)) == pytest.approx(0.3)


def test_missing_leader_truth_breaks_support_instead_of_bridging_a_turn():
    metric = LeaderHistoryProjection()
    metric.update((0, 0), (0, 0))
    metric.update((1, 0), (0.5, 0))
    assert metric.update(None, (1, 0)) is None
    assert metric.update((2, 2), (1.5, 1)) is None


def test_valid_leader_samples_accumulate_when_ego_truth_is_missing():
    metric = LeaderHistoryProjection()
    metric.update((0, 0), None)
    metric.update((2, 0), None)
    assert metric.update((3, 0), (1, 0.2)) == pytest.approx(0.2)


def test_reference_layers_keep_entire_controller_geometry_and_separate_extension():
    supported = ((0, 0), (10, 0))
    extensions = (((-40, 0), (0, 0)), ((10, 0), (50, 0)))
    record = SimpleNamespace(
        predicted_horizon_ego_xy=extensions[0] + supported + extensions[1],
        breadcrumb_ego_xy=(),
        supported_reference_ego_xy=supported,
        extrapolated_reference_ego_xy=extensions,
    )
    layers = reference_layers(record)
    assert layers[0] == (supported, "CONTROL REF", False)
    assert tuple(layer[0] for layer in layers[1:]) == extensions
    assert all(layer[2] for layer in layers[1:])
    assert record.predicted_horizon_ego_xy[-1] == (50, 0)


def test_baseline_single_point_bootstrap_is_entirely_extrapolated():
    reference = {
        "schema_version": 1,
        "coordinate_frame": "ego_odometry_forward_left",
        "polynomial_basis": "ascending_power",
        "parameterization": "u=(station-start)/(parameter_stop-start)",
        "capture_frame": 1, "capture_timestamp_s": 1.0, "ego_pose": [0, 0, 0],
        "segments": [{"start": -40, "stop": 40, "parameter_stop": 40,
                      "coefficients": [[-40, 0], [80, 0], [0, 0], [0, 0]]}],
        "association": {"point_xy_m": [0, 0]},
        "preview": {"point_xy_m": [1, 0]},
    }
    geometry = recorded_control_geometry(reference, 1, 1, baseline_extensions=True)
    assert geometry["supported"] == ()
    assert geometry["extensions"] == (geometry["points"],)
    assert geometry["points"][0] == (-40, 0)
    assert geometry["points"][-1] == (40, 0)

def test_recorded_endpoint_roundoff_keeps_original_polynomial():
    import math
    import pytest
    reference = dict(schema_version=1, coordinate_frame='ego_odometry_forward_left',
        polynomial_basis='ascending_power', parameterization='u=(station-start)/(parameter_stop-start)',
        capture_frame=1, capture_timestamp_s=1., ego_pose=[0,0,0],
        segments=[dict(start=-34.1793387182487, stop=5.820661281751303,
            parameter_stop=5.820661281751299, coefficients=[[0,0],[40,0],[0,0],[0,0]])],
        association={'point_xy_m':[0,0]}, preview={'point_xy_m':[1,0]})
    geometry = recorded_control_geometry(reference,1,1)
    assert math.isclose(geometry['points'][-1][0],40.,abs_tol=1e-12)
    reference['segments'][0]['stop'] += 1e-5
    with pytest.raises(ValueError,match='Invalid recorded control polynomial'):
        recorded_control_geometry(reference,1,1)
