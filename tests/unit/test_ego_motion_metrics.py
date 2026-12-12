"""Offline relative-motion metrics must preserve frames and timestamp support."""

import json
import math

import numpy as np
import pytest

from leader_following.evaluation.ego_motion_metrics import (
    relative_pose_errors,
    transformed_point_errors,
)


def test_global_se2_offset_does_not_change_relative_motion():
    truth = [[0, 0, 0], [1, 0, 0], [1, 1, math.pi / 2]]
    estimated = [[4, -2, math.pi / 2], [4, -1, math.pi / 2], [3, -1, math.pi]]
    result = relative_pose_errors([0, 1, 2], estimated, truth, window_s=1)
    assert result["status"] == "SUPPORTED"
    assert result["count"] == 2
    assert result["translation_rmse_m"] == pytest.approx(0, abs=1e-14)
    assert result["heading_rmse_rad"] == pytest.approx(0, abs=1e-14)
    json.dumps(result, allow_nan=False)


def test_constant_yaw_bias_uses_each_trajectories_own_start_frame():
    result = relative_pose_errors(
        [0, 1], [[0, 0, 0.2], [1, 0, 0.2]], [[0, 0, 0], [1, 0, 0]], window_s=1
    )
    assert result["translation_rmse_m"] == pytest.approx(2 * math.sin(0.1))
    assert result["heading_rmse_rad"] == pytest.approx(0)
    assert result["trace"][0]["relative_estimate_xyyaw"] == pytest.approx(
        [math.cos(0.2), -math.sin(0.2), 0]
    )


def test_heading_error_wraps_across_pi():
    result = relative_pose_errors(
        [0, 1], [[0, 0, 0], [0, 0, 0.3]],
        [[0, 0, math.pi - 0.1], [0, 0, -math.pi + 0.1]], window_s=1,
    )
    assert result["heading_rmse_rad"] == pytest.approx(0.1)


def test_hand_computed_turn_uses_inverse_truth_relative_transform():
    result = relative_pose_errors(
        [0, 1], [[5, 4, 0], [7, 5, math.pi]],
        [[2, 3, math.pi / 2], [1, 4, math.pi]], window_s=1,
    )
    pair = result["trace"][0]
    assert pair["relative_truth_xyyaw"] == pytest.approx([1, 1, math.pi / 2])
    assert pair["relative_estimate_xyyaw"] == pytest.approx([2, 1, -math.pi])
    assert pair["error_xyyaw"] == pytest.approx([0, -1, math.pi / 2], abs=1e-14)
    assert result["translation_rmse_m"] == pytest.approx(1)


def test_jitter_matches_actual_samples_within_tolerance():
    poses = np.zeros((3, 3))
    result = relative_pose_errors([0, 1.0001, 2.0002], poses, poses,
                                  window_s=1, tolerance_s=0.00011)
    assert [(p["i"], p["j"]) for p in result["trace"]] == [(0, 1), (1, 2)]
    assert result["matched_window_min_s"] == pytest.approx(1.0001)
    assert result["matched_window_max_s"] == pytest.approx(1.0001)


def test_missing_windows_do_not_use_future_or_truncated_samples():
    poses = np.zeros((3, 3))
    result = relative_pose_errors([0, 0.4, 1.4], poses, poses, window_s=1)
    assert [(p["i"], p["j"]) for p in result["trace"]] == [(1, 2)]
    # Even a wide tolerance cannot pair a sample with itself or a future sample.
    unsupported = relative_pose_errors([0], poses[:1], poses[:1],
                                       window_s=0.1, tolerance_s=100)
    assert unsupported["status"] == "UNSUPPORTED"
    assert unsupported["count"] == 0
    assert unsupported["translation_rmse_m"] is None
    assert unsupported["heading_max_rad"] is None
    assert unsupported["matched_window_min_s"] is None
    json.dumps(unsupported, allow_nan=False)


def test_variable_windows_select_each_end_samples_requested_age():
    poses = np.zeros((4, 3))
    result = relative_pose_errors([0, 0.3, 1, 2], poses, poses,
                                  window_s=np.array([2, 0.3, 1, 2]))
    assert [(p["i"], p["j"]) for p in result["trace"]] == [(0, 1), (0, 2), (0, 3)]
    assert result["matched_window_min_s"] == pytest.approx(0.3)
    assert result["matched_window_max_s"] == pytest.approx(2)


def test_translation_aggregates_use_error_norms():
    result = relative_pose_errors(
        [0, 1, 2], [[0, 0, 0], [1, 0, 0], [4, 0, 0]], np.zeros((3, 3)), window_s=1
    )
    assert result["translation_rmse_m"] == pytest.approx(math.sqrt(5))
    assert result["translation_p95_m"] == pytest.approx(2.9)
    assert result["translation_max_m"] == pytest.approx(3)


def test_transformed_point_uses_same_end_local_lever_for_both_transforms():
    result = transformed_point_errors(
        [0, 1], [[5, 4, 0], [7, 5, math.pi]],
        [[2, 3, math.pi / 2], [1, 4, math.pi]], window_s=1, lever_xy_m=[2, 0],
    )
    assert result["point_rmse_m"] == pytest.approx(math.sqrt(5))
    assert result["trace"][0]["point_error_m"] == pytest.approx(math.sqrt(5))


def test_point_error_is_consistent_when_body_reference_and_lever_both_shift():
    original = transformed_point_errors(
        [0, 1], [[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 0, math.pi / 2]],
        window_s=1, lever_xy_m=[2, 0],
    )
    shifted = transformed_point_errors(
        [0, 1], [[1, 0, 0], [2, 0, 0]], [[1, 0, 0], [1, 1, math.pi / 2]],
        window_s=1, lever_xy_m=[[1, 0], [1, 0]],
    )
    assert original["point_rmse_m"] == pytest.approx(math.sqrt(8))
    assert shifted["point_rmse_m"] == pytest.approx(original["point_rmse_m"])


@pytest.mark.parametrize("times,estimated,truth,window,tolerance", [
    ([0, 0], np.zeros((2, 3)), np.zeros((2, 3)), 1, 1e-6),
    ([1, 0], np.zeros((2, 3)), np.zeros((2, 3)), 1, 1e-6),
    ([0, np.nan], np.zeros((2, 3)), np.zeros((2, 3)), 1, 1e-6),
    ([0, 1], np.zeros((1, 3)), np.zeros((2, 3)), 1, 1e-6),
    ([0, 1], np.zeros((2, 2)), np.zeros((2, 3)), 1, 1e-6),
    ([0, 1], [[0, 0, 0], [np.inf, 0, 0]], np.zeros((2, 3)), 1, 1e-6),
    ([0, 1], np.zeros((2, 3)), np.zeros((2, 3)), 0, 1e-6),
    ([0, 1], np.zeros((2, 3)), np.zeros((2, 3)), [1], 1e-6),
    ([0, 1], np.zeros((2, 3)), np.zeros((2, 3)), [1, np.nan], 1e-6),
    ([0, 1], np.zeros((2, 3)), np.zeros((2, 3)), 1, -1),
    ([0, 1], np.zeros((2, 3)), np.zeros((2, 3)), 1, np.inf),
])
def test_invalid_inputs_are_rejected(times, estimated, truth, window, tolerance):
    with pytest.raises(ValueError):
        relative_pose_errors(times, estimated, truth, window_s=window, tolerance_s=tolerance)


@pytest.mark.parametrize("lever", [[1], [[1, 2]], [np.nan, 0]])
def test_invalid_point_levers_are_rejected(lever):
    with pytest.raises(ValueError):
        transformed_point_errors([0, 1], np.zeros((2, 3)), np.zeros((2, 3)),
                                 window_s=1, lever_xy_m=lever)
