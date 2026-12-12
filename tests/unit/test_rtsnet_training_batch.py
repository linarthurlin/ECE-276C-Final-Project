"""Exactness checks for batching independent causal smoothing windows."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from leader_following.models.rtsnet import RTSNet1, run_cv_with_gains
from leader_following.models.rtsnet_training import forward_sequence_batched_windows


def _model():
    torch.manual_seed(207)
    model = RTSNet1().double()
    # Nonzero heads exercise both recurrences and their feedback gradients.
    with torch.no_grad():
        model.FC2[2].weight.mul_(0.2)
        model.FC1_bw[2].weight.mul_(0.2)
        model.prior_Q.uniform_(-0.1, 0.1)
        model.prior_Sigma.uniform_(-0.1, 0.1)
        model.prior_S.uniform_(-0.1, 0.1)
    return model


def _case():
    observations = torch.tensor(
        [
            [0.1, -0.2],
            [0.3, -0.1],
            [0.6, 0.2],
            [0.8, 0.1],
            [1.2, 0.3],
            [1.5, 0.6],
            [1.7, 0.5],
            [2.1, 0.8],
        ],
        dtype=torch.float64,
    )
    timestamps = torch.tensor([0, 0.1, 0.2, 0.4, 0.5, 0.9, 1, 1.3], dtype=torch.float64)
    return observations, timestamps


def test_structural_terminal_b2_has_exact_zero_derivative():
    filtered = torch.tensor(
        [0.2, 0.4, -0.1, 0.3], dtype=torch.float64, requires_grad=True
    )
    predicted = torch.zeros(4, dtype=torch.float64)
    _, terminal_b2, _ = RTSNet1.backward_features(filtered, filtered, predicted, None)
    assert torch.equal(terminal_b2, torch.zeros_like(filtered))
    assert not terminal_b2.requires_grad
    # Merely passing after_next=None does not make distinct states identical.
    _, general_b2, _ = RTSNet1.backward_features(
        filtered + 0.1, filtered, predicted, None
    )
    assert general_b2.requires_grad
    assert general_b2.count_nonzero() == 4


def test_prediction_only_terminal_features_have_exact_zero_derivatives():
    predicted = torch.tensor([20.2, 10.4, -0.1, 0.3], requires_grad=True)
    features = RTSNet1.backward_features(predicted, predicted, predicted, None)
    assert all(
        torch.equal(feature, torch.zeros_like(predicted)) for feature in features
    )
    assert all(not feature.requires_grad for feature in features)


def test_prediction_only_suffix_preserves_filtered_tensor_identity():
    from leader_following.models.rtsnet import _Record, constant_velocity_transition

    model = _model().float()
    state = torch.tensor([20.2, 10.4, 0.1, 0.3], requires_grad=True)
    records = [_Record(0, True, state, state)]
    for timestamp in (0.1, 0.2):
        state = constant_velocity_transition(0.1) @ state
        records.append(_Record(timestamp, False, state, state))
    calls = []
    handle = model.GRU_Q_bw.register_forward_pre_hook(lambda *_args: calls.append(True))
    smoothed = model.smooth_window(records)
    handle.remove()
    assert len(calls) == 2  # Hidden evolution still runs throughout the suffix.
    assert all(
        value is row.filtered for value, row in zip(smoothed, records, strict=True)
    )


@pytest.mark.parametrize(
    "lag,capacity", [(0, 1), (0, 8), (0.2, 8), (10, 2), (0.4, 3), (10, 20)]
)
def test_batched_sequence_matches_scalar_release_windows(lag, capacity):
    model = _model()
    observations, timestamps = _case()
    settings = dict(lag_seconds=lag, max_samples=capacity)
    expected = model.forward_sequence(observations, timestamps, **settings)
    actual = forward_sequence_batched_windows(
        model, observations, timestamps, **settings
    )
    for field in ("predicted", "filtered", "smoothed"):
        torch.testing.assert_close(
            getattr(actual, field), getattr(expected, field), rtol=2e-12, atol=2e-12
        )
    assert torch.equal(actual.state_mask, expected.state_mask)
    assert torch.equal(actual.observation_mask, expected.observation_mask)


@pytest.mark.parametrize("lag,capacity", [(0.2, 3), (10, 20)])
def test_full_forward_and_backward_parameter_gradients_match(lag, capacity):
    scalar_model = _model()
    batch_model = deepcopy(scalar_model)
    observations, timestamps = _case()
    scalar_input = observations.clone().requires_grad_()
    batch_input = observations.clone().requires_grad_()
    settings = dict(lag_seconds=lag, max_samples=capacity)
    scalar = scalar_model.forward_sequence(scalar_input, timestamps, **settings)
    batched = forward_sequence_batched_windows(
        batch_model, batch_input, timestamps, **settings
    )
    weights = torch.arange(1, 33, dtype=torch.float64).reshape(8, 4) / 32
    for result in (scalar, batched):
        (
            (result.smoothed * weights).sum()
            + result.filtered.square().sum() * 0.1
            + result.predicted.square().sum() * 0.07
        ).backward()
    torch.testing.assert_close(
        batch_input.grad, scalar_input.grad, rtol=2e-9, atol=2e-10
    )
    for (name, expected), (_, actual) in zip(
        scalar_model.named_parameters(), batch_model.named_parameters(), strict=True
    ):
        assert expected.grad is not None, name
        assert actual.grad is not None, name
        assert torch.isfinite(actual.grad).all(), name
        torch.testing.assert_close(
            actual.grad, expected.grad, rtol=2e-8, atol=2e-10, msg=name
        )
    assert batch_model.FC2[2].weight.grad.abs().sum() > 0
    assert batch_model.FC1_bw[2].weight.grad.abs().sum() > 0


def test_missing_prefix_dropout_segments_and_final_tail_match():
    model = _model()
    observations, timestamps = _case()
    observations[[0, 3, 4, 7]] = float("nan")
    # Timestamps can restart when identity changes. The second identity starts missing.
    timestamps[4:] -= timestamps[4].item()
    segments = ("a",) * 4 + ("b",) * 4
    mask = torch.tensor([True, True, False, True, True, True, True, True])
    settings = dict(
        observation_mask=mask, segments=segments, lag_seconds=0.15, max_samples=2
    )
    scalar = model.forward_sequence(observations, timestamps, **settings)
    batched = forward_sequence_batched_windows(
        model, observations, timestamps, **settings
    )
    for field in (
        "predicted",
        "filtered",
        "smoothed",
        "state_mask",
        "observation_mask",
    ):
        torch.testing.assert_close(getattr(batched, field), getattr(scalar, field))
    assert batched.state_mask.tolist() == [
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    assert batched.observation_mask.tolist() == [
        False,
        True,
        False,
        False,
        False,
        True,
        True,
        False,
    ]
    alone = forward_sequence_batched_windows(
        model,
        observations[4:],
        timestamps[4:],
        **dict(settings, segments=("b",) * 4, observation_mask=mask[4:]),
    )
    torch.testing.assert_close(batched.smoothed[4:], alone.smoothed)


def test_strict_cutoff_batching_usage_and_future_invariance():
    model = _model()
    observations, _ = _case()
    timestamps = torch.arange(8, dtype=torch.float64)
    usage = {}
    batch_sizes = []
    handle = model.GRU_Q_bw.register_forward_pre_hook(
        lambda _module, args: batch_sizes.append(args[0].shape[1])
    )
    settings = dict(lag_seconds=1.0, max_samples=8)
    actual = forward_sequence_batched_windows(
        model, observations, timestamps, usage=usage, **settings
    )
    handle.remove()
    # Strict '<' retains t=0 at now=1 and releases it only at now=2.
    assert usage == {
        "batched_windows": 7,
        "batched_window_rows": 20,
        "backward_steps": 13,
        "maximum_smoothing_window_rows": 3,
    }
    assert max(batch_sizes) == 6
    perturbed = observations.clone()
    perturbed[3:] += 100
    changed = forward_sequence_batched_windows(model, perturbed, timestamps, **settings)
    torch.testing.assert_close(actual.smoothed[0], changed.smoothed[0], rtol=0, atol=0)
    prefix = model.forward_sequence(observations[:3], timestamps[:3], **settings)
    torch.testing.assert_close(actual.smoothed[0], prefix.smoothed[0])


def test_all_missing_and_singleton_segments_need_no_backward_network():
    model = _model()
    observations, timestamps = _case()
    usage = {}
    missing = forward_sequence_batched_windows(
        model,
        observations * float("nan"),
        timestamps,
        lag_seconds=1,
        max_samples=2,
        usage=usage,
    )
    assert not missing.state_mask.any()
    assert missing.smoothed.count_nonzero() == 0
    assert usage["batched_windows"] == 0
    singletons = forward_sequence_batched_windows(
        model,
        observations,
        timestamps,
        segments=tuple(range(8)),
        lag_seconds=1,
        max_samples=2,
        usage=usage,
    )
    assert usage["batched_windows"] == 8
    assert usage["backward_steps"] == 0
    torch.testing.assert_close(singletons.smoothed, singletons.filtered)


def test_injected_constant_gains_match_classical_cv_recursion(monkeypatch):
    import leader_following.models.rtsnet_training as backend

    model = _model()
    observations, timestamps = _case()
    filter_gain = torch.tensor(
        [[0.8, 0.1], [0.1, 0.7], [0.3, 0.0], [0.0, 0.2]], dtype=torch.float64
    )
    smoother_gain = torch.eye(4, dtype=torch.float64) * 0.35
    monkeypatch.setattr(
        model, "filter_gain", lambda _features, hidden: (filter_gain, hidden)
    )
    monkeypatch.setattr(
        backend,
        "_smoother_gain_batched",
        lambda _model, features, hidden: (
            smoother_gain.expand(features[0].shape[0], 4, 4),
            hidden,
        ),
    )
    expected_filtered, expected_predicted, expected_smoothed = run_cv_with_gains(
        tuple(observations),
        tuple(timestamps.tolist()),
        (filter_gain,) * 7,
        (smoother_gain,) * 7,
    )
    actual = forward_sequence_batched_windows(
        model, observations, timestamps, lag_seconds=10, max_samples=20
    )
    for actual_values, expected in (
        (actual.predicted, expected_predicted),
        (actual.filtered, expected_filtered),
        (actual.smoothed, expected_smoothed),
    ):
        torch.testing.assert_close(
            actual_values, torch.stack(expected), rtol=1e-13, atol=1e-13
        )


def test_shared_cv_initialization_and_two_optimizer_steps_match():
    from leader_following.config import load_benchmark
    from leader_following.estimation.train_rtsnet import (
        _initialize_from_shared_estimation,
    )

    scalar_model = _model()
    observations, timestamps = _case()
    _initialize_from_shared_estimation(
        scalar_model,
        load_benchmark(Path(__file__).parents[2] / "configs/benchmark.toml")[
            "estimation"
        ],
        [SimpleNamespace(timestamps_s=timestamps)],
    )
    batch_model = deepcopy(scalar_model)
    scalar_optimizer = torch.optim.Adam(scalar_model.parameters(), lr=1e-4)
    batch_optimizer = torch.optim.Adam(batch_model.parameters(), lr=1e-4)
    labels = observations + torch.tensor([0.07, -0.03], dtype=observations.dtype)
    settings = dict(lag_seconds=0.2, max_samples=3)
    for _ in range(2):
        scalar = scalar_model.forward_sequence(observations, timestamps, **settings)
        batched = forward_sequence_batched_windows(
            batch_model, observations, timestamps, **settings
        )
        torch.testing.assert_close(
            batched.smoothed, scalar.smoothed, rtol=2e-11, atol=2e-12
        )
        for model, result, optimizer in (
            (scalar_model, scalar, scalar_optimizer),
            (batch_model, batched, batch_optimizer),
        ):
            optimizer.zero_grad(set_to_none=True)
            (result.smoothed[:, :2] - labels).square().mean().backward()
            assert all(
                torch.isfinite(parameter.grad).all() for parameter in model.parameters()
            )
            optimizer.step()
        for expected, actual in zip(
            scalar_model.parameters(), batch_model.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-12)
    assert batch_model.FC2[2].weight.count_nonzero() > 0
    assert batch_model.FC1_bw[2].weight.count_nonzero() > 0


def test_fp32_nonzero_head_gradients_match_with_prediction_only_suffixes():
    from leader_following.config import load_benchmark
    from leader_following.estimation.train_rtsnet import (
        _initialize_from_shared_estimation,
    )

    torch.manual_seed(276)
    scalar_model = RTSNet1()
    timestamps = torch.arange(32, dtype=torch.float64) * 0.05
    index = torch.arange(32, dtype=torch.float32)
    labels = torch.stack((20 + 0.15 * index, 10 + 0.05 * index), dim=1)
    observations = labels + torch.stack(
        (0.2 * index.sin(), 0.1 * (index * 1.3).cos()), dim=1
    )
    mask = torch.ones(32, dtype=torch.bool)
    mask[[10, 22, 30, 31]] = False
    _initialize_from_shared_estimation(
        scalar_model,
        load_benchmark(Path(__file__).parents[2] / "configs/benchmark.toml")[
            "estimation"
        ],
        [SimpleNamespace(timestamps_s=timestamps)],
    )
    settings = dict(observation_mask=mask, lag_seconds=0.2, max_samples=8)
    optimizer = torch.optim.Adam(scalar_model.parameters(), lr=1e-4)
    initial = scalar_model.forward_sequence(observations, timestamps, **settings)
    (initial.smoothed[mask, :2] - labels[mask]).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    batch_model = deepcopy(scalar_model)
    expected = scalar_model.forward_sequence(observations, timestamps, **settings)
    actual = forward_sequence_batched_windows(
        batch_model, observations, timestamps, **settings
    )
    torch.testing.assert_close(actual.smoothed, expected.smoothed, atol=2e-5, rtol=2e-5)
    for result in (expected, actual):
        (result.smoothed[mask, :2] - labels[mask]).square().mean().backward()
    for (name, reference), (_, batched) in zip(
        scalar_model.named_parameters(), batch_model.named_parameters(), strict=True
    ):
        torch.testing.assert_close(
            batched.grad, reference.grad, atol=1e-7, rtol=2e-3, msg=name
        )
        error_l2 = (batched.grad.double() - reference.grad.double()).norm()
        reference_l2 = reference.grad.double().norm()
        assert error_l2 <= max(1e-10, 2e-3 * reference_l2), name


def test_missing_segment_gradients_and_full_filter_history_are_preserved():
    scalar_model = _model()
    batch_model = deepcopy(scalar_model)
    observations, timestamps = _case()
    scalar_input = observations.clone().requires_grad_()
    batch_input = observations.clone().requires_grad_()
    settings = dict(
        observation_mask=torch.tensor(
            [False, True, False, True, True, True, False, True]
        ),
        segments=("a",) * 4 + ("b",) * 4,
        lag_seconds=0,
        max_samples=1,
    )
    scalar = scalar_model.forward_sequence(scalar_input, timestamps, **settings)
    batched = forward_sequence_batched_windows(
        batch_model, batch_input, timestamps, **settings
    )
    for result in (scalar, batched):
        result.smoothed[-1].square().sum().backward()
    torch.testing.assert_close(
        batch_input.grad, scalar_input.grad, rtol=2e-10, atol=2e-12
    )
    assert batch_input.grad[4].abs().sum() > 0  # Outside the final smoothing window.
    assert batch_input.grad[:4].count_nonzero() == 0  # Previous identity is reset.
    assert (
        batch_input.grad[6].count_nonzero() == 0
    )  # Missing observations are not used.
    for expected, actual in zip(
        scalar_model.parameters(), batch_model.parameters(), strict=True
    ):
        if expected.grad is None:
            assert actual.grad is None
        else:
            torch.testing.assert_close(
                actual.grad, expected.grad, rtol=2e-9, atol=2e-11
            )


@pytest.mark.parametrize(
    "override,message",
    [
        ({"lag_seconds": -1}, "lag_seconds"),
        ({"lag_seconds": float("nan")}, "lag_seconds"),
        ({"max_samples": True}, "max_samples"),
        ({"max_samples": 0}, "max_samples"),
        ({"observation_mask": torch.ones(2, dtype=torch.bool)}, "observation_mask"),
        ({"segments": ("a",)}, "segments"),
    ],
)
def test_invalid_sequence_options_match_scalar_validation(override, message):
    observations, timestamps = _case()
    settings = dict(lag_seconds=0.2, max_samples=3)
    settings.update(override)
    with pytest.raises(ValueError, match=message):
        forward_sequence_batched_windows(_model(), observations, timestamps, **settings)


def test_timestamp_validation_within_segments():
    observations, timestamps = _case()
    timestamps[3] = timestamps[2]
    with pytest.raises(ValueError, match="increase"):
        forward_sequence_batched_windows(
            _model(), observations, timestamps, lag_seconds=1, max_samples=3
        )
    timestamps[3] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        forward_sequence_batched_windows(
            _model(), observations, timestamps, lag_seconds=1, max_samples=3
        )
