import numpy as np
import pytest
import torch

from leader_following.models.rtsnet import (
    BoundedRTSNetSmoother,
    RTSNet1,
    constant_velocity_transition,
    filter_update,
    normalize_feature,
    rts_update,
    run_cv_with_gains,
)


def test_paper_feature_distinction_and_gain_network_dimensions():
    model = RTSNet1()

    assert model.FC5[0].in_features == 4
    assert model.FC5[0].out_features == 20
    assert model.FC6[0].in_features == 4
    assert model.FC6[0].out_features == 20
    assert model.FC7[0].in_features == 4
    assert model.FC7[0].out_features == 20
    assert model.GRU_Q.input_size == 20
    assert model.GRU_Q.hidden_size == 16
    assert model.GRU_Sigma.input_size == 36
    assert model.GRU_Sigma.hidden_size == 16
    assert model.GRU_S.input_size == 24
    assert model.GRU_S.hidden_size == 4
    assert model.FC2[0].in_features == 20
    assert model.FC2[0].out_features == 800
    assert model.FC2[2].out_features == 8
    assert model.GRU_Q_bw.input_size == 20
    assert model.GRU_Q_bw.hidden_size == 16
    assert model.GRU_Sigma_bw.input_size == 56
    assert model.GRU_Sigma_bw.hidden_size == 16
    assert model.FC1_bw[0].out_features == 640
    assert model.FC1_bw[2].out_features == 16

    filtered_next = torch.tensor([1.0, 0.0, 1.0, 0.0])
    predicted_next = torch.tensor([0.5, 0.5, 1.0, 0.0])
    smoothed_next = torch.tensor([1.5, 0.0, 1.0, 0.0])
    b1, b2, _ = model.backward_features(
        smoothed_next, filtered_next, predicted_next, None
    )
    assert not torch.equal(b1, b2)
    assert torch.allclose(b1, normalize_feature(smoothed_next - predicted_next))
    assert torch.allclose(b2, normalize_feature(smoothed_next - filtered_next))


def test_feature_normalization_and_hidden_state_reset_are_finite():
    model = RTSNet1()
    assert torch.equal(normalize_feature(torch.zeros(4)), torch.zeros(4))
    assert torch.isfinite(normalize_feature(torch.tensor([1e-30, 0.0, 0.0, 0.0]))).all()

    hidden = model.initial_hidden()
    assert hidden["q"].shape == (1, 1, 16)
    assert hidden["sigma"].shape == (1, 1, 16)
    assert hidden["s"].shape == (1, 1, 4)
    changed = {key: value + 1 for key, value in hidden.items()}
    reset = model.initial_hidden()
    assert all(torch.equal(reset[key], hidden[key]) for key in hidden)
    assert all(not torch.equal(reset[key], changed[key]) for key in hidden)
    assert torch.equal(hidden["q"], hidden["q_bw"])
    assert torch.equal(hidden["sigma"], hidden["sigma_bw"])


def test_forward_gain_uses_approved_architecture_two_cascade_wiring():
    model = RTSNet1()
    events = {}

    def hook(name):
        def record(_module, args, output=None):
            value = args[0] if output is None else output
            if isinstance(value, tuple):
                value = value[0]
            events[name] = value.detach().clone()
        return record

    handles = []
    for name in ("FC5", "FC6", "FC7", "GRU_Q", "GRU_Sigma", "FC1", "GRU_S", "FC2", "FC3", "FC4"):
        module = getattr(model, name)
        handles.append(module.register_forward_pre_hook(hook(name + "_in")))
        handles.append(module.register_forward_hook(hook(name + "_out")))
    raw = tuple(torch.tensor(values, dtype=torch.float32) for values in (
        [0.2, 0.1], [0.3, -0.4], [0.5, -0.2, 0.1, 0.4],
        [-0.1, 0.2, 0.3, 0.2],
    ))
    model.filter_gain(raw, model.initial_hidden())
    for handle in handles:
        handle.remove()

    f1, f2, f3, f4 = (normalize_feature(value) for value in raw)
    assert torch.allclose(events["FC5_in"], f3)
    assert torch.allclose(events["FC6_in"], f4)
    assert torch.allclose(events["FC7_in"], torch.cat((f1, f2)))
    assert torch.allclose(events["GRU_Q_in"].reshape(20), events["FC5_out"])
    assert torch.allclose(
        events["GRU_Sigma_in"].reshape(36),
        torch.cat((events["GRU_Q_out"].reshape(16), events["FC6_out"])),
    )
    assert torch.allclose(events["FC1_in"], events["GRU_Sigma_out"].reshape(16))
    assert torch.allclose(
        events["GRU_S_in"].reshape(24),
        torch.cat((events["FC1_out"], events["FC7_out"])),
    )
    assert torch.allclose(
        events["FC2_in"],
        torch.cat((events["GRU_Sigma_out"].reshape(16), events["GRU_S_out"].reshape(4))),
    )
    assert torch.allclose(
        events["FC3_in"],
        torch.cat((events["GRU_S_out"].reshape(4), events["FC2_out"])),
    )
    assert torch.allclose(
        events["FC4_in"],
        torch.cat((events["GRU_Sigma_out"].reshape(16), events["FC3_out"])),
    )


def test_injected_classical_cv_gains_reproduce_multistep_filter_and_rts():
    timestamps = np.asarray([0.0, 0.1, 0.3, 0.45, 0.75])
    observations = np.asarray(
        [[0.0, 0.2], [0.16, 0.12], [0.31, 0.08], [0.43, 0.21], [0.72, 0.18]]
    )
    spectral_density = 0.7
    measurement_covariance = np.diag([0.08, 0.12])
    observation_matrix = np.zeros((2, 4))
    observation_matrix[:, :2] = np.eye(2)
    state = np.asarray([*observations[0], 0.0, 0.0])
    covariance = np.diag([0.08, 0.12, 1.5, 1.5])
    filtered_expected = [state.copy()]
    predicted_expected = [state.copy()]
    filtered_covariances = [covariance.copy()]
    predicted_covariances = [covariance.copy()]
    transitions = [np.eye(4)]
    filter_gains = []

    for index, dt in enumerate(np.diff(timestamps), start=1):
        transition = np.eye(4)
        transition[:2, 2:] = dt * np.eye(2)
        process_covariance = spectral_density * np.kron(
            [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2)
        )
        predicted_state = transition @ state
        predicted_covariance = transition @ covariance @ transition.T + process_covariance
        cross = predicted_covariance @ observation_matrix.T
        innovation_covariance = observation_matrix @ cross + measurement_covariance
        gain = np.linalg.solve(innovation_covariance, cross.T).T
        state = predicted_state + gain @ (observations[index] - observation_matrix @ predicted_state)
        residual = np.eye(4) - gain @ observation_matrix
        covariance = residual @ predicted_covariance @ residual.T + gain @ measurement_covariance @ gain.T
        predicted_expected.append(predicted_state)
        filtered_expected.append(state.copy())
        predicted_covariances.append(predicted_covariance)
        filtered_covariances.append(covariance)
        transitions.append(transition)
        filter_gains.append(torch.tensor(gain, dtype=torch.float64))

    smoother_gains = [None] * (len(timestamps) - 1)
    smoothed_expected = [value.copy() for value in filtered_expected]
    for index in range(len(timestamps) - 2, -1, -1):
        cross_covariance = filtered_covariances[index] @ transitions[index + 1].T
        gain = np.linalg.solve(predicted_covariances[index + 1], cross_covariance.T).T
        smoother_gains[index] = torch.tensor(gain, dtype=torch.float64)
        smoothed_expected[index] += gain @ (
            smoothed_expected[index + 1] - predicted_expected[index + 1]
        )

    filtered, predicted, smoothed = run_cv_with_gains(
        tuple(torch.tensor(value, dtype=torch.float64) for value in observations),
        tuple(float(value) for value in timestamps),
        tuple(filter_gains),
        tuple(smoother_gains),
    )
    np.testing.assert_allclose(torch.stack(filtered).numpy(), filtered_expected, atol=1e-10)
    np.testing.assert_allclose(torch.stack(predicted).numpy(), predicted_expected, atol=1e-10)
    np.testing.assert_allclose(torch.stack(smoothed).numpy(), smoothed_expected, atol=1e-10)


def test_stream_forward_features_use_previous_filter_evolution_and_correction():
    model = RTSNet1()
    captured = {}
    handles = [
        model.FC5.register_forward_pre_hook(
            lambda _module, args: captured.__setitem__("evolution", args[0].detach().clone())
        ),
        model.FC6.register_forward_pre_hook(
            lambda _module, args: captured.__setitem__("correction", args[0].detach().clone())
        ),
    ]
    smoother = BoundedRTSNetSmoother(model, lag_seconds=10.0, max_samples=8)
    segment = (0, "leader", 1)
    first = smoother.update(0.0, (0.0, 0.0), segment=segment)
    second = smoother.update(0.1, (0.2, -0.1), segment=segment)
    previous_filtered = torch.tensor(second[-1].filtered_state)
    previous_prediction = constant_velocity_transition(0.1) @ torch.tensor(
        first[-1].filtered_state
    )
    expected_evolution = normalize_feature(previous_filtered - torch.tensor(first[-1].filtered_state))
    expected_correction = normalize_feature(previous_filtered - previous_prediction)

    smoother.update(0.25, (0.4, -0.05), segment=segment)
    for handle in handles:
        handle.remove()
    assert torch.allclose(captured["evolution"], expected_evolution)
    assert torch.allclose(captured["correction"], expected_correction)


def test_injected_gains_match_classical_filter_and_rts_updates():
    predicted = torch.tensor([2.0, -1.0, 0.4, 0.2], dtype=torch.float64)
    measurement = torch.tensor([2.5, -0.5], dtype=torch.float64)
    kalman_gain = torch.tensor(
        [[0.7, 0.1], [0.0, 0.6], [0.2, 0.0], [0.0, 0.3]],
        dtype=torch.float64,
    )
    filtered = filter_update(predicted, measurement, kalman_gain)
    assert torch.allclose(
        filtered, predicted + kalman_gain @ (measurement - predicted[:2])
    )

    predicted_next = torch.tensor([3.0, 0.0, 0.4, 0.2], dtype=torch.float64)
    smoothed_next = predicted_next + torch.tensor([0.2, -0.1, 0.0, 0.0])
    smoother_gain = torch.eye(4, dtype=torch.float64) * 0.25
    smoothed = rts_update(filtered, predicted_next, smoothed_next, smoother_gain)
    assert torch.allclose(
        smoothed, filtered + smoother_gain @ (smoothed_next - predicted_next)
    )


def test_gain_heads_receive_finite_gradients():
    model = RTSNet1()
    features = tuple(torch.tensor(value, dtype=torch.float32) for value in (
        [0.5, -0.1], [0.1, 0.3], [0.4, -0.2, 0.1, 0.0],
        [0.1, 0.2, -0.1, 0.2],
    ))
    gain, _ = model.filter_gain(features, model.initial_hidden())
    gain.square().sum().backward()
    assert model.FC2[2].weight.grad is not None
    assert torch.isfinite(model.FC2[2].weight.grad).all()
    assert model.FC2[2].weight.grad.abs().sum() > 0

    model.zero_grad(set_to_none=True)
    backward_features = tuple(
        normalize_feature(torch.tensor(value, dtype=torch.float32))
        for value in (
            [0.2, 0.1, 0.0, 0.0], [0.4, -0.1, 0.1, 0.0],
            [0.0, 0.0, 0.1, 0.0],
        )
    )
    gain, _ = model.smoother_gain(backward_features, model.initial_hidden())
    gain.square().sum().backward()
    assert model.FC1_bw[2].weight.grad is not None
    assert torch.isfinite(model.FC1_bw[2].weight.grad).all()
    assert model.FC1_bw[2].weight.grad.abs().sum() > 0


def test_actual_dt_drives_transition_and_missing_samples_predict_only():
    transition = constant_velocity_transition(0.25, dtype=torch.float64)
    state = torch.tensor([0.0, 1.0, 2.0, -1.0], dtype=torch.float64)
    assert torch.allclose(
        transition @ state, torch.tensor([0.5, 0.75, 2.0, -1.0], dtype=torch.float64)
    )

    smoother = BoundedRTSNetSmoother(
        RTSNet1(), lag_seconds=0.0, max_samples=8
    )
    smoother.update(0.0, (0.0, 0.0), segment=(0, "leader", 1))
    rows = smoother.update(0.25, None, segment=(0, "leader", 1))
    assert rows[-1].observation_backed is False
    assert rows[-1].filtered_state[0] == pytest.approx(0.0)
    assert rows[-1].timestamp_s == pytest.approx(0.25)


def test_bounded_window_commits_once_and_preserves_filter_boundary():
    model = RTSNet1()
    smoother = BoundedRTSNetSmoother(model, lag_seconds=10.0, max_samples=3)
    segment = (2, "leader", 4)
    outputs = []
    released = []
    for index in range(5):
        outputs.append(
            smoother.update(float(index), (float(index), 0.0), segment=segment)
        )
        released.extend(smoother.released)
    assert len(smoother.retained) == 3
    assert [row.timestamp_s for row in released] == [0.0, 1.0]
    assert len({row.timestamp_s for row in released}) == 2
    assert smoother.boundary_state is not None
    assert smoother.boundary_state.shape == (4,)
    assert smoother.boundary_state.tolist() == pytest.approx(released[-1].filtered_state)


def test_prefix_outputs_are_causal_and_segments_reset_all_recurrent_state():
    torch.manual_seed(11)
    model = RTSNet1()
    prefix = BoundedRTSNetSmoother(model, lag_seconds=5.0, max_samples=16)
    segment = (0, 7, 1)
    for timestamp, position in ((0.0, (0.0, 0.0)), (0.1, (0.1, 0.0)), (0.2, (0.2, 0.02))):
        prefix.update(timestamp, position, segment=segment)
    expected = prefix.retained
    assert expected[-1].smoothed_state == pytest.approx(expected[-1].filtered_state)

    replay = BoundedRTSNetSmoother(model, lag_seconds=5.0, max_samples=16)
    for timestamp, position in ((0.0, (0.0, 0.0)), (0.1, (0.1, 0.0)), (0.2, (0.2, 0.02))):
        replay.update(timestamp, position, segment=segment)
    replay.update(0.3, (0.3, 0.05), segment=segment)
    assert [row.filtered_state for row in replay.retained[:3]] == pytest.approx(
        [row.filtered_state for row in expected]
    )

    reset = BoundedRTSNetSmoother(model, lag_seconds=5.0, max_samples=16)
    reset.update(0.0, (0.0, 0.0), segment=(0, 7, 1))
    reset.update(0.1, (0.1, 0.0), segment=(0, 7, 1))
    after_reset = reset.update(0.0, (10.0, 2.0), segment=(1, 7, 2))
    assert len(after_reset) == 1
    assert after_reset[0].filtered_state == pytest.approx((10.0, 2.0, 0.0, 0.0))


def test_timestamp_order_and_window_limits_are_validated():
    smoother = BoundedRTSNetSmoother(RTSNet1(), lag_seconds=0.2, max_samples=2)
    smoother.update(1.0, (0.0, 0.0), segment=(0, 1, 1))
    with pytest.raises(ValueError, match="increase"):
        smoother.update(1.0, (0.1, 0.0), segment=(0, 1, 1))
