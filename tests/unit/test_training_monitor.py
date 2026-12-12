"""Monitoring fixtures only; no simulator, CUDA, or training updates."""

import json

import pytest

from scripts.monitor_rtsnet_training import (
    ProgressTail,
    derive_state,
    estimate_eta,
    scalar_points,
)


def fixture_events():
    events = [{"event": "started"}]
    for epoch, seconds, error in ((1, 2.0, 0.2), (2, 3.0, 0.21)):
        events.extend(
            {
                "event": "episode_completed",
                "epoch": epoch,
                "episode_index": i,
                "seconds": seconds,
                "loss_mse": 0.01,
            }
            for i in range(2)
        )
        events.append(
            {
                "event": "epoch_completed",
                "epoch": epoch,
                "train_loss_mse": 0.01,
                "validation": {
                    "historical_position_rmse_m": error,
                    "matched_classical_cv_rts_rmse_m": 0.3,
                },
            }
        )
    events.append(
        {
            "event": "episode_completed",
            "epoch": 3,
            "episode_index": 0,
            "seconds": 2.5,
            "loss_mse": 0.008,
        }
    )
    return events


def fixture_snapshot():
    return {
        "training": {
            "epochs": 10,
            "patience": 3,
            "completed_epochs": 2,
            "next_episode": 1,
            "best_epoch": 1,
            "epochs_without_improvement": 1,
        },
        "execution": {
            "training_step_seconds": 20,
            "validation_seconds": 4,
            "wall_seconds": 28,
            "optimizer_steps": 5,
        },
    }


def test_incremental_tail_retains_partial_record_and_does_not_repeat(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_bytes(b'{"event":"started"}\n{"event":"res')
    tail = ProgressTail(path)
    assert tail.poll() == [{"event": "started"}]
    assert tail.poll() == []
    with path.open("ab") as stream:
        stream.write(b'umed"}\n')
    assert tail.poll() == [{"event": "resumed"}]


def test_malformed_complete_line_is_not_silently_hidden(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_bytes(b"bad json\n")
    with pytest.raises(json.JSONDecodeError):
        ProgressTail(path).poll()


def test_state_comes_from_events_and_resume_clears_interruption():
    events = fixture_events()
    state = derive_state(events, 2)
    assert state["completed_epochs"] == 2
    assert state["episode_cursor"] == 1
    assert state["optimizer_steps"] == 5
    assert state["best_epoch"] == 1
    assert state["epochs_without_improvement"] == 1
    assert state["status"] == "running"
    events += [{"event": "interrupted", "completed_epochs": 2, "next_episode": 1}]
    assert derive_state(events, 2)["status"] == "interrupted"
    events += [{"event": "resumed", "completed_epochs": 2, "next_episode": 1}]
    resumed = derive_state(events, 2)
    assert resumed["status"] == "running"
    assert "error" not in resumed


def test_eta_separates_budget_from_conditional_early_stopping():
    events = fixture_events()
    state = derive_state(events, 2)
    eta = estimate_eta(fixture_snapshot(), events, state, 2)
    assert eta["median_epoch_seconds"] == pytest.approx(8.6)
    assert eta["remaining_budget_epochs"] == 7.5
    assert eta["budget_remaining_seconds"] == pytest.approx(64.5)
    assert eta["earliest_if_no_further_improvement_seconds"] == pytest.approx(12.9)
    assert (
        eta["budget_lower_seconds"]
        <= eta["budget_remaining_seconds"]
        <= eta["budget_upper_seconds"]
    )


def test_scalar_points_keep_epoch_and_optimizer_step_axes_distinct():
    points = scalar_points(fixture_events(), 2)
    assert ("validation/rtsnet_rmse_m", 2, 0.21) in points
    assert ("training/episode_loss_mse", 5, 0.008) in points
    assert len([p for p in points if p[0] == "validation/rtsnet_rmse_m"]) == 2


def test_completed_fit_has_zero_eta_even_before_epoch_budget():
    events = fixture_events() + [
        {"event": "completed", "completed_epochs": 2, "stop_reason": "early_stopping"}
    ]
    eta = estimate_eta(fixture_snapshot(), events, derive_state(events, 2), 2)
    assert eta["remaining_budget_epochs"] == 0
    assert eta["budget_remaining_seconds"] == 0
    assert eta["budget_upper_seconds"] == 0
    assert eta["earliest_if_no_further_improvement_seconds"] == 0


def test_formal_telemetry_and_eta_include_measured_full_epoch_overhead():
    events = fixture_events()
    for event in events:
        if event["event"] == "epoch_completed":
            event.update(epoch_seconds=12.0, epoch_timing_complete=True,
                         learning_rate=.0001, best_epoch=1,
                         epochs_without_improvement=event["epoch"] - 1,
                         early_stopping_patience=3, wall_seconds=event["epoch"] * 12.0,
                         cuda_peak_allocated_bytes=1024)
    points = scalar_points(events, 2)
    assert ("validation/relative_improvement_pct", 1, pytest.approx(100 / 3)) in points
    assert ("optim/learning_rate", 2, .0001) in points
    assert ("timing/epoch_seconds", 2, 12.0) in points
    assert ("progress/best_epoch", 2, 1) in points
    assert ("system/cuda_peak_allocated_bytes", 2, 1024) in points
    eta = estimate_eta(fixture_snapshot(), events, derive_state(events, 2), 2)
    assert eta["median_epoch_seconds"] == 12.0
    assert eta["budget_remaining_seconds"] == 90.0
