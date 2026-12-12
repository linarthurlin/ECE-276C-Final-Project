import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from leader_following.config import load_benchmark
from leader_following.evaluation.object_dataset import generate_object_dataset
from leader_following.models.rtsnet import BoundedRTSNetSmoother, RTSNet1
from leader_following.estimation.train_rtsnet import load_training_episodes
from leader_following.estimation.train_rtsnet import (
    _evaluate,
    _validate_physics_summary,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "benchmark.toml"


def test_differentiable_sequence_matches_bounded_stream_outputs():
    torch.manual_seed(77)
    model = RTSNet1()
    timestamps = torch.tensor([0.0, 0.1, 0.27, 0.4, 0.65], dtype=torch.float32)
    observations = torch.tensor(
        [[0.0, 0.0], [0.15, 0.02], [0.31, 0.04], [0.39, 0.1], [0.7, 0.12]]
    )
    mask = torch.tensor([True, True, False, True, True])
    output = model.forward_sequence(
        observations,
        timestamps,
        observation_mask=mask,
        lag_seconds=0.25,
        max_samples=8,
    )

    inference = BoundedRTSNetSmoother(model, lag_seconds=0.25, max_samples=8)
    released = {}
    retained = ()
    for index in range(len(timestamps)):
        retained = inference.update(
            float(timestamps[index]),
            tuple(float(value) for value in observations[index])
            if mask[index]
            else None,
            segment=(0, "leader", 1),
        )
        released.update(
            {row.timestamp_s: row.smoothed_state for row in inference.released}
        )
    released.update({row.timestamp_s: row.smoothed_state for row in retained})
    assert output.state_mask.all()
    expected = torch.tensor([released[float(value)] for value in timestamps])
    assert torch.allclose(output.smoothed, expected, atol=1e-6, rtol=1e-6)


def test_sequence_position_loss_backpropagates_through_both_gain_heads():
    torch.manual_seed(12)
    model = RTSNet1()
    timestamps = torch.arange(8, dtype=torch.float32) * 0.1
    observations = torch.stack((timestamps * 1.2, torch.sin(timestamps)), dim=1)
    labels = torch.stack((timestamps, torch.sin(timestamps) * 0.5), dim=1)
    output = model.forward_sequence(
        observations,
        timestamps,
        observation_mask=torch.ones(8, dtype=torch.bool),
        lag_seconds=0.2,
        max_samples=8,
    )
    loss = torch.nn.functional.mse_loss(
        output.smoothed[output.state_mask, :2], labels[output.state_mask]
    )
    loss.backward()
    assert model.FC2[2].weight.grad is not None
    assert torch.isfinite(model.FC2[2].weight.grad).all()
    assert model.FC2[2].weight.grad.abs().sum() > 0
    assert model.FC1_bw[2].weight.grad is not None
    assert torch.isfinite(model.FC1_bw[2].weight.grad).all()
    assert model.FC1_bw[2].weight.grad.abs().sum() > 0


def test_sequence_resets_segments_and_predicts_masked_observations_with_actual_dt():
    model = RTSNet1()
    observations = torch.tensor(
        [[0.0, 0.0], [0.2, 0.0], [float("nan"), float("nan")], [8.0, 2.0]]
    )
    timestamps = torch.tensor([0.0, 0.1, 0.35, 0.0])
    segments = ((0, 1, 1), (0, 1, 1), (0, 1, 1), (1, 1, 2))
    output = model.forward_sequence(
        observations,
        timestamps,
        observation_mask=torch.tensor([True, True, False, True]),
        segments=segments,
        lag_seconds=0.5,
        max_samples=8,
    )
    assert output.state_mask.tolist() == [True, True, True, True]
    assert torch.isfinite(output.filtered).all()
    assert torch.allclose(output.filtered[2, 0], output.predicted[2, 0])
    assert output.filtered[3].tolist() == pytest.approx([8.0, 2.0, 0.0, 0.0])
    assert not torch.allclose(output.predicted[2], output.filtered[1])


def test_missing_samples_skip_gain_and_preserve_forward_hidden_state():
    observations = torch.tensor(
        [[0.0, 0.0], [0.1, 0.0], [float("nan"), float("nan")], [0.35, 0.02]]
    )
    timestamps = torch.tensor([0.0, 0.1, 0.2, 0.3])
    mask = torch.tensor([True, True, False, True])
    hidden_inputs = []

    def capture_hidden(_module, args):
        hidden_inputs.append(args[1].detach().clone())

    model = RTSNet1()
    handle = model.GRU_Q.register_forward_pre_hook(capture_hidden)
    model.forward_sequence(
        observations,
        timestamps,
        observation_mask=mask,
        lag_seconds=0.2,
        max_samples=8,
    )
    handle.remove()
    assert len(hidden_inputs) == 2
    no_gap_inputs = []
    no_gap_model = RTSNet1()
    no_gap_model.load_state_dict(model.state_dict())
    handle = no_gap_model.GRU_Q.register_forward_pre_hook(
        lambda _module, args: no_gap_inputs.append(args[1].detach().clone())
    )
    no_gap_model.forward_sequence(
        observations[[0, 1, 3]],
        timestamps[[0, 1, 3]],
        observation_mask=torch.ones(3, dtype=torch.bool),
        lag_seconds=0.2,
        max_samples=8,
    )
    handle.remove()
    assert len(no_gap_inputs) == 2
    assert torch.allclose(hidden_inputs[1], no_gap_inputs[1])

    stream_hidden_inputs = []
    stream_model = RTSNet1()
    stream_model.load_state_dict(model.state_dict())
    handle = stream_model.GRU_Q.register_forward_pre_hook(
        lambda _module, args: stream_hidden_inputs.append(args[1].detach().clone())
    )
    stream = BoundedRTSNetSmoother(stream_model, lag_seconds=0.2, max_samples=8)
    for index in range(len(timestamps)):
        stream.update(
            float(timestamps[index]),
            tuple(float(value) for value in observations[index])
            if mask[index]
            else None,
            segment=(0, "leader", 1),
        )
    handle.remove()
    assert len(stream_hidden_inputs) == 2
    assert torch.allclose(stream_hidden_inputs[1], no_gap_inputs[1])


def _write_rows(path: Path, rows):
    path.write_bytes(
        gzip.compress(
            b"".join(
                json.dumps(row, separators=(",", ":"), sort_keys=True).encode() + b"\n"
                for row in rows
            ),
            mtime=0,
        )
    )


def _generate_episode(root: Path, name: str, *, split: str, family: str, offset: float):
    source_dir = root / f"source-{name}"
    source_dir.mkdir(parents=True)
    geometry_path = source_dir / "derived-geometry.jsonl.gz"
    geometry, ego = [], []
    for frame in range(6):
        time = frame * 0.1
        episode = f"episode-{name}"
        ego_pose = [20.0 + offset + frame * 0.2, 5.0, 0.0]
        lead_pose = [ego_pose[0] + 10.0 + frame * 0.1, 6.0, 0.0]
        geometry.append(
            {
                "episode": episode,
                "frame": frame,
                "timestamp_s": time,
                "ego_xyyaw": ego_pose,
                "leader_xyyaw_in_estimated_ego_odometry": lead_pose,
            }
        )
        ego.append(
            {
                "episode": episode,
                "frame": frame,
                "timestamp_s": time,
                "follower_speed_mps": 2.0,
                "follower_yaw_rate_rps": 0.0,
                "yaw_rate_interval_s": 0.1,
                "follower_acceleration_mps2": 0.0,
                "steering": 0.0,
                "steering_is_actual": True,
                "throttle": 0.2,
                "brake": 0.0,
                "ego_xyyaw": ego_pose,
            }
        )
    _write_rows(geometry_path, geometry)
    _write_rows(source_dir / "observation.jsonl.gz", ego)
    return generate_object_dataset(
        geometry_path,
        CONFIG,
        root / f"dataset-{name}",
        profile_name="zero",
        seed=3,
        route_group=family,
        split=split,
    )


def test_training_loader_uses_hash_verified_estimator_local_labels(tmp_path):
    train = _generate_episode(
        tmp_path, "train", split="train", family="family-a", offset=3.0
    )
    validation = _generate_episode(
        tmp_path, "validation", split="validation", family="family-b", offset=15.0
    )
    (train_episode,), (validation_episode,) = load_training_episodes(
        [train], [validation], config_path=CONFIG
    )
    assert train_episode.split == "train"
    assert validation_episode.split == "validation"
    assert train_episode.observation_mask.all()
    assert torch.isfinite(train_episode.labels_xy).all()
    assert train_episode.labels_xy[0].tolist() == pytest.approx(
        validation_episode.labels_xy[0].tolist()
    )
    assert (
        train_episode.metadata["source_trajectory_sha256"]
        != validation_episode.metadata["source_trajectory_sha256"]
    )


def test_training_loader_rejects_source_variants_crossing_splits(tmp_path):
    train = _generate_episode(
        tmp_path, "train", split="train", family="family-a", offset=3.0
    )
    shared_source = tmp_path / "source-train" / "derived-geometry.jsonl.gz"
    validation = generate_object_dataset(
        shared_source,
        CONFIG,
        tmp_path / "dataset-variant-validation",
        profile_name="low",
        seed=4,
        route_group="family-a",
        split="validation",
    )
    with pytest.raises(ValueError, match="split"):
        load_training_episodes([train], [validation], config_path=CONFIG)


def test_physics_gate_rejects_unqualified_object_manifests(tmp_path):
    train = _generate_episode(
        tmp_path, "train", split="train", family="family-a", offset=3.0
    )
    validation = _generate_episode(
        tmp_path, "validation", split="validation", family="family-b", offset=15.0
    )
    train_episode, validation_episode = load_training_episodes(
        [train], [validation], config_path=CONFIG
    )
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "status": "PASS",
                "final_test_capture_started": False,
                "qualified_sources": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="qualified_sources"):
        _validate_physics_summary((train_episode, validation_episode), summary)


def test_validation_metrics_use_common_observation_backed_support(tmp_path):
    train = _generate_episode(
        tmp_path, "train", split="train", family="family-a", offset=3.0
    )
    validation = _generate_episode(
        tmp_path, "validation", split="validation", family="family-b", offset=15.0
    )
    _, (validation_episode,) = load_training_episodes(
        [train], [validation], config_path=CONFIG
    )
    measurement_mask = validation_episode.observation_mask.clone()
    measurement_mask[2] = False
    masked_episode = replace(validation_episode, observation_mask=measurement_mask)
    report = _evaluate(
        RTSNet1(),
        (masked_episode,),
        load_benchmark(CONFIG)["estimation"],
        lag_seconds=0.2,
        max_samples=8,
        device="cpu",
    )
    assert report["observed_support_count"] == len(measurement_mask) - 1
    assert report["prediction_only_count"] == 1
    assert report["common_observed_support_count"] == len(measurement_mask) - 1
    assert report["learned_position_count"] == report["common_observed_support_count"]


@pytest.mark.parametrize("split", ["test", "final_test", "development"])
def test_training_loader_rejects_non_train_validation_manifests(tmp_path, split):
    train = _generate_episode(
        tmp_path, "train", split="train", family="family-a", offset=0.0
    )
    path = _generate_episode(
        tmp_path, "held", split="test", family="family-b", offset=5.0
    )
    if split != "test":
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["split"] = split
        path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        load_training_episodes([train], [path], config_path=CONFIG)


@pytest.fixture
def training_case(tmp_path, monkeypatch):
    """Real six-row object streams; physical collection is outside this unit boundary."""
    import leader_following.estimation.train_rtsnet as trainer

    train = _generate_episode(
        tmp_path, "fit", split="train", family="fit-a", offset=3.0
    )
    validation = _generate_episode(
        tmp_path, "val", split="validation", family="val-b", offset=15.0
    )
    summary = tmp_path / "physics.json"
    summary.write_text('{"unit_boundary": true}', encoding="utf-8")
    monkeypatch.setattr(
        trainer,
        "_validate_physics_summary",
        lambda *_: {
            "path": str(summary),
            "sha256": trainer._file_sha256(summary),
            "qualified_sources": [],
        },
    )
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield (
        trainer,
        {
            "train_manifests": [train],
            "validation_manifests": [validation],
            "config_path": CONFIG,
            "physics_summary": summary,
            "epochs": 3,
            "device": "cpu",
            "lag_seconds": 0.15,
            "max_samples": 3,
        },
    )
    torch.set_num_threads(previous_threads)


def test_formal_training_defaults_are_complete_and_explicit_cuda():
    import inspect
    from leader_following.estimation.train_rtsnet import train_rtsnet

    defaults = inspect.signature(train_rtsnet).parameters
    assert defaults["max_training_rows"].default is None
    assert defaults["epochs"].default == 75
    assert defaults["learning_rate"].default == 1e-4
    assert defaults["patience"].default == 10
    assert defaults["device"].default == "cuda"
    assert defaults["sequence_backend"].default == "scalar"


def test_classical_validation_cache_preserves_metrics_and_reuses_only_its_inputs(
    training_case, monkeypatch
):
    trainer, kwargs = training_case
    _, episodes = trainer.load_training_episodes(
        kwargs["train_manifests"], kwargs["validation_manifests"],
        config_path=kwargs["config_path"],
    )
    estimation = load_benchmark(CONFIG)["estimation"]
    options = dict(lag_seconds=.15, max_samples=3, device="cpu")
    model = RTSNet1()
    expected = trainer._evaluate(model, episodes, estimation, **options)
    cache = trainer._build_classical_validation_cache(episodes, estimation, **options)

    def should_not_recompute(*args, **kwargs):
        raise AssertionError("Static classical validation was recomputed")

    monkeypatch.setattr(trainer, "_classical_positions", should_not_recompute)
    for _ in range(2):
        assert trainer._evaluate(
            model, episodes, estimation, classical_cache=cache, **options
        ) == expected
    with pytest.raises(ValueError, match="cache"):
        trainer._evaluate(
            model, episodes, estimation, classical_cache=cache,
            **{**options, "lag_seconds": .2},
        )


def test_training_exports_validation_best_and_keeps_resumable_last(
    training_case, tmp_path, monkeypatch
):
    trainer, kwargs = training_case
    evaluate = trainer._evaluate
    metrics = iter((1.0, 2.0, 3.0))

    def evaluate_with_controlled_score(*args, **kw):
        report = evaluate(*args, **kw)
        report["historical_position_rmse_m"] = next(metrics)
        return report

    monkeypatch.setattr(trainer, "_evaluate", evaluate_with_controlled_score)
    out = tmp_path / "best-run"
    receipt = trainer.train_rtsnet(**dict(kwargs, epochs=6), output_dir=out, patience=2)
    assert receipt["training"]["completed_epochs"] == 3
    assert receipt["training"]["stop_reason"] == "early_stopping"
    assert receipt["training"]["best_epoch"] == 1
    assert receipt["validation"]["historical_position_rmse_m"] == 1.0
    assert len(receipt["training"]["validation_by_epoch"]) == 3
    assert receipt["training_row_coverage"]["selected_total"] == 6
    assert receipt["training_row_coverage"][
        "independent_source_sample_span_s"
    ] == pytest.approx(0.5)
    assert receipt["training_row_coverage"]["per_episode"][0][
        "selected_sample_span_s"
    ] == pytest.approx(0.5)
    assert receipt["training_row_coverage"]["per_episode"][0]["eligible_targets"] == 6
    assert receipt["execution"]["optimizer_steps"] == 3
    assert receipt["execution"]["backward_calls"] == 3
    best = torch.load(out / "best.pt", weights_only=True)
    last = torch.load(out / "last.pt", weights_only=True)
    exported = torch.load(out / "rtsnet.pt", weights_only=True)
    assert best["completed_epochs"] == 1
    assert last["completed_epochs"] == 3
    assert last["optimizer_state_dict"]["state"]
    assert any(
        not torch.equal(value, last["state_dict"][key])
        for key, value in best["state_dict"].items()
    )
    assert all(
        torch.equal(value, exported["state_dict"][key])
        for key, value in best["state_dict"].items()
    )
    with pytest.raises(FileExistsError):
        trainer.train_rtsnet(**kwargs, output_dir=out)


def test_resume_after_validation_interrupt_matches_uninterrupted(
    training_case, tmp_path, monkeypatch
):
    trainer, kwargs = training_case
    clean_dir, interrupted_dir = tmp_path / "clean", tmp_path / "interrupted"
    trainer.train_rtsnet(**kwargs, output_dir=clean_dir)
    evaluate = trainer._evaluate
    calls = 0

    def interrupted_evaluation(*args, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("unit interruption")
        return evaluate(*args, **kw)

    monkeypatch.setattr(trainer, "_evaluate", interrupted_evaluation)
    with pytest.raises(KeyboardInterrupt):
        trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir)
    progress = json.loads((interrupted_dir / "receipt.json").read_text())
    assert progress["status"] == "interrupted"
    assert progress["resume_checkpoint"]["authoritative"] is True
    assert progress["resume_checkpoint"]["receipt_progress_authoritative"] is False
    assert progress["execution"]["optimizer_steps"] == 2
    monkeypatch.setattr(trainer, "_evaluate", evaluate)
    receipt = trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir, resume=True)
    clean = torch.load(clean_dir / "last.pt", weights_only=True)
    resumed = torch.load(interrupted_dir / "last.pt", weights_only=True)
    assert receipt["training"]["completed_epochs"] == 3
    assert clean["training_history"] == resumed["training_history"]
    assert clean["validation_history"] == resumed["validation_history"]
    assert clean["epochs_without_improvement"] == resumed["epochs_without_improvement"]
    assert torch.equal(clean["rng"]["torch"], resumed["rng"]["torch"])
    assert all(
        torch.equal(value, resumed["state_dict"][key])
        for key, value in clean["state_dict"].items()
    )
    assert (
        clean["optimizer_state_dict"]["param_groups"]
        == resumed["optimizer_state_dict"]["param_groups"]
    )
    for param, state in clean["optimizer_state_dict"]["state"].items():
        for name, value in state.items():
            assert torch.equal(
                value, resumed["optimizer_state_dict"]["state"][param][name]
            )
    events = [
        json.loads(line)
        for line in (interrupted_dir / "progress.jsonl").read_text().splitlines()
    ]
    assert any(event["event"] == "interrupted" for event in events)
    assert any(event["event"] == "resumed" for event in events)


@pytest.mark.parametrize(
    "changed",
    [
        "learning_rate",
        "epochs",
        "seed",
        "patience",
        "max_training_rows",
        "lag_seconds",
        "max_samples",
    ],
)
def test_resume_rejects_changed_run_settings(training_case, tmp_path, changed):
    trainer, kwargs = training_case
    out = tmp_path / "identity"
    trainer.train_rtsnet(**kwargs, output_dir=out)
    altered = dict(kwargs, learning_rate=1e-4, patience=10, max_training_rows=None)
    altered[changed] = {
        "learning_rate": 2e-4,
        "epochs": 4,
        "seed": 5,
        "patience": 3,
        "max_training_rows": 4,
        "lag_seconds": 0.2,
        "max_samples": 4,
    }[changed]
    before = (out / "last.pt").read_bytes()
    with pytest.raises(ValueError, match="identity"):
        trainer.train_rtsnet(**altered, output_dir=out, resume=True)
    assert (out / "last.pt").read_bytes() == before


def test_training_counts_missing_uninitialized_and_explicit_pilot_cap(
    training_case, tmp_path, monkeypatch
):
    trainer, kwargs = training_case
    loader = trainer.load_training_episodes

    def masked_loader(*args, **kw):
        train, validation = loader(*args, **kw)
        mask = train[0].observation_mask.clone()
        mask[[0, 3]] = False
        return (replace(train[0], observation_mask=mask),), validation

    monkeypatch.setattr(trainer, "load_training_episodes", masked_loader)
    receipt = trainer.train_rtsnet(
        **dict(kwargs, epochs=1), output_dir=tmp_path / "pilot", max_training_rows=5
    )
    coverage = receipt["training_row_coverage"]
    row = coverage["per_episode"][0]
    assert coverage["mode"] == "pilot_prefix_cap"
    assert row["selected"] == 5
    assert row["excluded_by_cap"] == 1
    assert row["missing_observations"] == 2
    assert row["prediction_only"] == 1
    assert row["uninitialized"] == 1
    assert row["eligible_targets"] == 3
    assert row["excluded_from_loss"] == 2
    assert row["causal_windows"] == 5  # four initialized arrivals and final flush


def test_full_default_consumes_rows_after_legacy_prefix(
    training_case, tmp_path, monkeypatch
):
    trainer, kwargs = training_case
    loader = trainer.load_training_episodes

    def longer_loader(*args, **kw):
        train, validation = loader(*args, **kw)
        original = train[0]
        times = torch.arange(133, dtype=torch.float64) * 0.1
        observations = torch.stack(
            (times.float(), 0.01 * times.float().square()), dim=1
        )
        episode = replace(
            original,
            timestamps_s=times,
            observations_xy=observations,
            labels_xy=observations + 0.01,
            observation_mask=torch.ones(133, dtype=torch.bool),
            segments=(original.segments[0],) * 133,
        )
        return (episode,), validation

    monkeypatch.setattr(trainer, "load_training_episodes", longer_loader)
    receipt = trainer.train_rtsnet(
        **dict(kwargs, epochs=1, lag_seconds=0.0, max_samples=1),
        output_dir=tmp_path / "later",
    )
    row = receipt["training_row_coverage"]["per_episode"][0]
    assert row["rows_consumed"] == row["eligible_targets"] == 133
    assert row["excluded_by_cap"] == 0
    assert receipt["execution"]["supervised_targets_consumed"] == 133
    assert receipt["training_row_coverage"]["mode"] == "complete_trajectories"


@pytest.mark.parametrize("interruption", ["optimizer", "checkpoint"])
def test_resume_replays_only_uncommitted_episode(
    training_case, tmp_path, monkeypatch, interruption
):
    trainer, kwargs = training_case
    kwargs = dict(kwargs, epochs=2)
    clean_dir, interrupted_dir = tmp_path / "clean-mid", tmp_path / "interrupted-mid"
    trainer.train_rtsnet(**kwargs, output_dir=clean_dir)
    if interruption == "optimizer":
        original = torch.optim.Adam.step
        calls = 0

        def interrupt_step(self, *args, **kw):
            nonlocal calls
            result = original(self, *args, **kw)
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt("after optimizer changed uncommitted model")
            return result

        monkeypatch.setattr(torch.optim.Adam, "step", interrupt_step)
    else:
        original = trainer._save_checkpoint
        calls = 0

        def interrupt_save(path, payload):
            nonlocal calls
            if path.name == "last.pt":
                calls += 1
                if calls == 4:
                    raise KeyboardInterrupt("before publishing episode checkpoint")
            return original(path, payload)

        monkeypatch.setattr(trainer, "_save_checkpoint", interrupt_save)
    with pytest.raises(KeyboardInterrupt):
        trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir)
    if interruption == "optimizer":
        monkeypatch.setattr(torch.optim.Adam, "step", original)
    else:
        monkeypatch.setattr(trainer, "_save_checkpoint", original)
    receipt = trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir, resume=True)
    clean = torch.load(clean_dir / "last.pt", weights_only=True)
    resumed = torch.load(interrupted_dir / "last.pt", weights_only=True)
    assert clean["training_history"] == resumed["training_history"]
    assert receipt["execution"]["optimizer_steps"] == 2
    assert all(
        torch.equal(value, resumed["state_dict"][key])
        for key, value in clean["state_dict"].items()
    )


@pytest.mark.parametrize(
    "changed", ["code", "config", "manifest", "physics", "checkpoint_identity"]
)
def test_resume_binds_source_config_dataset_and_checkpoint(
    training_case, tmp_path, monkeypatch, changed
):
    trainer, kwargs = training_case
    out = tmp_path / "bindings"
    trainer.train_rtsnet(**kwargs, output_dir=out)
    original_digest = trainer.file_digest
    if changed == "code":
        monkeypatch.setattr(
            trainer,
            "file_digest",
            lambda path: "changed-code"
            if Path(path).name == "rtsnet.py"
            else original_digest(path),
        )
    elif changed == "config":
        config_copy = tmp_path / "config.toml"
        config_copy.write_bytes(CONFIG.read_bytes() + b"\n# changed identity\n")
        kwargs = dict(kwargs, config_path=config_copy)
    elif changed == "manifest":
        path = kwargs["train_manifests"][0]
        metadata = json.loads(path.read_text())
        metadata["unit_extra"] = True
        path.write_text(json.dumps(metadata), encoding="utf-8")
    elif changed == "physics":
        kwargs["physics_summary"].write_text(
            '{"unit_boundary": "changed"}', encoding="utf-8"
        )
    else:
        state = torch.load(out / "last.pt", weights_only=True)
        state["identity"]["settings"]["seed"] = 0
        torch.save(state, out / "last.pt")
    before = (out / "last.pt").read_bytes()
    with pytest.raises(ValueError):
        trainer.train_rtsnet(**kwargs, output_dir=out, resume=True)
    assert (out / "last.pt").read_bytes() == before


def test_atomic_checkpoint_failure_retains_previous_complete_file(tmp_path):
    from leader_following.estimation.train_rtsnet import _atomic_write

    path = tmp_path / "atomic.pt"
    path.write_bytes(b"complete previous checkpoint")

    def failing_write(stream):
        stream.write(b"incomplete")
        raise OSError("interrupted storage")

    with pytest.raises(OSError, match="interrupted storage"):
        _atomic_write(path, failing_write)
    assert path.read_bytes() == b"complete previous checkpoint"
    assert not path.with_name("atomic.pt.tmp").exists()


@pytest.mark.parametrize("device", ["cuda", "auto"])
def test_formal_cuda_never_falls_back_to_cpu(
    training_case, tmp_path, monkeypatch, device
):
    trainer, kwargs = training_case
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = tmp_path / "no-gpu"
    with pytest.raises(ValueError, match="CUDA was requested"):
        trainer.train_rtsnet(**dict(kwargs, device=device), output_dir=out)
    assert not out.exists()


def test_resume_restores_all_rng_generators(training_case, tmp_path, monkeypatch):
    import random
    import numpy as np

    trainer, kwargs = training_case
    sequence = trainer._sequence_output

    def randomized_sequence(model, episode, **kw):
        perturbation = (
            torch.rand_like(episode.observations_xy)
            * (np.random.random() + random.random())
            * 0.001
        )
        return sequence(
            model,
            replace(episode, observations_xy=episode.observations_xy + perturbation),
            **kw,
        )

    monkeypatch.setattr(trainer, "_sequence_output", randomized_sequence)
    clean_dir, interrupted_dir = tmp_path / "rng-clean", tmp_path / "rng-resume"
    trainer.train_rtsnet(**kwargs, output_dir=clean_dir)
    evaluate = trainer._evaluate
    calls = 0

    def fail_validation(*args, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            # Consume all generators after the committed episode checkpoint.
            torch.rand(3)
            np.random.random(3)
            random.random()
            raise KeyboardInterrupt("randomized validation")
        return evaluate(*args, **kw)

    monkeypatch.setattr(trainer, "_evaluate", fail_validation)
    with pytest.raises(KeyboardInterrupt):
        trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir)
    monkeypatch.setattr(trainer, "_evaluate", evaluate)
    trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir, resume=True)
    clean = torch.load(clean_dir / "last.pt", weights_only=True)
    resumed = torch.load(interrupted_dir / "last.pt", weights_only=True)
    assert clean["training_history"] == resumed["training_history"]
    assert clean["validation_history"] == resumed["validation_history"]
    assert clean["rng"]["numpy"] == resumed["rng"]["numpy"]
    assert clean["rng"]["python"] == resumed["rng"]["python"]
    assert torch.equal(clean["rng"]["torch"], resumed["rng"]["torch"])


def test_resume_does_not_repeat_a_completed_episode(
    training_case, tmp_path, monkeypatch
):
    trainer, kwargs = training_case
    other_train = _generate_episode(
        tmp_path, "fit-other", split="train", family="fit-c", offset=30.0
    )
    kwargs = dict(
        kwargs, train_manifests=kwargs["train_manifests"] + [other_train], epochs=1
    )
    out = tmp_path / "two-episodes"
    original = torch.optim.Adam.step
    calls = 0

    def fail_second_step(self, *args, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("second episode")
        return original(self, *args, **kw)

    monkeypatch.setattr(torch.optim.Adam, "step", fail_second_step)
    with pytest.raises(KeyboardInterrupt):
        trainer.train_rtsnet(**kwargs, output_dir=out)
    state = torch.load(out / "last.pt", weights_only=True)
    assert state["completed_epochs"] == 0
    assert state["next_episode"] == 1
    monkeypatch.setattr(torch.optim.Adam, "step", original)
    receipt = trainer.train_rtsnet(**kwargs, output_dir=out, resume=True)
    assert receipt["execution"]["optimizer_steps"] == 2
    assert receipt["execution"]["training_rows_consumed"] == 12
    events = [
        json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()
    ]
    completed = [event for event in events if event["event"] == "episode_completed"]
    assert [event["episode_index"] for event in completed] == [0, 1]


def test_candidate_requires_a_real_optimizer_update(training_case, tmp_path):
    trainer, kwargs = training_case
    out = tmp_path / "no-gradient"
    with pytest.raises(ValueError, match="optimizer"):
        trainer.train_rtsnet(
            **dict(kwargs, epochs=1), output_dir=out, max_training_rows=1
        )
    assert not (out / "rtsnet.pt").exists()


def test_usage_window_counts_match_actual_smoothing_calls(training_case):
    trainer, kwargs = training_case
    (episode,), _ = trainer.load_training_episodes(
        kwargs["train_manifests"], kwargs["validation_manifests"], config_path=CONFIG
    )
    mask = episode.observation_mask.clone()
    mask[[0, 3]] = False
    episode = replace(
        episode,
        observation_mask=mask,
        segments=((0, "one", 1),) * 3 + ((0, "two", 2),) * 3,
    )
    model = RTSNet1()
    smooth = model.smooth_window
    actual_window_rows = []

    def count_windows(records):
        actual_window_rows.append(len(records))
        return smooth(records)

    model.smooth_window = count_windows
    output = trainer._sequence_output(
        model, episode, lag_seconds=0.1, max_samples=2, device="cpu"
    )
    usage = trainer._usage(episode, output, lag_seconds=0.1, max_samples=2)
    assert usage["causal_windows"] == len(actual_window_rows)
    assert usage["causal_window_rows"] == sum(actual_window_rows)
    assert usage["maximum_smoothing_window_rows"] == max(actual_window_rows)
    assert usage["initialized_segments"] == 2
    assert usage["eligible_targets"] == 4
    assert usage["uninitialized"] == 2


def test_training_cli_forwards_formal_defaults_and_resume(tmp_path, monkeypatch):
    import runpy
    import leader_following.estimation.train_rtsnet as trainer

    calls = []
    monkeypatch.setattr(
        trainer,
        "train_rtsnet",
        lambda *args, **kwargs: calls.append((args, kwargs)) or {},
    )
    main = runpy.run_path(str(ROOT / "scripts" / "train_rtsnet.py"))["main"]
    main(
        [
            "--train-manifests",
            str(tmp_path / "train.json"),
            "--validation-manifests",
            str(tmp_path / "val.json"),
            "--physics-summary",
            str(tmp_path / "physics.json"),
            "--output-dir",
            str(tmp_path / "run"),
            "--resume",
        ]
    )
    settings = calls[0][1]
    assert settings["max_training_rows"] is None
    assert settings["epochs"] == 75
    assert settings["learning_rate"] == 1e-4
    assert settings["patience"] == 10
    assert settings["device"] == "cuda"
    assert settings["resume"] is True

    assert settings["sequence_backend"] == "scalar"
    main(
        [
            "--train-manifests",
            str(tmp_path / "train.json"),
            "--validation-manifests",
            str(tmp_path / "val.json"),
            "--physics-summary",
            str(tmp_path / "physics.json"),
            "--output-dir",
            str(tmp_path / "run"),
            "--sequence-backend",
            "batched_windows",
        ]
    )
    assert calls[1][1]["sequence_backend"] == "batched_windows"


def test_training_archives_exact_config_and_rejects_modified_archive(
    training_case, tmp_path
):
    trainer, kwargs = training_case
    out = tmp_path / "archived-config"
    trainer.train_rtsnet(**dict(kwargs, epochs=1), output_dir=out)
    assert (out / "config.toml").read_bytes() == Path(
        kwargs["config_path"]
    ).read_bytes()
    (out / "config.toml").write_text("changed configuration", encoding="utf-8")
    with pytest.raises(ValueError, match="archived configuration"):
        trainer.train_rtsnet(**dict(kwargs, epochs=1), output_dir=out, resume=True)


@pytest.mark.parametrize("sequence_backend", ["scalar", "batched_windows"])
def test_explicit_training_backend_consumes_full_tail_and_reports_actual_work(
    training_case, tmp_path, monkeypatch, sequence_backend
):
    trainer, kwargs = training_case
    loader = trainer.load_training_episodes

    def longer_loader(*args, **kw):
        train, validation = loader(*args, **kw)
        times = torch.arange(133, dtype=torch.float64) * 0.1
        observations = torch.stack(
            (times.float(), 0.001 * times.float().square()), dim=1
        )
        episode = replace(
            train[0],
            timestamps_s=times,
            observations_xy=observations,
            labels_xy=observations + 0.01,
            observation_mask=torch.ones(133, dtype=torch.bool),
            segments=(train[0].segments[0],) * 133,
        )
        return (episode,), validation

    monkeypatch.setattr(trainer, "load_training_episodes", longer_loader)
    receipt = trainer.train_rtsnet(
        **dict(kwargs, epochs=1, lag_seconds=0.2, max_samples=3),
        output_dir=tmp_path / sequence_backend,
        sequence_backend=sequence_backend,
    )
    row = receipt["training_row_coverage"]["per_episode"][0]
    assert row["rows_consumed"] == row["eligible_targets"] == 133
    assert receipt["training"]["sequence_backend"] == sequence_backend
    assert receipt["validation"]["sequence_backend"] == sequence_backend
    work = row["backend_execution"]
    assert work["sequence_backend"] == sequence_backend
    if sequence_backend == "scalar":
        assert work["scalar_window_calls"] == row["causal_windows"]
        assert "batched_windows" not in work
    else:
        assert work["batched_windows"] < row["causal_windows"]
        assert work["batched_window_rows"] < row["causal_window_rows"]
        assert "scalar_window_calls" not in work
        assert any(
            Path(name).name == "rtsnet_training.py"
            for name in receipt["source_code_sha256"]
        )
    assert receipt["execution"]["backend_execution"] == work
    assert (
        receipt["validation"]["per_episode"][0]["backend_execution"]["sequence_backend"]
        == sequence_backend
    )


def test_batched_backend_resume_and_identity(training_case, tmp_path, monkeypatch):
    trainer, kwargs = training_case
    kwargs = dict(kwargs, sequence_backend="batched_windows")
    clean_dir, interrupted_dir = tmp_path / "batch-clean", tmp_path / "batch-resume"
    trainer.train_rtsnet(**kwargs, output_dir=clean_dir)
    evaluate = trainer._evaluate
    calls = 0

    def fail_validation(*args, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("batched validation interruption")
        return evaluate(*args, **kw)

    monkeypatch.setattr(trainer, "_evaluate", fail_validation)
    with pytest.raises(KeyboardInterrupt):
        trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir)
    monkeypatch.setattr(trainer, "_evaluate", evaluate)
    trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir, resume=True)
    clean = torch.load(clean_dir / "last.pt", weights_only=True)
    resumed = torch.load(interrupted_dir / "last.pt", weights_only=True)
    assert clean["training_history"] == resumed["training_history"]
    assert clean["validation_history"] == resumed["validation_history"]
    assert all(
        torch.equal(value, resumed["state_dict"][key])
        for key, value in clean["state_dict"].items()
    )
    assert (
        clean["execution"]["backend_execution"]
        == resumed["execution"]["backend_execution"]
    )
    before = (interrupted_dir / "last.pt").read_bytes()
    with pytest.raises(ValueError, match="identity"):
        trainer.train_rtsnet(
            **dict(kwargs, sequence_backend="scalar"),
            output_dir=interrupted_dir,
            resume=True,
        )
    original_digest = trainer.file_digest
    monkeypatch.setattr(
        trainer,
        "file_digest",
        lambda path: "changed-batched-backend"
        if Path(path).name == "rtsnet_training.py"
        else original_digest(path),
    )
    with pytest.raises(ValueError, match="identity"):
        trainer.train_rtsnet(**kwargs, output_dir=interrupted_dir, resume=True)
    assert (interrupted_dir / "last.pt").read_bytes() == before
