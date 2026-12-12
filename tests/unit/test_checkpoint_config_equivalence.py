"""Exact training provenance and explicitly reported runtime compatibility."""

from copy import deepcopy
from pathlib import Path
import json
import runpy
from types import SimpleNamespace

import pytest

from leader_following.config import file_digest, load_benchmark


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "validate_rtsnet_checkpoint.py"
CONFIG = ROOT / "configs" / "benchmark.toml"


@pytest.fixture(scope="module")
def validator():
    return runpy.run_path(str(SCRIPT))


@pytest.fixture
def archived_configs(tmp_path):
    candidate_path = tmp_path / "run" / "receipt.json"
    candidate_path.parent.mkdir()
    archive = candidate_path.with_name("config.toml")
    # Qualification also runs after the canonical flag has already been frozen.
    archive.write_bytes(
        CONFIG.read_bytes().replace(b"scored_frozen = true", b"scored_frozen = false")
    )
    runtime = tmp_path / "runtime.toml"
    runtime.write_bytes(archive.read_bytes())
    candidate = {"config_sha256": file_digest(archive)}
    return candidate_path, candidate, archive, runtime


def test_identical_archived_config_preserves_exact_cli_case(
    validator, archived_configs
):
    candidate_path, candidate, archive, runtime = archived_configs
    config, proof = validator["_configuration_binding"](
        candidate,
        candidate_path=candidate_path,
        runtime_config_path=runtime,
    )
    assert config == load_benchmark(runtime)
    assert proof["training_config_path"] == str(archive.resolve())
    assert proof["training_config_sha256"] == candidate["config_sha256"]
    assert proof["runtime_config_sha256"] == file_digest(runtime)
    assert proof["kind"] == "identical_parsed_config"
    assert proof["administrative_changes"] == []
    assert proof["all_other_fields_identical"] is True
    # The automatic post-fit launcher can still pass the archived path itself.
    _, same_path_proof = validator["_configuration_binding"](
        candidate,
        candidate_path=candidate_path,
        runtime_config_path=archive,
    )
    assert same_path_proof == {**proof, "runtime_config_sha256": file_digest(archive)}


def test_runtime_comments_may_change_hash_without_semantic_change(
    validator, archived_configs
):
    candidate_path, candidate, archive, runtime = archived_configs
    runtime.write_bytes(archive.read_bytes() + b"\n# runtime formatting only\n")
    assert file_digest(runtime) != candidate["config_sha256"]
    _, proof = validator["_configuration_binding"](
        candidate,
        candidate_path=candidate_path,
        runtime_config_path=runtime,
    )
    assert proof["kind"] == "identical_parsed_config"
    assert proof["runtime_config_sha256"] == file_digest(runtime)
    assert proof["training_config_sha256"] == file_digest(archive)


def test_only_false_to_true_freeze_has_explicit_administrative_proof(
    validator, archived_configs
):
    candidate_path, candidate, archive, runtime = archived_configs
    runtime.write_bytes(
        archive.read_bytes().replace(b"scored_frozen = false", b"scored_frozen = true")
    )
    config, proof = validator["_configuration_binding"](
        candidate,
        candidate_path=candidate_path,
        runtime_config_path=runtime,
    )
    assert config["experiment"]["scored_frozen"] is True
    assert proof["kind"] == "scored_freeze_only"
    assert proof["administrative_changes"] == [
        {
            "path": "experiment.scored_frozen",
            "training_value": False,
            "runtime_value": True,
        }
    ]
    assert proof["all_other_fields_identical"] is True
    assert proof["runtime_config_sha256"] != proof["training_config_sha256"]


def test_training_full_byte_hash_cannot_be_replaced_by_semantic_equivalence(
    validator, archived_configs
):
    candidate_path, candidate, archive, runtime = archived_configs
    archive.write_bytes(
        archive.read_bytes() + b"\n# same semantics, changed training provenance\n"
    )
    with pytest.raises(ValueError, match="Training config SHA256"):
        validator["_configuration_binding"](
            candidate,
            candidate_path=candidate_path,
            runtime_config_path=runtime,
        )


def test_legacy_without_archive_uses_exact_runtime_config(validator, archived_configs):
    candidate_path, candidate, archive, runtime = archived_configs
    archive.unlink()
    _, proof = validator["_configuration_binding"](
        candidate,
        candidate_path=candidate_path,
        runtime_config_path=runtime,
    )
    assert proof["training_config_path"] == str(runtime.resolve())
    runtime.write_bytes(
        runtime.read_bytes().replace(b"scored_frozen = false", b"scored_frozen = true")
    )
    with pytest.raises(ValueError, match="Training config SHA256"):
        validator["_configuration_binding"](
            candidate,
            candidate_path=candidate_path,
            runtime_config_path=runtime,
        )


def test_explicit_training_path_overrides_default_archive(
    validator, archived_configs, tmp_path
):
    candidate_path, candidate, archive, runtime = archived_configs
    explicit = tmp_path / "explicit-training.toml"
    explicit.write_bytes(archive.read_bytes())
    archive.write_text("invalid default archive", encoding="utf-8")
    _, proof = validator["_configuration_binding"](
        candidate,
        candidate_path=candidate_path,
        runtime_config_path=runtime,
        training_config_path=explicit,
    )
    assert proof["training_config_path"] == str(explicit.resolve())


@pytest.mark.parametrize("flag", [0, 1, "false", None, []])
@pytest.mark.parametrize("side", ["training", "runtime"])
def test_freeze_flag_must_be_boolean_on_both_sides(validator, flag, side):
    training = load_benchmark(CONFIG)
    runtime = deepcopy(training)
    (training if side == "training" else runtime)["experiment"]["scored_frozen"] = flag
    with pytest.raises(ValueError, match="boolean"):
        validator["_config_equivalence"](training, runtime)


def test_reverse_freeze_is_rejected_but_identical_true_is_allowed(validator):
    training = load_benchmark(CONFIG)
    training["experiment"]["scored_frozen"] = True
    runtime = deepcopy(training)
    assert (
        validator["_config_equivalence"](training, runtime)["kind"]
        == "identical_parsed_config"
    )
    runtime["experiment"]["scored_frozen"] = False
    with pytest.raises(ValueError, match="False to True"):
        validator["_config_equivalence"](training, runtime)


@pytest.mark.parametrize(
    "section,field,new_value",
    [
        ("sensor", "fov_degrees", 38.0),
        ("estimation", "acceleration_spectral_density", 0.999),
        ("estimation", "measurement_variance_x", 0.999),
        ("estimation", "measurement_variance_y", 0.999),
        ("limits", "speed_max_mps", 11.0),
        ("limits", "steering_max_rad", 0.4),
        ("controller", "deadline_seconds", 0.05),
        ("controller", "period_s", 0.1),
        ("history", "lag_seconds", 1.1),
        ("history", "max_samples", 255),
        ("spacing", "headway_seconds", 3.0),
        ("spacing", "minimum_bumper_gap_m", 4.0),
        ("vehicle", "wheelbase_m", 2.4),
        ("actuation", "acceleration_feedback_enabled", False),
        ("simulator", "fixed_delta_seconds", 0.02),
    ],
)
def test_freeze_does_not_allow_any_physical_or_policy_change(
    validator, section, field, new_value
):
    training = load_benchmark(CONFIG)
    runtime = deepcopy(training)
    runtime["experiment"]["scored_frozen"] = True
    runtime[section][field] = new_value
    with pytest.raises(ValueError, match="coupled config"):
        validator["_config_equivalence"](training, runtime)


@pytest.mark.parametrize(
    "change", ["extra", "missing", "nested_gain", "list_order", "boolean_numeric"]
)
def test_no_extra_missing_gain_or_type_changes_are_hidden_by_freeze(validator, change):
    training = load_benchmark(CONFIG)
    training["controller"]["gains"] = {"longitudinal": [1.0, 0.1], "lqr": [[1.0, 0.0]]}
    runtime = deepcopy(training)
    runtime["experiment"]["scored_frozen"] = True
    if change == "extra":
        runtime["history"]["extra_permission"] = True
    elif change == "missing":
        del runtime["controller"]["period_s"]
    elif change == "nested_gain":
        runtime["controller"]["gains"]["lqr"][0][0] = 1.1
    elif change == "list_order":
        runtime["controller"]["gains"]["longitudinal"].reverse()
    else:
        # Python ordinary equality considers True == 1.0. The config gate must not.
        runtime["controller"]["gains"]["lqr"][0][0] = True
    with pytest.raises(ValueError, match="coupled config"):
        validator["_config_equivalence"](training, runtime)


@pytest.mark.parametrize("side", ["training", "runtime"])
def test_missing_freeze_field_is_not_inferred(validator, side):
    training = load_benchmark(CONFIG)
    runtime = deepcopy(training)
    del (training if side == "training" else runtime)["experiment"]["scored_frozen"]
    with pytest.raises(ValueError, match="boolean"):
        validator["_config_equivalence"](training, runtime)


def test_round3_controller_and_publication_changes_preserve_checkpoint_binding(
    validator,
):
    training = load_benchmark(CONFIG)
    training["controller"].pop("ltv_mpc", None)
    training["research"]["official_methods"] = ["baseline", "rtsnet_history"]
    for name in ("min_seal_advance_m", "min_seal_knots"):
        training["history"].pop(name, None)
    runtime = deepcopy(training)
    runtime["controller"]["ltv_mpc"] = {"horizon_steps": 30, "tau_accel_s": 0.2}
    runtime["research"]["official_methods"] = [
        "baseline",
        "classical_rts",
        "rtsnet_history",
        "rtsnet_ltv_mpc",
    ]
    runtime["history"].update(min_seal_advance_m=4.5, min_seal_knots=4)
    proof = validator["_config_equivalence"](training, runtime)
    assert proof["kind"] == "rtsnet_coupled_config_equivalent"
    assert {change["path"] for change in proof["administrative_changes"]} == {
        "controller.ltv_mpc",
        "research.official_methods",
        "history.min_seal_advance_m",
        "history.min_seal_knots",
    }


def test_calibration_receipt_normalizes_repository_relative_path(validator):
    training = load_benchmark(CONFIG)
    runtime = deepcopy(training)
    relative = "results/runs/example/calibration.json"
    training["estimation"]["calibration_receipt"] = str(ROOT / relative)
    runtime["estimation"]["calibration_receipt"] = relative
    proof = validator["_config_equivalence"](training, runtime)
    assert proof["kind"] == "rtsnet_coupled_config_equivalent"
    runtime["estimation"]["calibration_receipt"] = "results/runs/other/calibration.json"
    with pytest.raises(ValueError):
        validator["_config_equivalence"](training, runtime)


@pytest.mark.parametrize(
    "name,new_value",
    [
        ("min_seal_advance_m", 5.0),
        ("min_seal_knots", 5),
    ],
)
def test_existing_publication_policy_cannot_change_silently(validator, name, new_value):
    training = load_benchmark(CONFIG)
    training["history"].update(min_seal_advance_m=4.5, min_seal_knots=4)
    runtime = deepcopy(training)
    runtime["history"][name] = new_value
    with pytest.raises(ValueError):
        validator["_config_equivalence"](training, runtime)


def test_unrelated_runtime_changes_are_explicitly_reported(validator):
    training = load_benchmark(CONFIG)
    runtime = deepcopy(training)
    runtime["execution"]["rpc_port"] = 23000
    runtime["numeric_collection"]["duration_s"] = 42.0
    proof = validator["_config_equivalence"](training, runtime)
    assert proof["all_other_fields_identical"] is False
    assert {change["path"] for change in proof["uncoupled_changes"]} == {
        "execution.rpc_port",
        "numeric_collection.duration_s",
    }


def test_emitted_receipt_binds_archived_config_not_runtime_bytes(
    validator, archived_configs, monkeypatch, tmp_path
):
    """Exercise receipt emission; isolate only the offline qualification workload."""
    candidate_path, candidate, archive, runtime = archived_configs
    runtime.write_bytes(archive.read_bytes() + b"\n# runtime formatting\n")
    checkpoint = candidate_path.with_name("rtsnet.pt")
    validator["torch"].save(
        {"state_dict": validator["RTSNet1"]().state_dict()}, checkpoint
    )
    physics = tmp_path / "physics.json"
    physics.write_text("{}", encoding="utf-8")
    candidate.update(
        checkpoint={"path": checkpoint.name, "sha256": file_digest(checkpoint)},
        source_code_sha256={},
        manifests=[],
        physical_qualification={"path": str(physics), "sha256": file_digest(physics)},
    )
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    # Evaluation, fidelity and timed replay have separate tests. Exercise the
    # actual persisted receipt without running that qualification workload.
    main_globals = validator["main"].__globals__
    val = SimpleNamespace(object_episode=SimpleNamespace(observations=[None]))
    monkeypatch.setitem(
        main_globals, "load_training_episodes", lambda *a, **k: ([], [val])
    )
    monkeypatch.setitem(main_globals, "_validate_physics_summary", lambda *a: None)
    monkeypatch.setitem(
        main_globals, "_evaluate", lambda *a, **k: {"historical_position_rmse_m": 0.1}
    )
    monkeypatch.setattr(
        validator["subprocess"],
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="PASS", stderr=""),
    )
    monkeypatch.setitem(
        main_globals,
        "ObjectStateEstimator",
        lambda *a: SimpleNamespace(
            update=lambda observation: SimpleNamespace(raw=None)
        ),
    )
    monkeypatch.setitem(
        main_globals,
        "RTSNetHistoryAdapter",
        lambda *a, **k: SimpleNamespace(
            metadata={"elapsed_s": 0.001, "status": "rtsnet"}, update=lambda raw: None
        ),
    )
    output = tmp_path / "validation.json"
    assert (
        validator["main"](
            [
                "--candidate",
                str(candidate_path),
                "--config",
                str(runtime),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt["config_sha256"] == file_digest(archive)
    assert receipt["runtime_config_sha256"] == file_digest(runtime)
