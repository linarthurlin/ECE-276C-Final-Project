"""Bounded supplemental qualification, using tiny CPU traces only."""

import json
import gzip
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch

from leader_following.config import file_digest
from leader_following.models.rtsnet import RTSNet1


@pytest.fixture
def tool():
    return runpy.run_path(str(Path(__file__).parents[2] / "scripts/qualify_reference_checkpoint.py"))


def episode(mask=(True, True, False, True, True)):
    return SimpleNamespace(
        timestamps_s=torch.tensor([0., .07, .19, .24, .41], dtype=torch.float64),
        observations_xy=torch.tensor([[1., 2.], [1.1, 2.], [0., 0.], [1.3, 2.1], [1.4, 2.]]),
        observation_mask=torch.tensor(mask),
        segments=((2, "leader", 3),) * 5,
    )


def test_cpu_stream_checks_actual_dt_dropout_release_prefix_and_reset(tool):
    torch.set_num_threads(1)
    torch.manual_seed(276)
    model = RTSNet1().eval()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    result = tool["stream_probe"](model, episode(), lag_seconds=.12, max_samples=3)
    assert all(result["checks"].values())
    assert result["coverage"]["rows"] == 5
    assert result["coverage"]["prediction_only"] == 1
    assert result["coverage"]["released"] > 0
    assert result["coverage"]["prefix_samples"] > 0
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_trace_parity_rejects_values_and_identity_changes(tool):
    model = RTSNet1().eval()
    trace = tool["stream_probe"](model, episode(), lag_seconds=.12, max_samples=3)["trace"]
    assert tool["compare_traces"](trace, trace)["pass"]
    changed = json.loads(json.dumps(trace))
    changed[-1]["retained"][-1]["filtered_state"][0] += .1
    assert not tool["compare_traces"](trace, changed)["pass"]
    changed = json.loads(json.dumps(trace))
    changed[-1]["retained"][-1]["segment"][0] += 1
    assert not tool["compare_traces"](trace, changed)["pass"]


@pytest.mark.parametrize("status", ["training", "interrupted", "PASS", ""])
def test_binding_rejects_noncompleted_candidates_before_loading_weights(tool, tmp_path, status):
    candidate = tmp_path / "receipt.json"
    candidate.write_text(json.dumps({"status": status}))
    with pytest.raises(ValueError, match="completed"):
        tool["bind_inputs"](candidate, tmp_path / "config.toml", tmp_path / "cpu.json")


def test_binding_rejects_failed_cpu_receipt(tool, tmp_path):
    candidate = tmp_path / "receipt.json"
    candidate.write_text(json.dumps({"status": "candidate_pending_root_fidelity_validation"}))
    cpu = tmp_path / "cpu.json"
    cpu.write_text(json.dumps({"status": "FAIL"}))
    with pytest.raises(ValueError, match="CPU qualification"):
        tool["bind_inputs"](candidate, tmp_path / "config.toml", cpu)


def test_select_source_prefers_dropout_then_stable_path(tool, tmp_path):
    items = []
    for name, mask in [("b", [True, False]), ("a", [True, True]), ("c", [True, False])]:
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "manifest.json"
        observations = folder / "observations.jsonl.gz"
        with gzip.open(observations, "wt") as stream:
            stream.write("\n".join(json.dumps({"measurement": {"valid": valid}}) for valid in mask))
        path.write_text(json.dumps({"files": {"observations": {"sha256": file_digest(observations)}}}))
        items.append({"path": str(path), "split": "validation", "sha256": file_digest(path)})
    assert tool["select_source"](items) == tmp_path / "b" / "manifest.json"


@pytest.fixture
def bound_candidate(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text("frozen = true\n")
    physics = tmp_path / "physics.json"
    physics.write_text("{}")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    weights = {"state_dict": RTSNet1().state_dict(), "completed_epochs": 2}
    torch.save(weights, tmp_path / "rtsnet.pt")
    torch.save(weights, tmp_path / "best.pt")
    model_source = Path("src/leader_following/models/rtsnet.py")
    identity = {
        "config_sha256": file_digest(config),
        "source_code_sha256": {str(model_source): file_digest(model_source)},
        "manifests": [{"path": str(manifest), "sha256": file_digest(manifest), "split": "validation"}],
        "physical_qualification": {"path": str(physics), "sha256": file_digest(physics)},
        "settings": {"epochs": 3},
    }
    candidate = {**identity, "status": "candidate_pending_root_fidelity_validation",
                 "training": {"completed_epochs": 3, "next_episode": 0, "best_epoch": 2,
                              "stop_reason": "epoch_budget", "epochs": 3},
                 "checkpoint": {"path": "rtsnet.pt", "sha256": file_digest(tmp_path / "rtsnet.pt")}}
    candidate_path = tmp_path / "receipt.json"
    candidate_path.write_text(json.dumps(candidate))
    (tmp_path / "run.json").write_text(json.dumps(identity))
    cpu = {"status": "PASS", "checks": {name: "PASS" for name in ("fidelity", "provenance", "validation", "runtime_latency")},
           "training_receipt_sha256": file_digest(candidate_path), "config_sha256": file_digest(config),
           "checkpoint_sha256": candidate["checkpoint"]["sha256"],
           "model_source_sha256": file_digest(model_source)}
    cpu_path = tmp_path / "cpu.json"
    cpu_path.write_text(json.dumps(cpu))
    return candidate_path, config, cpu_path


def test_binding_accepts_actual_best_and_rejects_changed_identities(tool, bound_candidate):
    candidate_path, config, cpu = bound_candidate
    _, _, evidence = tool["bind_inputs"](candidate_path, config, cpu)
    assert evidence["checkpoint_sha256"] == file_digest(candidate_path.with_name("rtsnet.pt"))
    config.write_text("frozen = false\n")
    with pytest.raises(ValueError, match="Exact config hash changed"):
        tool["bind_inputs"](candidate_path, config, cpu)


def test_binding_rejects_changed_actual_best_even_with_intact_export(tool, bound_candidate):
    candidate_path, config, cpu = bound_candidate
    best = candidate_path.with_name("best.pt")
    payload = torch.load(best, weights_only=True)
    payload["state_dict"]["prior_Q"][0] += 1
    torch.save(payload, best)
    with pytest.raises(ValueError, match="actual best"):
        tool["bind_inputs"](candidate_path, config, cpu)


def test_archived_segment_change_is_a_separate_reset_probe(tool):
    source = episode()
    source.segments = ((1, "leader", 1),) * 3 + ((1, "leader", 2),) * 2
    result = tool["stream_probe"](RTSNet1().eval(), source, lag_seconds=.12, max_samples=3)
    assert all(result["checks"].values())
    assert result["explicit_segment_probe"]["status"] == "PASS"
    assert result["explicit_segment_probe"]["prewarm_row"] == 3
    assert result["coverage"]["rows"] == 5


def test_nonfinite_parity_is_failed_and_remains_json_serializable(tool):
    row = {"released": [], "retained": [{"timestamp_s": 0., "segment": (0, 1, 0),
           "observation_backed": True, "filtered_state": [float("inf")] * 4,
           "smoothed_state": [0.] * 4}]}
    result = tool["compare_traces"]([row], [row])
    assert result["pass"] is False
    json.dumps(result, allow_nan=False)


def test_gpu_latency_is_descriptive_while_cpu_deployment_deadline_is_enforced(tool):
    result = tool["latency_assessment"]({"cpu": {"latency": {"p95_s": .02}},
                                         "cuda": {"latency": {"p95_s": .2}}}, .04)
    assert result["checks"] == {"cpu_deployment_inference_latency": True}
    assert result["device_comparisons"]["cuda"]["within_cpu_deadline"] is False
    assert result["deployment_device"] == "cpu"
    result = tool["latency_assessment"]({"cpu": {"latency": {"p95_s": .05}},
                                         "cuda": {"latency": {"p95_s": .01}}}, .04)
    assert result["checks"]["cpu_deployment_inference_latency"] is False
