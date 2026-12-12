"""Validate a local RTSNet candidate and emit the required runtime receipt."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from leader_following.config import file_digest, load_benchmark
from leader_following.estimation.object_state import ObjectStateEstimator
from leader_following.estimation.checkpoint_config import (
    config_equivalence as _config_equivalence,
)
from leader_following.estimation.train_rtsnet import (
    load_training_episodes,
    _validate_physics_summary,
    _evaluate,
)
from leader_following.estimation.rtsnet_history import RTSNetHistoryAdapter
from leader_following.models.rtsnet import RTSNet1, BoundedRTSNetSmoother


def _configuration_binding(
    candidate,
    *,
    candidate_path,
    runtime_config_path,
    training_config_path=None,
):
    archive = Path(candidate_path).parent / "config.toml"
    if training_config_path is None:
        training_config_path = archive if archive.exists() else runtime_config_path
    training_config_path = Path(training_config_path).resolve()
    training_sha256 = file_digest(training_config_path)
    if training_sha256 != candidate["config_sha256"]:
        raise ValueError("Training config SHA256 does not match the candidate")
    runtime_config_path = Path(runtime_config_path)
    runtime = load_benchmark(runtime_config_path)
    equivalence = _config_equivalence(load_benchmark(training_config_path), runtime)
    return runtime, {
        **equivalence,
        "training_config_path": str(training_config_path),
        "training_config_sha256": training_sha256,
        "runtime_config_sha256": file_digest(runtime_config_path),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    p.add_argument(
        "--training-config",
        type=Path,
        help="Exact fit configuration; defaults to candidate's config.toml, otherwise --config",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    candidate = json.loads(a.candidate.read_text(encoding="utf-8"))
    config, config_equivalence = _configuration_binding(
        candidate,
        candidate_path=a.candidate,
        runtime_config_path=a.config,
        training_config_path=a.training_config,
    )
    checkpoint = a.candidate.parent / candidate["checkpoint"]["path"]
    if file_digest(checkpoint) != candidate["checkpoint"]["sha256"]:
        raise ValueError("Candidate checkpoint hash mismatch")
    for name, digest in candidate["source_code_sha256"].items():
        if file_digest(Path(name)) != digest:
            raise ValueError("Training source code changed since fit")
    for item in candidate["manifests"]:
        if file_digest(Path(item["path"])) != item["sha256"]:
            raise ValueError("Dataset manifest changed since fit")
    train, val = load_training_episodes(
        [Path(x["path"]) for x in candidate["manifests"] if x["split"] == "train"],
        [Path(x["path"]) for x in candidate["manifests"] if x["split"] == "validation"],
        config_path=Path(config_equivalence["training_config_path"]),
    )
    physics_path = Path(candidate["physical_qualification"]["path"])
    if file_digest(physics_path) != candidate["physical_qualification"]["sha256"]:
        raise ValueError("Physics summary changed")
    _validate_physics_summary((*train, *val), physics_path)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/unit/test_rtsnet.py",
            "tests/unit/test_rtsnet_training.py",
            "tests/unit/test_rtsnet_history.py",
            "tests/unit/test_rtsnet_training_batch.py",
            "tests/unit/test_checkpoint_config_equivalence.py",
            "-q",
        ],
        capture_output=True,
        text=True,
    )
    testlog = a.output.with_suffix(".fidelity.txt")
    testlog.write_text(result.stdout + result.stderr, encoding="utf-8")
    torch.set_num_threads(1)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not all(torch.isfinite(v).all() for v in payload["state_dict"].values()):
        raise ValueError("Nonfinite checkpoint")
    model = RTSNet1()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    validation = _evaluate(
        model,
        val,
        config["estimation"],
        lag_seconds=config["history"]["lag_seconds"],
        max_samples=config["history"]["max_samples"],
        device="cpu",
    )
    estimator = ObjectStateEstimator(config["estimation"])
    wrapper = RTSNetHistoryAdapter(
        BoundedRTSNetSmoother(
            model,
            lag_seconds=config["history"]["lag_seconds"],
            max_samples=config["history"]["max_samples"],
        ),
        config=config,
        checkpoint_sha256=file_digest(checkpoint),
        deadline_s=config["controller"]["deadline_seconds"],
    )
    latencies = []
    statuses = []
    for i, observation in enumerate(val[0].object_episode.observations[:200]):
        raw = estimator.update(observation).raw
        wrapper.update(raw)
        latencies.append(wrapper.metadata["elapsed_s"])
        statuses.append(wrapper.metadata["status"])
    rmse = validation["historical_position_rmse_m"]
    p95 = float(np.percentile(latencies, 95))
    fraction = sum(s == "rtsnet" for s in statuses) / len(statuses)
    checks = {
        "fidelity": "PASS" if result.returncode == 0 else "FAIL",
        "provenance": "PASS",
        "validation": "PASS"
        if math.isfinite(rmse) and rmse <= config["history"]["association_distance_m"]
        else "FAIL",
        "runtime_latency": "PASS"
        if p95 <= config["controller"]["deadline_seconds"]
        and fraction
        >= 1 - config["straight_qualification"]["maximum_fallback_fraction"]
        else "FAIL",
    }
    receipt = {
        "status": "PASS" if all(v == "PASS" for v in checks.values()) else "FAIL",
        "scope": "development checkpoint qualification; not final heldout performance",
        "checks": checks,
        "checkpoint_sha256": file_digest(checkpoint),
        "config_sha256": config_equivalence["training_config_sha256"],
        "runtime_config_sha256": config_equivalence["runtime_config_sha256"],
        "training_config_path": config_equivalence["training_config_path"],
        "training_config_sha256": config_equivalence["training_config_sha256"],
        "configuration_equivalence": config_equivalence,
        "model_source_sha256": file_digest(
            Path("src/leader_following/models/rtsnet.py")
        ),
        "training_receipt_sha256": file_digest(a.candidate),
        "fidelity_log_sha256": file_digest(testlog),
        "validation": validation,
        "validation_maximum_rmse_m": config["history"]["association_distance_m"],
        "runtime_probe": {
            "samples": len(latencies),
            "device": "cpu",
            "torch_threads": 1,
            "latency_p95_s": p95,
            "latency_max_s": max(latencies),
            "neural_fraction": fraction,
            "source_status_counts": {s: statuses.count(s) for s in set(statuses)},
        },
        "final_test_read": False,
    }
    a.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return int(receipt["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
