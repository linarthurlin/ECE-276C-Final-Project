import hashlib
import json

import pytest

from scripts.reference_reuse import build_reuse_manifest, verify_reuse_manifest


def put(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def archive(tmp_path):
    base = "results/old"
    config = put(
        tmp_path,
        f"{base}/inputs/benchmark.toml",
        "[execution]\nrpc_port=21000\ntraffic_manager_port=21010\n",
    )
    roster = put(tmp_path, f"{base}/scenarios.json", {"scenarios": []})
    source = put(tmp_path, "src/numeric.py", "numeric")
    visual = put(tmp_path, "src/leader_following/visualization/render.py", "visual")
    identity = {
        "src/numeric.py": source,
        "src/leader_following/visualization/render.py": visual,
    }
    version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    put(tmp_path, f"{base}/source-identity.json", identity)
    job = dict(
        scenario="straight", method="baseline", frames=2, mode="batch", sensor_seed=276
    )
    plan = dict(
        config="inputs/benchmark.toml",
        config_sha256=config,
        roster="scenarios.json",
        roster_sha256=roster,
        jobs=[job],
    )
    put(tmp_path, f"{base}/run-plan.json", plan)
    put(
        tmp_path,
        f"{base}/execution.json",
        dict(
            system_version=version,
            jobs=[
                dict(
                    job,
                    execution_status="completed",
                    exit_code=0,
                    scientific_acceptance="FAIL",
                )
            ],
        ),
    )
    for name in ("rtsnet.pt", "training-receipt.json", "identity.json"):
        put(tmp_path, f"{base}/reference-checkpoint/{name}", "reference")
    put(
        tmp_path,
        f"{base}/reference-checkpoint/config.toml",
        (tmp_path / base / "inputs/benchmark.toml").read_text(),
    )
    put(
        tmp_path,
        f"{base}/reference-checkpoint/checkpoint-validation.json",
        dict(
            status="PASS",
            config_sha256=config,
            checkpoint_sha256=hashlib.sha256(b"reference").hexdigest(),
        ),
    )
    episode = f"{base}/episodes/straight/baseline"
    manifest = dict(
        configuration_hash=config,
        method="baseline",
        scenario=None,
        system_version=version,
        profile="nominal",
        sensor_seed=276,
        scoring_frames=2,
        fixed_horizon_completed=True,
        outcome="horizon_reached",
        server=dict(
            exit_verified=True,
            ports_released={str(p): True for p in (21000, 21001, 21002, 21010)},
        ),
    )
    for name in ("snapshots", "observations", "labels"):
        manifest[f"{name}_sha256"] = put(tmp_path, f"{episode}/{name}.jsonl", "{}\n")
    put(tmp_path, f"{episode}/manifest.json", manifest)
    return tmp_path, tmp_path / base, plan


def test_reuses_complete_scenario_even_scientific_failure(archive):
    root, old, plan = archive
    binding = build_reuse_manifest(old, plan, root=root)
    assert "straight" in binding["scenarios"]
    verify_reuse_manifest(binding, root=root)


def test_reused_third_person_image_tampering_is_rejected(archive):
    root, old, plan = archive
    image = old / "episodes/straight/baseline/third_person/000001.jpg"
    image.parent.mkdir()
    image.write_bytes(b"original observer pixels")
    binding = build_reuse_manifest(old, plan, root=root)
    image.write_bytes(b"changed observer pixels")
    with pytest.raises(ValueError, match="identity changed"):
        verify_reuse_manifest(binding, root=root)


def test_changed_numeric_rejected(archive):
    root, old, plan = archive
    put(root, "src/numeric.py", "changed")
    with pytest.raises(ValueError, match="source"):
        build_reuse_manifest(old, plan, root=root)


def test_visual_change_recorded(archive):
    root, old, plan = archive
    name = "src/leader_following/visualization/render.py"
    put(root, name, "changed")
    binding = build_reuse_manifest(old, plan, root=root)
    assert binding["changed_observational_sources"][name]["old_sha256"]
    verify_reuse_manifest(binding, root=root)


def test_failed_job_not_inherited(archive):
    root, old, plan = archive
    execution = json.loads((old / "execution.json").read_text())
    execution["jobs"][0]["exit_code"] = 1
    put(root, "results/old/execution.json", execution)
    assert not build_reuse_manifest(old, plan, root=root)["scenarios"]


def test_tampered_archive_rejected(archive):
    root, old, plan = archive
    binding = build_reuse_manifest(old, plan, root=root)
    put(root, "results/old/episodes/straight/baseline/snapshots.jsonl", "tampered")
    with pytest.raises(ValueError, match="identity"):
        verify_reuse_manifest(binding, root=root)


@pytest.mark.parametrize("field", ["config_sha256", "scenarios"])
def test_mismatched_configuration_or_scenario_rejected(archive, field):
    root, old, plan = archive
    plan[field] = "changed" if field == "config_sha256" else [{"id": "other"}]
    with pytest.raises(ValueError):
        build_reuse_manifest(old, plan, root=root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("fixed_horizon_completed", False),
        ("scoring_frames", 1),
        ("outcome", "acquisition_failure"),
        ("system_version", "another"),
        ("configuration_hash", "different"),
        ("sensor_seed", 1),
        ("server", {"exit_verified": True, "ports_released": {"21000": True}}),
    ],
)
def test_incomplete_or_unbound_episode_rejected(archive, field, value):
    root, old, plan = archive
    name = "results/old/episodes/straight/baseline/manifest.json"
    manifest = json.loads((root / name).read_text())
    manifest[field] = value
    put(root, name, manifest)
    with pytest.raises(ValueError):
        build_reuse_manifest(old, plan, root=root)


def test_paths_cannot_escape_root(archive):
    root, old, plan = archive
    with pytest.raises(ValueError, match="escapes root"):
        build_reuse_manifest(old / "../../../outside", plan, root=root)


def test_archive_tampering_detected_during_build(archive):
    root, old, plan = archive
    put(root, "results/old/episodes/straight/baseline/labels.jsonl", "changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        build_reuse_manifest(old, plan, root=root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "FAIL"),
        ("config_sha256", "changed"),
        ("checkpoint_sha256", "changed"),
    ],
)
def test_reference_receipt_provenance_rejected(archive, field, value):
    root, old, plan = archive
    name = "results/old/reference-checkpoint/checkpoint-validation.json"
    receipt = json.loads((root / name).read_text())
    receipt[field] = value
    put(root, name, receipt)
    with pytest.raises(ValueError, match="checkpoint provenance"):
        build_reuse_manifest(old, plan, root=root)


def test_source_identity_system_version_rejected(archive):
    root, old, plan = archive
    name = "results/old/source-identity.json"
    identity = json.loads((root / name).read_text())
    identity["src/new.py"] = put(root, "src/new.py", "new")
    put(root, name, identity)
    with pytest.raises(ValueError, match="source identity/system version"):
        build_reuse_manifest(old, plan, root=root)
