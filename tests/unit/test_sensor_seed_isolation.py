import pytest

from scripts.diagnostics import audit_sensor_seed_isolation as audit_tool
from scripts.diagnostics.audit_sensor_seed_isolation import (
    allocate_seed_block,
    seed_overlap,
)


def test_cross_split_rng_reuse_is_detected_despite_distinct_physical_sources():
    rows = [
        {"split": "train", "seed": 42, "source": "train-physical"},
        {"split": "validation", "seed": 42, "source": "unseen-physical"},
        {"split": "validation", "seed": 43, "source": "unseen-physical"},
    ]
    assert seed_overlap(rows) == [42]
    assert seed_overlap([*rows[:1], dict(rows[1], seed=44)]) == []


def test_hashed_blocks_are_deterministic_disjoint_and_do_not_mutate_forbidden():
    forbidden = {1, 2, 3}
    first = allocate_seed_block("source-a", 3, forbidden)
    assert first == allocate_seed_block("source-a", 3, forbidden)
    assert not set(first) & forbidden
    second = allocate_seed_block("source-b", 3, forbidden | set(first))
    assert not set(first) & set(second)
    collision = allocate_seed_block("source-a", 3, forbidden | set(first))
    assert not set(first) & set(collision)
    assert forbidden == {1, 2, 3}
    with pytest.raises(ValueError):
        allocate_seed_block("source-a", 0, forbidden)


def test_generated_relative_physical_reference_can_be_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_tool, "ROOT", tmp_path)
    manifest = tmp_path / "variants" / "seed1" / "manifest.json"
    physical = tmp_path / "raw" / "manifest.json"
    metadata = {
        "physical_source_manifest": "../../raw/manifest.json",
        "physical_source_manifest_path_base": "manifest directory",
    }
    assert audit_tool.resolve_physical_source(metadata, manifest) == physical
    assert (
        audit_tool.resolve_physical_source(
            {"physical_source_manifest": str(physical)}, manifest
        )
        == physical
    )
    metadata["physical_source_manifest"] = "../../../outside.json"
    with pytest.raises(ValueError):
        audit_tool.resolve_physical_source(metadata, manifest)


def test_regeneration_rejects_changed_physical_source_labels_or_profile():
    from copy import deepcopy

    original = {
        "source_trajectory_sha256": "source-a",
        "source_sha256": {"geometry": "geom", "ego_telemetry": "ego"},
        "rows": 3,
        "sensor_profile": {"fov_degrees": 90},
        "files": {"labels": {"sha256": "labels"}},
    }
    audit_tool.validate_regenerated_metadata(original, deepcopy(original))
    for key, value in (
        ("source_trajectory_sha256", "source-b"),
        ("source_sha256", {"geometry": "other"}),
        ("sensor_profile", {"fov_degrees": 38}),
        ("files", {"labels": {"sha256": "other"}}),
    ):
        changed = dict(original, **{key: value})
        with pytest.raises(ValueError, match="Regenerated"):
            audit_tool.validate_regenerated_metadata(original, changed)


def test_payload_tracking_includes_bytes_and_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_tool, "ROOT", tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    payload = tmp_path / "observations.jsonl.gz"
    payload.write_bytes(b"before")
    identities = {}
    audit_tool.track_payloads(path, {"files": {"observations": {}}}, identities)
    assert str(payload) in identities
    payload.write_bytes(b"after")
    with pytest.raises(ValueError, match="input changed"):
        audit_tool.verify_unchanged(identities)


def test_payload_tracking_rejects_payload_that_already_differs_from_manifest(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(audit_tool, "ROOT", tmp_path)
    (tmp_path / "physics.jsonl.gz").write_bytes(b"changed physics")
    with pytest.raises(ValueError, match="Payload hash"):
        audit_tool.track_payloads(
            tmp_path / "manifest.json",
            {"files": {"physics.jsonl.gz": {"sha256": "0" * 64}}},
            {},
        )
