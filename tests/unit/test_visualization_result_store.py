from datetime import UTC, datetime
import json

import pytest

from leader_following.visualization import result_store


def test_immutable_job_and_catalog(tmp_path):
    source = tmp_path / "archive" / "curve"
    source.mkdir(parents=True)
    root = tmp_path / "results"
    instant = datetime(2026, 12, 4, 12, 30, tzinfo=UTC)
    spec = {
        "theme": {"family": "solar", "appearance": "light"},
        "profile": "presentation",
    }
    ids = []
    for _ in range(2):
        with result_store.create_job(root, "curve", source, spec, now=instant) as job:
            (job.staging / "metadata" / "output.json").write_text("{}")
            path = job.complete(
                {"source": {"group": "curve"}, "artifacts": ["metadata/output.json"]},
                spec,
            )
        ids.append(path.parent.parent.name)
    assert ids[0] != ids[1]
    index = json.loads((root / "visualization" / "curve" / "catalog.json").read_text())
    assert len(index["jobs"]) == 2
    assert index["latest"] == ids[-1]
    assert (root / "visualization" / "curve" / ids[0] / "README.md").is_file()
    assert source.is_dir()


def test_failed_job_has_receipt_and_leaves_no_success(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "results"
    with pytest.raises(RuntimeError, match="encoder failed"):
        with result_store.create_job(root, "curve", source, {}) as job:
            (job.staging / "videos" / "video.partial.mp4").write_text("unfinished")
            raise RuntimeError("encoder failed")
    group = root / "visualization" / "curve"
    assert list(group.glob("*.failed.json"))
    assert not list(group.glob("*/metadata/artifact-manifest.json"))
    assert not list(group.glob(".partial-*"))


@pytest.mark.parametrize("group", ["..", "../escape", "X:/outside", "a/b"])
def test_rejects_unconfined_job_group(tmp_path, group):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError):
        with result_store.create_job(tmp_path / "results", group, source, {}):
            pytest.fail("unsafe job was created")


def test_rejects_output_intersecting_source_before_creating_directory(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        with result_store.create_job(source, "curve", source, {}):
            pytest.fail("source job was created")
    assert list(source.iterdir()) == []
