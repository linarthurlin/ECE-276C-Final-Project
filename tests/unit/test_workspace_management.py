import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


TOOL = Path(__file__).resolve().parents[2] / "scripts/maintenance/workspace.py"


def invoke(root, *arguments):
    return subprocess.run(
        [sys.executable, str(TOOL), *arguments, "--root", str(root)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def layout(root, exceptions=()):
    path = root / "configs/workspace-layout.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(
            {"schema_version": 1, "roles": [], "reference_exceptions": list(exceptions)}
        )
    )


def test_audit_fails_for_missing_link_and_does_not_write(tmp_path):
    layout(tmp_path)
    (tmp_path / "README.md").write_text("[missing](docs/missing.md)\n")
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    result = invoke(tmp_path, "audit")
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["errors"][0]["target"] == "docs/missing.md"
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before


def test_links_spaces_reference_definitions_and_root_code_paths(tmp_path):
    layout(tmp_path)
    docs = tmp_path / "docs/designs"
    docs.mkdir(parents=True)
    (docs / "a.md").write_text(
        "[space](<two%20words.md#heading>)\n[ref][r]\n[r]: two%20words.md\n"
        "`scripts/run.py`\n```powershell\npython scripts/run.py\n```\n"
        "[web](https://example.com/no.md)\n"
    )
    (docs / "two words.md").write_text("# Heading\n")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/run.py").write_text("pass\n")
    result = invoke(tmp_path, "audit")
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["reference_count"] >= 3
    assert not report["errors"]


def test_declared_output_is_reported_but_missing_source_still_fails(tmp_path):
    (tmp_path / "README.md").write_text("`results/example-run`\n`scripts/absent.py`\n")
    layout(
        tmp_path,
        [
            {
                "document": "README.md",
                "target": "results/example-run",
                "kind": "example-output",
                "reason": "Created by the documented example command.",
            }
        ],
    )
    result = invoke(tmp_path, "audit")
    report = json.loads(result.stdout)
    assert result.returncode == 1
    assert [e["target"] for e in report["errors"]] == ["scripts/absent.py"]
    assert any(r["status"] == "example-output" for r in report["references"])


def test_template_is_visible_and_not_claimed_as_existing(tmp_path):
    layout(tmp_path)
    (tmp_path / "README.md").write_text(
        "`results/runs/<study>/<run-id>/metrics.json`\n"
    )
    result = invoke(tmp_path, "audit")
    report = json.loads(result.stdout)
    assert result.returncode == 0
    assert report["references"][0]["status"] == "template"


def test_absolute_inline_path_with_spaces_is_checked(tmp_path):
    layout(tmp_path)
    file = tmp_path / "two words.json"
    file.write_text("{}")
    (tmp_path / "README.md").write_text(
        f"`{file.as_posix()}`\n`{(tmp_path / 'absent.json').as_posix()}`\n"
    )
    result = invoke(tmp_path, "audit")
    assert result.returncode == 1, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert [r["status"] for r in report["references"]] == ["exists", "missing"]


@pytest.mark.parametrize("prefix", ["./scripts/", ".\\scripts\\"])
def test_audit_checks_dot_relative_command_paths(tmp_path, prefix):
    layout(tmp_path)
    (tmp_path / "README.md").write_text(
        f"```powershell\npython {prefix}absent.py\n```\n"
    )
    result = invoke(tmp_path, "audit")
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["errors"][0]["resolved"] == "scripts/absent.py"


def test_audit_checks_quoted_absolute_command_paths(tmp_path):
    layout(tmp_path)
    absent = (tmp_path / "scripts/two words.py").as_posix()
    (tmp_path / "README.md").write_text(f'```powershell\npython "{absent}"\n```\n')
    result = invoke(tmp_path, "audit")
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["errors"][0]["resolved"] == "scripts/two words.py"


@pytest.mark.parametrize("command", ["audit", "index"])
def test_wrong_root_is_rejected_without_writes(tmp_path, command):
    result = invoke(tmp_path, command)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "workspace-layout.json" in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_audit_scans_project_runtime_skill_commands(tmp_path):
    layout(tmp_path)
    skill = tmp_path / ".agents/skills/carla-experiment/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("python scripts/absent.py\n")
    result = invoke(tmp_path, "audit")
    assert result.returncode == 1, result.stdout + result.stderr
    assert (
        json.loads(result.stdout)["errors"][0]["document"]
        == ".agents/skills/carla-experiment/SKILL.md"
    )


def test_output_exception_cannot_traverse_to_source(tmp_path):
    (tmp_path / "README.md").write_text("`results/../scripts/absent.py`\n")
    layout(
        tmp_path,
        [
            {
                "document": "README.md",
                "target": "results/../scripts/absent.py",
                "kind": "example-output",
                "reason": "Invalid traversal.",
            }
        ],
    )
    result = invoke(tmp_path, "audit")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "output exception" in result.stderr.lower()


def test_root_parent_junction_is_rejected_before_resolve(tmp_path, monkeypatch):
    tool = runpy.run_path(str(TOOL))
    monkeypatch.setattr(Path, "is_junction", lambda path: path == tmp_path.parent)
    assert "validate_root" in tool
    with pytest.raises(ValueError, match="root crosses a link"):
        tool["validate_root"](tmp_path)


def test_output_exception_cannot_hide_missing_program(tmp_path):
    (tmp_path / "README.md").write_text("`scripts/absent.py`\n")
    layout(
        tmp_path,
        [
            {
                "document": "README.md",
                "target": "scripts/absent.py",
                "kind": "planned-output",
                "reason": "Not implemented.",
            }
        ],
    )
    result = invoke(tmp_path, "audit")
    assert result.returncode == 2
    assert "output exception" in result.stderr.lower()


def test_inventory_reports_unknown_and_pinned_without_changing_evidence(tmp_path):
    layout(tmp_path)
    (tmp_path / "results/new-diagnostic").mkdir(parents=True)
    evidence = tmp_path / "results/new-diagnostic/evidence.json"
    evidence.write_text('{"status":"FAIL"}')
    result = invoke(tmp_path, "index")
    assert result.returncode == 0, result.stderr
    catalog_path = tmp_path / "results/workspace-management/catalog.json"
    first = catalog_path.read_bytes()
    catalog = json.loads(first)
    entry = next(
        row for row in catalog["entries"] if row["path"] == "results/new-diagnostic"
    )
    assert entry["role"] == "unclassified"
    assert entry["files"] == 1
    assert evidence.read_text() == '{"status":"FAIL"}'
    assert invoke(tmp_path, "index").returncode == 0
    assert catalog_path.read_bytes() == first


def test_inventory_does_not_follow_links_outside_workspace(tmp_path, monkeypatch):
    layout(tmp_path)
    (tmp_path / "data").mkdir()
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    (outside / "secret.txt").write_text("outside")
    link = tmp_path / "data/escape"
    link.mkdir()
    # The sandbox denies creating OS links (WinError 1314/5). Exercise the real
    # traversal boundary with the filesystem API reporting a junction instead.
    monkeypatch.setattr(Path, "is_junction", lambda path: path == link)
    tool = runpy.run_path(str(TOOL))
    rows = tool["inventory"](
        tmp_path.resolve(), tool["load_layout"](tmp_path.resolve())
    )
    assert not any(row["path"].startswith("data/escape") for row in rows)
    assert (outside / "secret.txt").read_text() == "outside"


def test_inventory_refuses_linked_output_parent(tmp_path, monkeypatch):
    layout(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "results"
    link.mkdir()
    monkeypatch.setattr(Path, "is_junction", lambda path: path == link)
    tool = runpy.run_path(str(TOOL))
    with pytest.raises(ValueError, match="Link traversal"):
        tool["write_index"](tmp_path.resolve(), tool["load_layout"](tmp_path.resolve()))
    assert list(outside.iterdir()) == []


def test_results_catalog_classifies_management_and_diagnostics(tmp_path):
    from leader_following.visualization.result_store import refresh_catalog

    for name in (
        "workspace-management",
        "refinement-transfer",
        "odometry-reference-diagnostic",
        "runs",
        "training",
    ):
        (tmp_path / name).mkdir()
    refresh_catalog(tmp_path)
    catalog = json.loads((tmp_path / "catalog.json").read_text())
    assert catalog["uncategorized"] == []
    assert "workspace-management" in catalog["categories"]["workspace-management"]


def test_telemetry_help_does_not_create_outputs_or_start_server(tmp_path):
    root = TOOL.parents[2]
    script = root / "scripts/diagnostics/diagnose_ego_telemetry.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(root / "src")),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert list(tmp_path.iterdir()) == []
