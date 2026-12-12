"""Guardrail test verifying Python module, script, and test paths in docs exist."""

from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_REF_RE = re.compile(r"(?<![A-Za-z0-9_./\\-])([A-Za-z0-9_./\\-]+\.py)\b")
URL_RE = re.compile(r"https?://\S+")
PLACEHOLDER_NAMES = {"your_figure.py"}


def _index_python_files(root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for folder in ("src", "scripts", "tests", ".agents"):
        base = root / folder
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            index.setdefault(path.name, []).append(path)
    return index


def _extract_py_references(text: str) -> list[tuple[int, str]]:
    refs: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        cleaned = URL_RE.sub(" ", line)
        for match in PY_REF_RE.finditer(cleaned):
            token = match.group(1).replace("\\", "/").lstrip("./")
            if not token or "*" in token or token in PLACEHOLDER_NAMES:
                continue
            refs.append((lineno, token))
    return refs


def find_missing_py_references(
    root: Path, documents: list[Path]
) -> list[tuple[str, int, str]]:
    """Return (relative_doc_path, line, target) for missing .py references."""
    by_name = _index_python_files(root)
    missing: list[tuple[str, int, str]] = []
    for doc in documents:
        rel_doc = doc.relative_to(root).as_posix()
        text = doc.read_text(encoding="utf-8-sig")
        for lineno, token in _extract_py_references(text):
            if "/" in token:
                candidates = [root / token, doc.parent / token]
                if not token.startswith(("src/", "scripts/", "tests/", ".agents/")):
                    candidates.append(root / "src/leader_following" / token)
                exists = any(c.is_file() for c in candidates)
            else:
                exists = (doc.parent / token).is_file() or bool(by_name.get(token))
            if not exists:
                missing.append((rel_doc, lineno, token))
    return missing


def test_egm_and_skill_python_references_exist():
    documents = sorted(
        list((REPO_ROOT / "src/leader_following").rglob("EGM.md"))
        + list((REPO_ROOT / ".agents/skills").glob("*/SKILL.md"))
    )
    assert documents, "Expected EGM.md and SKILL.md documents to scan"
    missing = find_missing_py_references(REPO_ROOT, documents)
    assert not missing, f"Stale Python path references found: {missing}"


def test_find_missing_py_references_catches_stale_paths(tmp_path):
    (tmp_path / "src/leader_following").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "tests/unit").mkdir(parents=True)
    (tmp_path / "src/leader_following/valid_mod.py").write_text("pass\n")
    (tmp_path / "scripts/run.py").write_text("pass\n")
    (tmp_path / "tests/unit/test_ok.py").write_text("pass\n")
    doc = tmp_path / "src/leader_following/EGM.md"
    doc.write_text(
        "`valid_mod.py`\n`scripts/run.py`\n`tests/unit/test_ok.py`\n"
        "`missing_mod.py`\n`tests/unit/test_deleted.py`\n"
    )
    missing = find_missing_py_references(tmp_path, [doc])
    assert missing == [
        ("src/leader_following/EGM.md", 4, "missing_mod.py"),
        ("src/leader_following/EGM.md", 5, "tests/unit/test_deleted.py"),
    ]
