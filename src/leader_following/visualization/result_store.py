"""Publish immutable visualization jobs and index local experiment results."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Iterator


MANIFEST_FILE = "artifact-manifest.json"
CATEGORIES = ("videos", "figures", "keyframes", "metadata")
RESULT_CATEGORIES = {
    "archives": (
        "carla-lincoln-clear-noon-2026-12-03",
        "current-oracle",
        "development-repeats",
        "observer-qualified",
        "progressive-qualification",
        "sensor-migration",
    ),
    "numeric-and-qualification": (
        "final-verification",
        "history-migration",
        "multimap",
        "path-metric-correction",
        "physics-qualification",
        "straight-qualification",
    ),
    "training": ("rtsnet",),
    "new-runs-and-training": ("runs", "training"),
    "offline-diagnostics": ("refinement-transfer", "odometry-reference-diagnostic"),
    "workspace-management": ("workspace-management",),
    "paper": ("paper",),
    "historical-evidence": ("legacy-evidence",),
    "local-cache": ("carla-cache", "uv-cache"),
}
_GROUP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_JOB_ID = re.compile(r"(\d{8}T\d{12}Z)-[a-z-]+-[a-z]+-[0-9a-f]{12}(?:-(\d+))?")
_WINDOWS_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", re.I)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_sha256(value: object) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: object) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def confined_path(root: Path, relative: str) -> Path:
    """Resolve an indexed file and reject traversal and symlink/junction escapes."""
    if not isinstance(relative, str):
        raise ValueError(f"Invalid relative path {relative!r}")
    parts = relative.split("/")
    if any(not p or p in {".", ".."} or ":" in p or "\\" in p for p in parts):
        raise ValueError(f"Unsafe relative path {relative!r}")
    location = root.resolve()
    for part in parts:
        location /= part
        if location.is_symlink() or location.is_junction():
            raise ValueError(f"Output/source link is unsafe: {location}")
    if not location.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its root: {relative!r}")
    return location


def validate_destination(root: Path, group: str, source: Path) -> Path:
    if (
        not _GROUP_NAME.fullmatch(group)
        or _WINDOWS_DEVICE.fullmatch(group)
        or group.endswith(".")
    ):
        raise ValueError(f"Unsafe group name {group!r}")
    if root.is_symlink() or root.is_junction():
        raise ValueError(f"Output root must not be a link: {root}")
    root = root.resolve()
    if root.exists() and not root.is_dir():
        raise ValueError(f"Output root is not a directory: {root}")
    destination = confined_path(root, f"visualization/{group}")
    archive = source.resolve()
    if (
        root.is_relative_to(archive)
        or destination.is_relative_to(archive)
        or archive.is_relative_to(destination)
    ):
        raise ValueError(
            f"Output and source archive overlap: {destination} and {archive}"
        )
    for directory in (destination.parent, destination):
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"Managed output path is not a directory: {directory}")
    return destination


@contextmanager
def _publication_lock(root: Path) -> Iterator[None]:
    path = confined_path(root, ".visualization.lock")
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            deadline = time.monotonic() + 20
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Timed out waiting to publish the visualization catalog"
                        )
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield  # Closing the descriptor releases the OS lock, including after interruption.


def refresh_catalog(root: Path) -> None:
    """Index completed jobs and inventory existing result categories in place."""
    root = root.resolve()
    visualization = confined_path(root, "visualization")
    visualization.mkdir(parents=True, exist_ok=True)
    with _publication_lock(root):
        _refresh_catalog(root, visualization)


def _refresh_catalog(root: Path, visualization: Path) -> None:
    groups = []
    for group in sorted(visualization.iterdir()):
        if not group.is_dir() or group.is_symlink() or group.is_junction():
            continue
        jobs = []
        for directory in group.iterdir():
            identity = _JOB_ID.fullmatch(directory.name)
            if (
                not identity
                or not directory.is_dir()
                or directory.is_symlink()
                or directory.is_junction()
            ):
                continue
            try:
                manifest = confined_path(directory, f"metadata/{MANIFEST_FILE}")
                data = json.loads(manifest.read_text(encoding="utf-8"))
                spec = data["spec"]
                if data["status"] != "complete":
                    continue
            except (OSError, ValueError, TypeError, KeyError):
                continue
            jobs.append(
                (
                    (identity[1], int(identity[2] or 0)),
                    {
                        "id": directory.name,
                        "manifest": manifest.relative_to(group).as_posix(),
                        "readme": f"{directory.name}/README.md",
                        "command": spec.get("command"),
                        "theme": spec.get("theme", {}).get("family"),
                        "profile": spec.get("profile"),
                        "methods": spec.get("methods", []),
                    },
                )
            )
        if not jobs:
            continue
        records = [row for _, row in sorted(jobs, key=lambda item: item[0])]
        latest = records[-1]
        _write_json(
            confined_path(group, "catalog.json"),
            {
                "schema_version": 1,
                "group": group.name,
                "latest": latest["id"],
                "jobs": records,
            },
        )
        _write_json(confined_path(group, "latest.json"), latest)
        groups.append(
            {
                "group": group.name,
                "catalog": f"{group.name}/catalog.json",
                "latest": f"{group.name}/latest.json",
            }
        )

    previous_exports = _historical_exports(root)
    _write_json(
        confined_path(visualization, "catalog.json"),
        {"schema_version": 1, "groups": groups, "prior_exports": previous_exports},
    )
    categories = {
        name: [path for path in paths if (root / path).is_dir()]
        for name, paths in RESULT_CATEGORIES.items()
    }
    assigned = {path for paths in RESULT_CATEGORIES.values() for path in paths}
    uncategorized = sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and path.name not in assigned | {"visualization"}
    )
    _write_json(
        confined_path(root, "catalog.json"),
        {
            "schema_version": 1,
            "visualization": "visualization/catalog.json",
            "categories": categories,
            "uncategorized": uncategorized,
        },
    )
    _catalog_readmes(
        root, visualization, groups, categories, uncategorized, previous_exports
    )


def _catalog_readmes(
    root, visualization, groups, categories, uncategorized, previous_exports
):
    lines = [
        "# Results index",
        "[Visualization entry point](visualization/README.md) · [Catalog](catalog.json)",
        "## Source and supporting evidence",
    ]
    table = ["| Category | Existing paths |", "|---|---|"]
    for name, paths in categories.items():
        table.append(f"| {name} | " + ", ".join(f"[{p}]({p}/)" for p in paths) + " |")
    lines.append("\n".join(table))
    if uncategorized:
        lines.extend(
            [
                "## Unclassified existing directories",
                *[f"- [{p}]({p}/)" for p in uncategorized],
            ]
        )
    lines.append(
        "Raw archives, calibration/model evidence and historical paths were not moved or rewritten. New visualization jobs are versioned and indexed separately."
    )
    confined_path(root, "README.md").write_text(
        "\n\n".join(lines) + "\n", encoding="utf-8"
    )
    overview = [
        "# Visualization outputs",
        "[Back to results](../README.md) · [Catalog](catalog.json)",
        "Each completed job has videos/, figures/, keyframes/, metadata/ and a README. No earlier job is overwritten.",
        "## Completed groups",
    ]
    for entry in groups:
        overview.append(
            f"- [{entry['group']}]({entry['group']}/README.md) · [latest]({entry['latest']})"
        )
        directory = confined_path(visualization, entry["group"])
        catalog = json.loads((directory / "catalog.json").read_text(encoding="utf-8"))
        confined_path(directory, "README.md").write_text(
            f"# {entry['group']} visualization\n\n[All groups](../README.md)\n\n"
            + f"Latest completed job: [{catalog['latest']}]({catalog['latest']}/README.md)\n\n"
            + "\n".join(
                f"- [{job['id']}]({job['readme']})" for job in reversed(catalog["jobs"])
            )
            + "\n",
            encoding="utf-8",
        )
    if previous_exports:
        overview.append("## Prior exports retained in place")
        overview.extend(
            f"- [{entry['path']}]({entry['path']}/) · [manifest]({entry['manifest']})"
            for entry in previous_exports
        )
    confined_path(visualization, "README.md").write_text(
        "\n\n".join(overview) + "\n", encoding="utf-8"
    )


def _historical_exports(root: Path) -> list[dict[str, str]]:
    entries = []
    for parent, dirs, files in os.walk(root):
        dirs[:] = [
            n
            for n in dirs
            if n
            not in {"visualization", "third_person", "temp", "carla-cache", "uv-cache"}
            and not n.startswith(".")
            and not (Path(parent) / n).is_symlink()
            and not (Path(parent) / n).is_junction()
        ]
        if MANIFEST_FILE in files:
            relative = Path(parent).relative_to(root).as_posix()
            entries.append(
                {
                    "path": f"../{relative}",
                    "manifest": f"../{relative}/{MANIFEST_FILE}",
                    "format": "prior-export-retained",
                }
            )
    return entries


@dataclass
class ResultJob:
    root: Path
    group: Path
    staging: Path
    identity: str
    committed: bool = False

    def complete(self, manifest: dict[str, Any], spec: dict[str, Any]) -> Path:
        if self.committed:
            raise RuntimeError("Visualization job was already published")
        hashes = {}
        for relative in manifest["artifacts"]:
            item = confined_path(self.staging, relative)
            if relative.split("/")[0] not in CATEGORIES or not item.is_file():
                raise ValueError(f"Unrecognized generated artifact: {relative}")
            hashes[relative] = file_sha256(item)
        manifest = {
            **manifest,
            "status": "complete",
            "schema_version": 1,
            "spec": spec,
            "spec_sha256": json_sha256(spec),
            "artifacts_sha256": hashes,
        }
        _write_json(self.staging / "metadata" / MANIFEST_FILE, manifest)
        self._write_readme(manifest)
        with _publication_lock(self.root):
            destination = self.group / self.identity
            suffix = 1
            while (
                destination.exists()
                or destination.is_symlink()
                or destination.is_junction()
            ):
                destination = self.group / f"{self.identity}-{suffix:02d}"
                suffix += 1
            self.staging.rename(destination)
            self.committed = True
            _refresh_catalog(self.root, self.group.parent)
        return destination / "metadata" / MANIFEST_FILE

    def _write_readme(self, manifest: dict[str, Any]) -> None:
        spec = manifest["spec"]
        theme = spec.get("theme", {})
        source = manifest["source"]
        files = [f"- [{item}]({item})" for item in manifest["artifacts"]]
        warnings = [f"- {item}" for item in spec.get("warnings", [])]
        sections = [
            f"# {source['group']} visualization",
            f"Source archive — {source.get('group_dir', source['group'])}",
            f"Methods — {', '.join(spec.get('methods', []))}",
            f"Profile — {spec.get('profile', '')}",
            f"Theme — {theme.get('family', '')} {theme.get('appearance', '')}",
            f"[Artifact manifest](metadata/{MANIFEST_FILE})",
            "## Artifacts\n\n" + "\n".join(files),
        ]
        if warnings:
            sections.append("## Recorded limitations\n\n" + "\n".join(warnings))
        (self.staging / "README.md").write_text(
            "\n\n".join(sections) + "\n", encoding="utf-8"
        )


@contextmanager
def create_job(
    root: Path,
    group: str,
    source: Path,
    spec: dict[str, Any],
    *,
    now: datetime | None = None,
) -> Iterator[ResultJob]:
    destination = validate_destination(root, group, source)
    destination.mkdir(parents=True, exist_ok=True)
    start = now or datetime.now(UTC)
    date = start.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    theme = spec.get("theme", {})
    preset = f"{theme.get('family', 'solar')}-{theme.get('appearance', 'light')}"
    identity = f"{date}-{preset}-{spec.get('profile', 'presentation')}-{json_sha256(spec)[:12]}"
    if not _JOB_ID.fullmatch(identity):
        raise ValueError("Theme or profile is invalid for the generated job path")
    staging = Path(tempfile.mkdtemp(prefix=".partial-", dir=destination))
    job = ResultJob(root.resolve(), destination, staging, identity)
    try:
        for category in CATEGORIES:
            (staging / category).mkdir()
        yield job
        if not job.committed:
            raise RuntimeError("Visualization job ended before publishing its manifest")
    except BaseException as error:
        if not job.committed:
            receipt = (
                destination
                / f"{job.identity}-{staging.name.removeprefix('.partial-')}.failed.json"
            )
            _write_json(
                receipt,
                {
                    "status": "cancelled"
                    if isinstance(error, KeyboardInterrupt)
                    else "failed",
                    "started_at_utc": start.isoformat(),
                    "source": str(source.resolve()),
                    "error": str(error) or type(error).__name__,
                },
            )
        raise
    finally:
        if not job.committed:
            if (
                staging.resolve().parent != destination.resolve()
                or not staging.name.startswith(".partial-")
            ):
                raise RuntimeError(
                    "Refusing cleanup outside this owned staging directory"
                )
            shutil.rmtree(staging)
