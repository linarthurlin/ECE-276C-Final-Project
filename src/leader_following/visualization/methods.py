"""Display identities for the object-sensor study and historical archives."""

METHOD_LABELS = {
    "baseline": "Method A",
    "classical_rts": "Method B",
    "rtsnet_history": "Method C",
    "rtsnet_ltv_mpc": "Method D",
    "proposed_method": "Proposed Method",
}
ROUND3_METHOD_LABELS = dict(METHOD_LABELS)
ROUND5_METHOD_LABELS = {
    "baseline": "Method A",
    "classical_rts": "Method B",
    "rtsnet_history": "Method C",
    "raw_ltv_mpc": "Method D",
    "classical_rts_ltv_mpc": "Method E",
    "rtsnet_ltv_mpc": "Method F",
    "proposed_method": "Proposed Method",
}
ROUND2_METHOD_LABELS = {
    "baseline": "Method A",
    "classical_rts": "Classical RTS",
    "rtsnet_history": "Method B",
    "proposed_method": "Proposed Method",
}
METHODS = ("baseline", "rtsnet_history")
ROUND3_METHODS = ("baseline", "classical_rts", "rtsnet_history", "rtsnet_ltv_mpc")
ROUND5_METHODS = (
    "baseline",
    "classical_rts",
    "rtsnet_history",
    "raw_ltv_mpc",
    "classical_rts_ltv_mpc",
    "rtsnet_ltv_mpc",
)
ALL_METHODS = (
    "baseline",
    "classical_rts",
    "rtsnet_history",
    "raw_ltv_mpc",
    "classical_rts_ltv_mpc",
    "rtsnet_ltv_mpc",
    "proposed_method",
)


def is_round5_group(group_dir) -> bool:
    """Detect Round 5 six-method context from D/E archives or experiment_round >= 5."""
    import json
    from pathlib import Path
    import tomllib

    root = Path(group_dir)
    if any((root / m / "snapshots.jsonl").is_file() for m in ("raw_ltv_mpc", "classical_rts_ltv_mpc")):
        return True
    for m in ALL_METHODS:
        manifest_path = root / m / "manifest.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(data.get("experiment_round"), int) and data["experiment_round"] >= 5:
                    return True
                official = data.get("official_methods", ())
                if "raw_ltv_mpc" in official or "classical_rts_ltv_mpc" in official:
                    return True
            except (OSError, ValueError):
                pass
        config_path = root / m / "config.toml"
        if config_path.is_file():
            try:
                config = tomllib.loads(config_path.read_text(encoding="utf-8"))
                official = config.get("research", {}).get("official_methods", ())
                if "raw_ltv_mpc" in official or "classical_rts_ltv_mpc" in official:
                    return True
            except (OSError, ValueError):
                pass
    return False


def is_round3_group(group_dir) -> bool:
    """Use recorded round metadata or the new Method D, never a legacy diagnostic."""
    import json
    from pathlib import Path
    import tomllib

    root = Path(group_dir)
    if (root / "rtsnet_ltv_mpc" / "snapshots.jsonl").is_file():
        return True
    for m in ALL_METHODS:
        manifest_path = root / m / "manifest.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(data.get("experiment_round"), int) and data["experiment_round"] >= 3:
                    return True
                if "rtsnet_ltv_mpc" in data.get("official_methods", ()):
                    return True
            except (OSError, ValueError):
                pass
        config_path = root / m / "config.toml"
        if config_path.is_file():
            try:
                config = tomllib.loads(config_path.read_text(encoding="utf-8"))
                if "rtsnet_ltv_mpc" in config.get("research", {}).get("official_methods", ()):
                    return True
            except (OSError, ValueError):
                pass
    return False


def method_label_for_manifest(
    method: str,
    manifest: dict | None = None,
    *,
    round3: bool = False,
    label_scheme: str = "auto",
) -> str:
    """Resolve display label preserving Round < 3 Method B and Round 3/4 Method D."""
    if label_scheme == "round2":
        return ROUND2_METHOD_LABELS.get(method, method)
    if label_scheme == "round3":
        return ROUND3_METHOD_LABELS.get(method, method)
    if label_scheme == "round5":
        return ROUND5_METHOD_LABELS.get(method, method)
    if label_scheme != "auto":
        raise ValueError(f"Unsupported label scheme: {label_scheme!r}")

    if method in ("raw_ltv_mpc", "classical_rts_ltv_mpc"):
        return ROUND5_METHOD_LABELS[method]
    exp_round = manifest.get("experiment_round") if isinstance(manifest, dict) else None
    official = manifest.get("official_methods", ()) if isinstance(manifest, dict) else ()
    if (
        "raw_ltv_mpc" in official
        or "classical_rts_ltv_mpc" in official
        or (isinstance(exp_round, int) and exp_round >= 5)
    ):
        return ROUND5_METHOD_LABELS.get(method, method)
    if type(exp_round) is int and exp_round < 3:
        return ROUND2_METHOD_LABELS.get(method, method)
    if round3 or (isinstance(exp_round, int) and exp_round >= 3):
        return ROUND3_METHOD_LABELS.get(method, method)
    return ROUND2_METHOD_LABELS.get(method, ROUND3_METHOD_LABELS.get(method, method))
