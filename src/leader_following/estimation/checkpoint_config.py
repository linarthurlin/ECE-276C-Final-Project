"""Bind frozen RTSNet inputs while reporting unrelated runtime configuration changes."""

from copy import deepcopy
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[3]
_COUPLED_SECTIONS = (
    "sensor",
    "estimation",
    "history",
    "limits",
    "vehicle",
    "actuation",
    "controller",
    "spacing",
)
_PUBLICATION_FIELDS = ("min_seal_advance_m", "min_seal_knots")


def same_config_value(left, right):
    """Compare TOML values without Python's boolean/numeric coercion."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            same_config_value(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            same_config_value(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _changes(training, runtime, prefix=""):
    if same_config_value(training, runtime):
        return []
    if isinstance(training, dict) and isinstance(runtime, dict):
        changes = []
        for key in sorted(training.keys() | runtime.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if key not in training or key not in runtime:
                changes.append(
                    {
                        "path": path,
                        "training_value": training.get(key),
                        "runtime_value": runtime.get(key),
                        "training_present": key in training,
                        "runtime_present": key in runtime,
                    }
                )
            else:
                changes.extend(_changes(training[key], runtime[key], path))
        return changes
    return [{"path": prefix, "training_value": training, "runtime_value": runtime}]


def config_equivalence(training, runtime):
    """Require exact coupled inputs, preserving the one-way scoring freeze gate.

    Only newly introduced publication settings can be absent in an old fit.
    Existing publication settings remain locked. Relative calibration receipt
    paths use the repository root, as do their existing training consumers.
    """
    try:
        training_flag = training["experiment"]["scored_frozen"]
        runtime_flag = runtime["experiment"]["scored_frozen"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "experiment.scored_frozen must be an explicit boolean"
        ) from error
    if type(training_flag) is not bool or type(runtime_flag) is not bool:
        raise ValueError("experiment.scored_frozen must be an explicit boolean")
    if training_flag is True and runtime_flag is False:
        raise ValueError("Scoring freeze may only change from False to True")

    left, right = deepcopy(training), deepcopy(runtime)
    permitted = {
        "experiment.scored_frozen",
        "research.official_methods",
        "controller.ltv_mpc",
    }
    for config in (left, right):
        receipt = config["estimation"].get("calibration_receipt")
        if isinstance(receipt, str):
            config["estimation"]["calibration_receipt"] = str(
                (_ROOT / receipt).resolve()
            )
        config["controller"].pop("ltv_mpc", None)
    if same_config_value(
        left["estimation"].get("calibration_receipt"),
        right["estimation"].get("calibration_receipt"),
    ):
        permitted.add("estimation.calibration_receipt")
    for name in _PUBLICATION_FIELDS:
        if name not in left["history"]:
            right["history"].pop(name, None)
            permitted.add(f"history.{name}")

    coupled_left = {name: left[name] for name in _COUPLED_SECTIONS}
    coupled_right = {name: right[name] for name in _COUPLED_SECTIONS}
    coupled_left["simulator.fixed_delta_seconds"] = left["simulator"][
        "fixed_delta_seconds"
    ]
    coupled_right["simulator.fixed_delta_seconds"] = right["simulator"][
        "fixed_delta_seconds"
    ]
    mismatches = _changes(coupled_left, coupled_right)
    if mismatches:
        paths = ", ".join(change["path"] for change in mismatches)
        raise ValueError(f"RTSNet coupled config mismatch: {paths}")

    changes = _changes(training, runtime)
    administrative, uncoupled = [], []
    for change in changes:
        path = change["path"]
        allowed = any(path == name or path.startswith(name + ".") for name in permitted)
        (administrative if allowed else uncoupled).append(change)
    if not changes:
        kind = "identical_parsed_config"
    elif len(changes) == 1 and changes[0]["path"] == "experiment.scored_frozen":
        kind = "scored_freeze_only"
    else:
        kind = "rtsnet_coupled_config_equivalent"
    return {
        "kind": kind,
        "administrative_changes": administrative,
        "uncoupled_changes": uncoupled,
        "all_other_fields_identical": not uncoupled,
        "coupled_fields_identical": True,
    }
