"""Regenerate per-method CSV and matched development pilot differences."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

from leader_following.sim.pilot_metrics import pilot_metrics


METHODS = (
    "baseline",
    "classical_rts",
    "rtsnet_history",
    "raw_ltv_mpc",
    "classical_rts_ltv_mpc",
    "rtsnet_ltv_mpc",
)
LEGACY_METHODS = ("baseline", "rtsnet_history")
FIELDS = (
    "frames",
    "outcome",
    "pose_valid_frames",
    "pose_position_rmse_m",
    "true_path_matched_frames",
    "true_leader_path_rmse_m",
    "projected_gap_rmse_m",
    "minimum_projected_gap_m",
    "projected_gap_aligned_frames",
    "minimum_aligned_projected_gap_m",
    "physical_clearance_valid_frames",
    "minimum_physical_clearance_m",
    "route_offset_rmse_m",
    "minimum_nominal_bumper_gap_m",
    "minimum_controller_predicted_clearance_m",
    "maximum_controller_clearance_slack_m",
    "lead_estimate_confidence_mean",
    "relative_speed_rmse_mps",
    "measured_jerk_rms_mps3",
    "steering_rate_rms_radps",
    "computation_latency_p95_ms",
)


def summaries(root, *, required=None, allow_cross_round_policy_delta: bool = False):
    root = Path(root)
    if required is None:
        required = tuple(method for method in METHODS if (root / method).is_dir())
    else:
        required = tuple(required)
    if (
        not required
        or len(set(required)) != len(required)
        or any(method not in METHODS for method in required)
    ):
        raise ValueError("Select a nonempty subset of distinct supported methods")
    results = {}
    for method in required:
        episode = root / method
        manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("method") != method or manifest.get("scope") != "development":
            raise ValueError(f"Invalid pilot manifest at {episode}")
        server = manifest["server"]
        if not server["exit_verified"] or not all(server["ports_released"].values()):
            raise ValueError(f"Owned simulator shutdown is unverified at {episode}")
        metrics = pilot_metrics(episode)
        if metrics["snapshots_sha256"] != manifest["snapshots_sha256"]:
            raise ValueError(
                f"Snapshot digest does not match the run manifest at {episode}"
            )
        metrics.setdefault("fallback_frames", 0)
        (episode / "evaluation.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        del metrics["bumper_gap_m"]
        results[method] = (manifest, metrics)
    parity = {manifest["parity_hash"] for manifest, _ in results.values()}
    if len(parity) != 1:
        if not allow_cross_round_policy_delta:
            raise ValueError("The scenarios or configuration differ across trial methods")
        for key in ("configuration_hash", "route_sha256", "pre_roll_stream_hash"):
            values = {manifest.get(key) for manifest, _ in results.values()}
            if len(values) != 1 or None in values:
                raise ValueError(
                    f"Cross-round fairness mismatch on {key} across trial methods"
                )
    report = {
        "scope": "single paired development pilot",
        "parity_hash": next(iter(parity)) if len(parity) == 1 else None,
        "by_method": {method: metrics for method, (_, metrics) in results.items()},
        "paired_differences": {},
    }
    if len(parity) != 1:
        first_manifest = next(iter(results.values()))[0]
        report["cross_round_fairness"] = {
            "configuration_hash": first_manifest["configuration_hash"],
            "route_sha256": first_manifest["route_sha256"],
            "pre_roll_stream_hash": first_manifest["pre_roll_stream_hash"],
            "parity_hashes": {
                method: manifest["parity_hash"] for method, (manifest, _) in results.items()
            },
        }
    for left, right in combinations(
        (method for method in METHODS if method in results), 2
    ):
        left_result, right_result = results[left][1], results[right][1]
        difference = {
            metric: right_result[metric] - left_result[metric]
            for metric in FIELDS
            if isinstance(left_result.get(metric), (int, float))
            and isinstance(right_result.get(metric), (int, float))
        }
        report["paired_differences"][f"{right}_minus_{left}"] = {
            "outcomes": [left_result["outcome"], right_result["outcome"]],
            "descriptive_only": difference,
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--main-methods-only",
        action="store_true",
        help="Select the historical baseline/rtsnet_history pair",
    )
    selection.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        help="Summarize only these archived methods; defaults to available arms",
    )
    parser.add_argument(
        "--allow-cross-round-policy-delta",
        action="store_true",
        help="Allow parity_hash delta from shared_path_policy_sha256 when configuration_hash, route_sha256, and pre_roll_stream_hash match",
    )
    args = parser.parse_args(argv)
    report = summaries(
        args.root,
        required=LEGACY_METHODS if args.main_methods_only else args.methods,
        allow_cross_round_policy_delta=args.allow_cross_round_policy_delta,
    )
    (args.root / "paired-summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (args.root / "episode-metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("method", *FIELDS, "fallback_frames")
        )
        writer.writeheader()
        for method, row in report["by_method"].items():
            writer.writerow(
                dict(
                    method=method,
                    **{key: row.get(key) for key in (*FIELDS, "fallback_frames")},
                )
            )
    print(f"Wrote development metrics for {len(report['by_method'])} methods")


if __name__ == "__main__":
    main()
