"""Generate a numeric Virtual Mobileye dataset from one converted episode."""

import argparse
from pathlib import Path

from leader_following.evaluation.object_dataset import SPLITS, generate_object_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Converted truth.jsonl.gz or derived-geometry.jsonl.gz",
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Shared benchmark TOML"
    )
    parser.add_argument(
        "--profile", required=True, help="Named benchmark sensor profile"
    )
    parser.add_argument("--seed", type=int, required=True, help="Episode sensor seed")
    parser.add_argument(
        "--route-group", required=True, help="Stable trajectory family for split checks"
    )
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New episode output directory"
    )
    args = parser.parse_args()
    try:
        manifest = generate_object_dataset(
            args.source,
            args.config,
            args.output,
            profile_name=args.profile,
            seed=args.seed,
            route_group=args.route_group,
            split=args.split,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Dataset generation failed: {exc}\n")
    print(manifest)


if __name__ == "__main__":
    main()
