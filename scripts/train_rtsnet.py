"""Train a standalone historical RTSNet checkpoint from validated manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

from leader_following.estimation.train_rtsnet import train_rtsnet


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--validation-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--physics-summary", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "benchmark.toml"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the identical run from output-dir/last.pt",
    )
    parser.add_argument("--seed", type=int, default=276)
    parser.add_argument("--lag-seconds", type=float, default=1.0)
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument(
        "--max-training-rows",
        type=int,
        default=None,
        help="Explicit pilot prefix cap; omitted means complete trajectories",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--sequence-backend", choices=("scalar", "batched_windows"), default="scalar"
    )
    args = parser.parse_args(argv)
    receipt = train_rtsnet(
        args.train_manifests,
        args.validation_manifests,
        config_path=args.config,
        physics_summary=args.physics_summary,
        output_dir=args.output_dir,
        max_training_rows=args.max_training_rows,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        resume=args.resume,
        seed=args.seed,
        lag_seconds=args.lag_seconds,
        max_samples=args.max_samples,
        device=args.device,
        sequence_backend=args.sequence_backend,
    )
    print(args.output_dir / "receipt.json")
    return receipt


if __name__ == "__main__":
    main()
