"""Create a train-only classical history Q/R diagnostic receipt."""

import argparse
from pathlib import Path

from leader_following.evaluation.history_calibration import write_calibration_receipt


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "benchmark.toml"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = write_calibration_receipt(
            args.manifests, args.output, config_path=args.config
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"History calibration failed: {error}\n")
    q = report["classical_cv"]["q_acceleration_spectral_density_m2_per_s3"]
    count = report["measurement_residuals"]["all_ranges_m"]["count"]
    print(
        f"Wrote development diagnostic: {args.output} (q={q:.6g} m^2/s^3, residuals={count})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
