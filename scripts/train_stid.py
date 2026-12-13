"""Train and benchmark the optional 12-horizon, three-channel STID-lite model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.stid import train_and_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/raw/distance.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/stid_lite")
    parser.add_argument("--max-train-origins", type=int, default=1000,
                        help="randomly sampled chronological train origins; all 307 sensors and horizons are used")
    parser.add_argument("--validation-origins", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_train_origins, args.validation_origins, args.epochs,
           args.patience, args.batch_size, args.threads) < 1:
        parser.error("counts, epochs, patience, batch size, and threads must be positive")
    report = train_and_benchmark(
        args.data, args.graph, args.output,
        max_train_origins=args.max_train_origins,
        validation_origins=args.validation_origins, epochs=args.epochs,
        patience=args.patience, batch_size=args.batch_size, seed=args.seed,
        torch_threads=args.threads,
    )
    print(f"saved model and reports under {args.output.resolve()}")
    print(f"test origins={report['metadata']['test_origins_scored']} "
          f"latency mean/p95={report['latency']['mean_ms']:.3f}/"
          f"{report['latency']['p95_ms']:.3f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
