"""Train the existing density predictor architecture for the 269-sensor subset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.pipeline import train_pipeline  # noqa: E402


def read_mapping(path: Path, expected_sensors: int) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_sensors:
        raise ValueError(f"Expected {expected_sensors} mapping rows, found {len(rows)}")
    for index, row in enumerate(rows):
        if int(row["model_sensor_id"]) != index:
            raise ValueError("Mapping rows must use contiguous model_sensor_id in row order")
    return [{
        "model_sensor_id": int(row["model_sensor_id"]),
        "source_sensor_id": int(row["source_sensor_id"]),
        "station_id": int(row["station_id"]),
        "mapping_evidence": row["mapping_evidence"],
    } for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data/processed/d04_sensor_subset_269/pems04_d04_subset.npz")
    parser.add_argument("--graph", type=Path,
                        default=ROOT / "data/processed/d04_sensor_subset_269/distance_d04_subset.csv")
    parser.add_argument("--mapping", type=Path,
                        default=ROOT / "data/geo/d04_269_sensor_mapping.csv")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/d04_269")
    parser.add_argument("--train-ticks", type=int, default=500)
    parser.add_argument("--eval-ticks", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-sensors", type=int, default=269)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output_model = args.artifacts / "model.joblib"
    output_metrics = args.artifacts / "metrics.json"
    existing = [path for path in (output_model, output_metrics) if path.exists()]
    if existing and not args.force:
        raise FileExistsError("Refusing to overwrite existing artifacts; pass --force: "
                              + ", ".join(str(path) for path in existing))

    mapping = read_mapping(args.mapping, args.expected_sensors)
    result = train_pipeline(args.data, args.graph, args.artifacts,
                            train_ticks=args.train_ticks, eval_ticks=args.eval_ticks,
                            seed=args.seed, sensor_mapping=mapping)
    print(json.dumps({
        "model": str(output_model),
        "metrics": str(output_metrics),
        "sensor_count": result["metadata"]["dataset_shape"][1],
        "mapping_rows": len(result["metadata"]["sensor_mapping"]),
        "validation": result["validation"],
        "test": result["test"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
