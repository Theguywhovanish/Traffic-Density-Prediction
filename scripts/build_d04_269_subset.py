"""Build a PEMS04 tensor and graph for the 269 D04 sensors in the crawl feed."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SOURCE_SENSORS = 307


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_latest_mapping(path: Path, expected_sensors: int) -> tuple[list[dict], str, str]:
    required = {
        "sensor_id", "station_id", "mapping_evidence", "present_in_latest_file",
        "latest_file", "latest_file_interval",
    }
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Crosswalk is missing columns: {sorted(missing)}")
        all_rows = list(reader)
    rows = [row for row in all_rows if row["present_in_latest_file"].strip().lower() == "true"]
    rows.sort(key=lambda row: int(row["sensor_id"]))
    if len(rows) != expected_sensors:
        raise ValueError(f"Expected {expected_sensors} sensors present in the latest crawl; found {len(rows)}")
    source_ids = [int(row["sensor_id"]) for row in rows]
    station_ids = [int(row["station_id"]) for row in rows]
    if len(set(source_ids)) != expected_sensors or len(set(station_ids)) != expected_sensors:
        raise ValueError("Selected sensor and station IDs must both be unique")
    if any(not 0 <= sensor_id < EXPECTED_SOURCE_SENSORS for sensor_id in source_ids):
        raise ValueError("Crosswalk refers to a sensor outside the source PEMS04 tensor")
    latest_files = {row["latest_file"] for row in rows}
    latest_intervals = {row["latest_file_interval"] for row in rows}
    if len(latest_files) != 1 or len(latest_intervals) != 1:
        raise ValueError("Selected rows do not refer to one consistent latest feed file")
    return rows, latest_files.pop(), latest_intervals.pop()


def build_subset(data_path: Path, graph_path: Path, crosswalk_path: Path,
                 output_dir: Path, mapping_output: Path, expected_sensors: int = 269,
                 force: bool = False) -> dict:
    dataset_output = output_dir / "pems04_d04_subset.npz"
    graph_output = output_dir / "distance_d04_subset.csv"
    summary_output = output_dir / "subset_summary.json"
    targets = (dataset_output, graph_output, summary_output, mapping_output)
    existing = [path for path in targets if path.exists()]
    if existing and not force:
        raise FileExistsError("Refusing to overwrite existing outputs; pass --force: "
                              + ", ".join(str(path) for path in existing))

    selected, latest_file, latest_interval = _load_latest_mapping(crosswalk_path, expected_sensors)
    with np.load(data_path, allow_pickle=False) as archive:
        if "data" not in archive.files:
            raise ValueError(f"Expected NPZ key 'data', got {archive.files}")
        raw = np.asarray(archive["data"], dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (EXPECTED_SOURCE_SENSORS, 3):
        raise ValueError(f"Expected source tensor [time,{EXPECTED_SOURCE_SENSORS},3], got {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("Source PEMS04 tensor contains missing or non-finite values")

    source_ids = [int(row["sensor_id"]) for row in selected]
    source_to_model = {source_id: model_id for model_id, source_id in enumerate(source_ids)}
    subset = raw[:, source_ids, :]

    if not graph_path.is_file():
        raise FileNotFoundError(graph_path)
    with graph_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"from", "to", "cost"}.issubset(reader.fieldnames or []):
            raise ValueError("distance.csv needs from,to,cost columns")
        source_edges = list(reader)

    remapped_edges: dict[tuple[int, int], float] = {}
    for line_number, row in enumerate(source_edges, start=2):
        try:
            source, target, cost = int(row["from"]), int(row["to"]), float(row["cost"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid graph edge on line {line_number}") from exc
        if not (0 <= source < EXPECTED_SOURCE_SENSORS and 0 <= target < EXPECTED_SOURCE_SENSORS
                and np.isfinite(cost)):
            raise ValueError(f"Out-of-range graph edge on line {line_number}")
        if source in source_to_model and target in source_to_model and source != target:
            edge = (source_to_model[source], source_to_model[target])
            remapped_edges[edge] = min(cost, remapped_edges.get(edge, float("inf")))

    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_npz = dataset_output.with_suffix(dataset_output.suffix + ".tmp")
    with temporary_npz.open("wb") as stream:
        np.savez_compressed(stream, data=subset)
    temporary_npz.replace(dataset_output)

    graph_rows = [
        {"from": source, "to": target, "cost": cost}
        for (source, target), cost in sorted(remapped_edges.items())
    ]
    _write_csv(graph_output, ["from", "to", "cost"], graph_rows)

    mapping_rows = []
    for model_sensor_id, row in enumerate(selected):
        mapping_rows.append({
            "model_sensor_id": model_sensor_id,
            "source_sensor_id": int(row["sensor_id"]),
            "station_id": int(row["station_id"]),
            "mapping_evidence": row["mapping_evidence"],
            "candidate_status": row.get("candidate_status", ""),
            "mapping_mode": row.get("mapping_mode", ""),
            "best_correlation": row.get("best_correlation", ""),
            "runner_up_correlation": row.get("runner_up_correlation", ""),
            "margin": row.get("margin", ""),
            "winner_is_unique": row.get("winner_is_unique", ""),
            "latest_file": row["latest_file"],
            "latest_file_interval": row["latest_file_interval"],
        })
    _write_csv(mapping_output, list(mapping_rows[0]), mapping_rows)

    degree = Counter()
    for source, target in remapped_edges:
        degree[source] += 1
        degree[target] += 1
    evidence_counts = Counter(row["mapping_evidence"] for row in selected)
    summary = {
        "source_dataset": str(data_path),
        "source_graph": str(graph_path),
        "crosswalk": str(crosswalk_path),
        "source_shape": list(raw.shape),
        "subset_shape": list(subset.shape),
        "latest_feed_file": latest_file,
        "latest_feed_interval": latest_interval,
        "sensor_count": expected_sensors,
        "mapping_evidence_counts": dict(evidence_counts),
        "source_sensor_ids": source_ids,
        "station_ids": [int(row["station_id"]) for row in selected],
        "source_graph_edges": len(source_edges),
        "subset_graph_edges": len(graph_rows),
        "isolated_subset_sensor_ids": [node for node in range(expected_sensors) if degree[node] == 0],
        "outputs": {
            "dataset": str(dataset_output),
            "graph": str(graph_output),
            "mapping": str(mapping_output),
        },
        "note": "The 51 forced assignments are included as requested and remain provisional mappings.",
    }
    temporary_json = summary_output.with_suffix(summary_output.suffix + ".tmp")
    temporary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary_json.replace(summary_output)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/raw/distance.csv")
    parser.add_argument("--crosswalk", type=Path,
                        default=ROOT / "data/geo/d04_station_sensor_crosswalk.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/processed/d04_sensor_subset_269")
    parser.add_argument("--mapping-output", type=Path,
                        default=ROOT / "data/geo/d04_269_sensor_mapping.csv")
    parser.add_argument("--expected-sensors", type=int, default=269)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    summary = build_subset(args.data, args.graph, args.crosswalk, args.output_dir,
                           args.mapping_output, args.expected_sensors, args.force)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
