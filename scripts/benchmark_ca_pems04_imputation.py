"""Compare Chronos-2 and PEMS04-graph imputers on mapped CA-HIS sensors.

The PEMS04 benchmark has 307 anonymous node indices. This script uses the
repository's high-confidence node-to-PeMS-station crosswalk to identify those
same detectors in the 2017 CA-HIS table, then induces the PEMS04 road graph on
the mapped, reliable sensors. The 40 nodes without an unambiguous station ID
are retained in the mapping output but are not assigned guessed identities.

CA-HIS has natural missing values, so this benchmark hides only complete
observed windows and measures reconstruction error against their known values.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from chronos import Chronos2Pipeline

from benchmark_null_imputation import (
    FIVE_MINUTES_PER_STEP,
    GAP_LENGTHS,
    chronos_forecasts,
    fit_linear_calibration,
    graph_prediction,
    summarize,
    valid_starts,
)
from benchmark_pems04_imputation import (
    fit_flow_conservation,
    predict_flow_conservation,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCATIONS = ROOT / "data/geo/pems04_sensor_locations.csv"
DEFAULT_DISTANCE = ROOT / "data/raw/distance.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/ca_pems04_imputation_benchmark"
SENSOR_COUNT = 307


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5", type=Path, required=True,
                        help="Extracted ca_his_raw_2017.h5")
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS,
                        help="High-confidence PEMS04 node-to-station crosswalk")
    parser.add_argument("--distance", type=Path, default=DEFAULT_DISTANCE,
                        help="Directed PEMS04 graph (from,to,cost)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--coverage-threshold", type=float, default=0.999,
                        help="Minimum native CA-HIS coverage for evaluation nodes")
    parser.add_argument("--max-neighbors", type=int, default=5)
    parser.add_argument("--context", type=int, default=288,
                        help="Observed context on each side of a hidden interval")
    parser.add_argument("--calibration-days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_locations(path: Path) -> dict[int, dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"sensor_index", "pems_station_id", "lat", "lon"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Locations file needs columns: {sorted(required)}")
        result = {}
        for row in reader:
            node = int(row["sensor_index"])
            if not 0 <= node < SENSOR_COUNT:
                raise ValueError(f"PEMS04 node index {node} is outside 0..306")
            if node in result:
                raise ValueError(f"Duplicate PEMS04 node index {node}")
            result[node] = {
                "station_id": str(row["pems_station_id"]).strip(),
                "lat": row["lat"],
                "lon": row["lon"],
            }
    return result


def read_directed_edges(path: Path) -> list[tuple[int, int, float]]:
    edges = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"from", "to", "cost"}.issubset(reader.fieldnames or []):
            raise ValueError("PEMS04 distance file needs from,to,cost columns")
        for row in reader:
            source, target = int(row["from"]), int(row["to"])
            cost = float(row["cost"])
            if not (0 <= source < SENSOR_COUNT and 0 <= target < SENSOR_COUNT):
                raise ValueError(f"Graph edge {source}->{target} is outside 0..306")
            if source != target and np.isfinite(cost) and cost >= 0:
                edges.append((source, target, cost))
    return edges


def load_ca_flow(input_h5: Path, locations: dict[int, dict],
                 coverage_threshold: float) -> tuple[np.ndarray, dict, list[dict]]:
    """Read mapped CA-HIS flow columns into a [time, 307 PEMS04 node] matrix."""
    with h5py.File(input_h5, "r") as store:
        if "t/axis0" not in store or "t/block0_values" not in store:
            raise ValueError("Expected pandas HDF5 keys t/axis0 and t/block0_values")
        dataset = store["t/block0_values"]
        ids = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in store["t/axis0"][:]
        ]
        if dataset.ndim != 2 or dataset.shape[1] != len(ids):
            raise ValueError(f"Unexpected CA-HIS values shape {dataset.shape} for {len(ids)} sensor IDs")
        h5_column = {sensor_id: column for column, sensor_id in enumerate(ids)}
        mapped = {
            node: h5_column[entry["station_id"]]
            for node, entry in locations.items()
            if entry["station_id"] in h5_column
        }
        if not mapped:
            raise ValueError("None of the mapped PEMS04 station IDs exist in the CA-HIS HDF5")

        matrix = np.full((dataset.shape[0], SENSOR_COUNT), np.nan, dtype=np.float32)
        sorted_columns = sorted(set(mapped.values()))
        column_to_node = {column: node for node, column in mapped.items()}
        sorted_nodes = [column_to_node[column] for column in sorted_columns]
        for start in range(0, dataset.shape[0], 2048):
            block = np.asarray(dataset[start:start + 2048, sorted_columns], dtype=np.float32)
            matrix[start:start + len(block), sorted_nodes] = block

        coverage = np.isfinite(matrix).mean(axis=0)
        usable_nodes = [
            node for node in mapped
            if coverage[node] >= coverage_threshold
        ]
        metadata = {
            "hdf5_shape": [int(value) for value in dataset.shape],
            "hdf5_sensor_count": len(ids),
            "mapped_node_count": len(mapped),
            "reliable_node_count": len(usable_nodes),
            "coverage_threshold": coverage_threshold,
            "naturally_missing_cells_on_mapped_nodes": int(
                (~np.isfinite(matrix[:, list(mapped)])).sum()
            ),
            "natural_missing_pct_on_mapped_nodes": float(
                100 * (~np.isfinite(matrix[:, list(mapped)])).mean()
            ),
        }

        mapping_rows = []
        for node in range(SENSOR_COUNT):
            entry = locations.get(node, {})
            column = mapped.get(node)
            mapping_rows.append({
                "pems04_node": node,
                "pems_station_id": entry.get("station_id", ""),
                "ca_h5_column": "" if column is None else column,
                "latitude": entry.get("lat", ""),
                "longitude": entry.get("lon", ""),
                "ca_coverage_pct": round(float(100 * coverage[node]), 6) if column is not None else "",
                "used_for_benchmark": bool(node in usable_nodes),
                "status": (
                    "no_unique_station_mapping" if node not in locations else
                    "station_id_not_in_ca_h5" if node not in mapped else
                    "below_coverage_threshold" if node not in usable_nodes else
                    "mapped_and_used"
                ),
            })
    return matrix, metadata, mapping_rows


def build_induced_graph(edges: list[tuple[int, int, float]], usable_nodes: set[int],
                        max_neighbors: int) -> tuple[list[list[int]], list[np.ndarray],
                                                     list[tuple[int, int, float]], dict]:
    adjacency: list[dict[int, float]] = [dict() for _ in range(SENSOR_COUNT)]
    induced_directed = []
    for source, target, cost in edges:
        if source not in usable_nodes or target not in usable_nodes:
            continue
        induced_directed.append((source, target, cost))
        adjacency[source][target] = min(cost, adjacency[source].get(target, float("inf")))
        adjacency[target][source] = min(cost, adjacency[target].get(source, float("inf")))

    neighbor_nodes: list[list[int]] = []
    neighbor_costs: list[np.ndarray] = []
    degree = []
    for node, local in enumerate(adjacency):
        ordered = sorted(local.items(), key=lambda item: item[1])[:max_neighbors]
        neighbor_nodes.append([other for other, _ in ordered])
        neighbor_costs.append(np.asarray([cost for _, cost in ordered], dtype=np.float64))
        degree.append(len(local))
    active_degrees = [degree[node] for node in usable_nodes]
    graph_stats = {
        "source_directed_edges": len(edges),
        "induced_directed_edges": len(induced_directed),
        "mapped_nodes_with_at_least_one_direct_neighbor": sum(value > 0 for value in active_degrees),
        "mapped_nodes_without_direct_neighbors": sum(value == 0 for value in active_degrees),
        "directed_edge_lag_max_steps": 3,
        "max_neighbors_used_by_consensus": max_neighbors,
        "degree_min": min(active_degrees, default=0),
        "degree_median": float(np.median(active_degrees)) if active_degrees else 0.0,
        "degree_max": max(active_degrees, default=0),
    }
    return neighbor_nodes, neighbor_costs, induced_directed, graph_stats


def make_events(flow: np.ndarray, nodes: list[int], neighbor_nodes: list[list[int]],
                neighbor_costs: list[np.ndarray], context: int, calibration_end: int,
                seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(nodes, dtype=np.int32)
    rng.shuffle(shuffled)
    gap_plan = np.resize(np.asarray(GAP_LENGTHS, dtype=np.int32), len(shuffled))
    rng.shuffle(gap_plan)
    events = []
    for node, gap in zip(shuffled, gap_plan, strict=True):
        series = flow[:, int(node)]
        starts = valid_starts(series, int(gap), context, calibration_end + context)
        if not len(starts):
            raise RuntimeError(f"No complete holdout window for mapped PEMS04 node {node}, gap={gap}")
        start = int(rng.choice(starts))
        neighbors = neighbor_nodes[int(node)]
        events.append({
            "sensor_index": int(node),
            "station_id": str(node),
            "gap": int(gap),
            "start": start,
            "truth": series[start:start + int(gap)].astype(np.float32, copy=True),
            "left": series[start - context:start].astype(np.float32, copy=True),
            "right": series[start + int(gap):start + int(gap) + context].astype(np.float32, copy=True),
            "neighbor_ids": np.asarray(neighbors, dtype=np.int32),
            "neighbor_costs": neighbor_costs[int(node)].copy(),
        })
    return events


def score_events(flow: np.ndarray, events: list[dict], chrono_two_sided: list[np.ndarray],
                 calibration_end: int, conservation_models: list[dict]) -> list[dict]:
    methods = (
        "chronos2_two_sided",
        "pems04_graph_neighbor_calibrated",
        "pems04_multinode_flow_balance",
    )
    grouped: dict[tuple[int, str], list[dict]] = {}
    for index, event in enumerate(events):
        node, start, gap = event["sensor_index"], event["start"], event["gap"]
        end = start + gap
        target = flow[:, node]
        neighbor_ids = event["neighbor_ids"]
        neighbor_values = (
            flow[start:end, neighbor_ids].T
            if len(neighbor_ids) else np.empty((0, gap), dtype=np.float32)
        )
        calibrations = [
            fit_linear_calibration(target, flow[:, int(neighbor)], calibration_end)
            for neighbor in neighbor_ids
        ]
        scale = max(float(np.nanmean(target[:calibration_end])), 1.0)
        predictions = {
            "chronos2_two_sided": chrono_two_sided[index],
            "pems04_graph_neighbor_calibrated": graph_prediction(
                neighbor_values, event["neighbor_costs"], calibrations=calibrations,
            ),
            "pems04_multinode_flow_balance": predict_flow_conservation(
                flow, node, start, end, conservation_models[node],
            ),
        }
        for method in methods:
            grouped.setdefault((gap, method), []).append({
                "truth": event["truth"],
                "prediction": predictions[method],
                "scale": scale,
            })

    rows = []
    for (gap, method), values in sorted(grouped.items()):
        rows.append({"gap_steps": gap, **summarize(values), "method": method})
    for method in methods:
        values = [row for (gap, name), group in grouped.items() if name == method for row in group]
        rows.append({"gap_steps": "all", **summarize(values), "method": method})
    return rows


def write_report(path: Path, metadata: dict, rows: list[dict]) -> None:
    all_rows = {row["method"]: row for row in rows if row["gap_steps"] == "all"}
    lengths = sorted({int(row["gap_steps"]) for row in rows if row["gap_steps"] != "all"})
    lines = [
        "# CA-HIS imputation using the PEMS04 307-node graph",
        "",
        f"Evaluated {metadata['evaluation_node_count']} mapped, reliable PEMS04 sensors in the "
        f"2017 CA-HIS table. Each target has one synthetic masked interval; lower MAE is better.",
        "",
        f"Station-ID crosswalk: {metadata['mapped_node_count']}/307 nodes. "
        f"{metadata['reliable_node_count']} meet the {metadata['coverage_threshold']:.3%} native coverage threshold. "
        f"{metadata['unmapped_node_count']} nodes have no unique crosswalk in the current repository.",
        "",
        "## Results by gap",
        "",
        "| Gap | Chronos-2 two-sided MAE | PEMS04 graph-neighbor MAE / coverage | Multi-node flow-balance MAE / coverage |",
        "|---|---:|---:|---:|",
    ]
    for gap in lengths:
        selected = {row["method"]: row for row in rows if row["gap_steps"] == gap}
        chrono = selected["chronos2_two_sided"]
        graph = selected["pems04_graph_neighbor_calibrated"]
        flow = selected["pems04_multinode_flow_balance"]
        lines.append(
            f"| {gap * FIVE_MINUTES_PER_STEP} min | {chrono['mae']:.2f} | "
            f"{graph['mae']:.2f} / {graph['coverage_pct']:.1f}% | "
            f"{flow['mae']:.2f} / {flow['coverage_pct']:.1f}% |"
        )
    lines.extend([
        "",
        "## Pooled results",
        "",
        "| Method | MAE | RMSE | WAPE | Coverage |",
        "|---|---:|---:|---:|---:|",
    ])
    for method in (
        "chronos2_two_sided",
        "pems04_graph_neighbor_calibrated",
        "pems04_multinode_flow_balance",
    ):
        row = all_rows[method]
        lines.append(
            f"| {method} | {row['mae']:.2f} | {row['rmse']:.2f} | "
            f"{row['wape_pct']:.2f}% | {row['coverage_pct']:.1f}% |"
        )
    lines.extend([
        "",
        "## Method and data notes",
        "",
        "- Node identities come from the existing high-confidence PEMS04-to-PeMS station-ID crosswalk; no nearest-coordinate guesses are assigned to the 40 unmapped nodes.",
        "- The PEMS04 graph is induced on mapped sensors that meet the native CA-HIS coverage threshold. Neighbor consensus uses direct graph neighbors, inverse road-distance weighting, and per-neighbor affine calibration fitted on the first 14 days.",
        "- Multi-node flow balance uses directed incoming/outgoing links, 0–3 step lags, and nonnegative link contributions fitted on the first 14 days. It is a data-calibrated estimate, not strict physical conservation because the graph lacks turn ratios, lane counts, and ramp flows.",
        "- Chronos-2 two-sided imputation uses 24 hours of observed context on both sides of the gap. It is an offline result; it can use observations after the hidden interval.",
        "- PEMS04 and CA-HIS both use five-minute samples here. Only intervals with complete target truth and context are evaluated; these scores approximate masked-cell imputation, not quality on naturally missing cells.",
        f"- The mapped CA-HIS columns contain {metadata['naturally_missing_cells_on_mapped_nodes']:,} natural nonfinite cells ({metadata['natural_missing_pct_on_mapped_nodes']:.3f}%); one mapped sensor falls below the coverage threshold and is excluded.",
        "- CA-HIS zeros are retained as observed values; only nonfinite HDF5 values count as missing.",
        "",
        "Detailed metrics: summary.csv; full mapping: pems04_to_ca_mapping.csv; metadata: benchmark.json.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.input_h5.is_file():
        raise SystemExit(f"CA-HIS HDF5 file not found: {args.input_h5}")
    if not args.locations.is_file() or not args.distance.is_file():
        raise SystemExit("PEMS04 locations or distance graph is missing")
    if not 0 < args.coverage_threshold <= 1 or args.context < 1 or args.calibration_days < 1:
        raise SystemExit("Coverage threshold, context, and calibration days must be positive")
    if args.max_neighbors < 1:
        raise SystemExit("max-neighbors must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    locations = read_locations(args.locations)
    flow, metadata, mapping_rows = load_ca_flow(
        args.input_h5, locations, args.coverage_threshold,
    )
    graph_nodes = {
        int(row["pems04_node"]) for row in mapping_rows if row["used_for_benchmark"]
    }
    usable_nodes = sorted(graph_nodes)
    directed_edges = read_directed_edges(args.distance)
    neighbor_nodes, neighbor_costs, induced_edges, graph_stats = build_induced_graph(
        directed_edges, graph_nodes, args.max_neighbors,
    )
    calibration_end = args.calibration_days * 24 * 60 // FIVE_MINUTES_PER_STEP
    if calibration_end + 2 * args.context + max(GAP_LENGTHS) > len(flow):
        raise ValueError("CA-HIS series is too short for calibration, contexts, and the longest gap")
    events = make_events(
        flow, usable_nodes, neighbor_nodes, neighbor_costs,
        args.context, calibration_end, args.seed,
    )

    print(f"Mapped/reliable sensors: {metadata['reliable_node_count']}/307; "
          f"building {len(events)} masked intervals; graph edges: {len(induced_edges)}", flush=True)
    conservation_models, edge_lags = fit_flow_conservation(
        flow, induced_edges, calibration_end,
    )
    print("Fitted directed multi-node flow models; loading Chronos-2...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
    model_load_seconds = time.time() - started
    chrono_forward, chrono_two_sided = chronos_forecasts(pipeline, events, args.context)
    del pipeline, chrono_forward
    print("Chronos-2 complete; scoring three imputation methods...", flush=True)
    rows = score_events(flow, events, chrono_two_sided, calibration_end, conservation_models)

    metadata.update({
        "dataset": str(args.input_h5),
        "locations_file": str(args.locations),
        "distance_file": str(args.distance),
        "total_pems04_nodes": SENSOR_COUNT,
        "mapped_node_count": len(locations),
        "reliable_node_count": len(usable_nodes),
        "evaluation_node_count": len(events),
        "unmapped_node_count": SENSOR_COUNT - len(locations),
        "tested_gap_steps": list(GAP_LENGTHS),
        "tested_gap_minutes": [int(gap * FIVE_MINUTES_PER_STEP) for gap in GAP_LENGTHS],
        "samples_per_mapped_node": 1,
        "evaluation_blocks": len(events),
        "context_steps_each_side": args.context,
        "calibration_days": args.calibration_days,
        "calibration_steps": calibration_end,
        "graph": graph_stats,
        "flow_balance_edge_lag_counts": {str(k): int(v) for k, v in edge_lags.items()},
        "chronos": {
            "model": "amazon/chronos-2",
            "device": device,
            "model_load_seconds": round(model_load_seconds, 2),
            "method": "two-sided median forecast blend",
        },
        "methods": [
            "chronos2_two_sided",
            "pems04_graph_neighbor_calibrated",
            "pems04_multinode_flow_balance",
        ],
        "summary": rows,
    })
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8",
    )
    columns = [
        "gap_steps", "blocks", "points", "coverage_pct", "mae", "rmse",
        "wape_pct", "normalized_mae_pct", "method",
    ]
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "pems04_to_ca_mapping.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        columns = [
            "pems04_node", "pems_station_id", "ca_h5_column", "latitude",
            "longitude", "ca_coverage_pct", "used_for_benchmark", "status",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(mapping_rows)
    write_report(args.output_dir / "report.md", metadata, rows)
    print(f"Report: {args.output_dir / 'report.md'}", flush=True)
    print(f"Metrics: {args.output_dir / 'summary.csv'}", flush=True)
    print(f"Mapping: {args.output_dir / 'pems04_to_ca_mapping.csv'}", flush=True)


if __name__ == "__main__":
    main()
