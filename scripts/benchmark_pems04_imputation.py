"""Benchmark Chronos-2 and flow-conservation imputation on all PEMS04 sensors.

PEMS04 is complete, so this test hides known flow values, reconstructs them,
and scores against the original values. Every one of the 307 sensor nodes is
used as a target once, with gap lengths balanced across the sensor set.

Run from the repository root:

    python scripts/benchmark_pems04_imputation.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from chronos import Chronos2Pipeline
from scipy.optimize import nnls

from benchmark_null_imputation import (
    GAP_LENGTHS,
    FIVE_MINUTES_PER_STEP,
    chronos_forecasts,
    fit_linear_calibration,
    graph_prediction,
    summarize,
    valid_starts,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/pems04.npz"
DEFAULT_DISTANCE = ROOT / "data/raw/distance.csv"
DEFAULT_LOCATIONS = ROOT / "data/geo/pems04_sensor_locations.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/pems04_null_imputation_benchmark"
SENSORS = 307
CHANNEL_NAMES = ("flow", "occupancy", "speed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--distance", type=Path, default=DEFAULT_DISTANCE)
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--context", type=int, default=288,
                        help="Chronos context and complete observed context on each side")
    parser.add_argument("--calibration-days", type=int, default=14)
    parser.add_argument("--max-neighbors", type=int, default=5,
                        help="Use up to this many direct road-graph neighbors per node")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_graph(path: Path, sensor_count: int, max_neighbors: int):
    adjacency: list[dict[int, float]] = [dict() for _ in range(sensor_count)]
    directed_edges: list[tuple[int, int, float]] = []
    directed_rows = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"from", "to", "cost"}.issubset(reader.fieldnames or []):
            raise ValueError("distance.csv needs from,to,cost columns")
        for row in reader:
            source, target, cost = int(row["from"]), int(row["to"]), float(row["cost"])
            directed_rows += 1
            if not (0 <= source < sensor_count and 0 <= target < sensor_count):
                raise ValueError(f"Graph edge {source}->{target} is outside 0..{sensor_count - 1}")
            if source == target or not np.isfinite(cost) or cost < 0:
                continue
            directed_edges.append((source, target, cost))
            adjacency[source][target] = min(cost, adjacency[source].get(target, float("inf")))
            adjacency[target][source] = min(cost, adjacency[target].get(source, float("inf")))

    neighbors: list[np.ndarray] = []
    costs: list[np.ndarray] = []
    for node, edges in enumerate(adjacency):
        ordered = sorted(edges.items(), key=lambda item: item[1])[:max_neighbors]
        if not ordered:
            raise ValueError(f"Sensor index {node} has no graph neighbors")
        neighbors.append(np.asarray([other for other, _ in ordered], dtype=np.int32))
        costs.append(np.asarray([cost for _, cost in ordered], dtype=np.float32))
    degree = np.asarray([len(node_edges) for node_edges in adjacency], dtype=np.int32)
    return neighbors, costs, degree, directed_rows, directed_edges


def read_location_match(path: Path, sensor_count: int) -> dict[int, str]:
    mapping: dict[int, str] = {}
    if not path.exists():
        return mapping
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"sensor_index", "pems_station_id"}.issubset(reader.fieldnames or []):
            return mapping
        for row in reader:
            index = int(row["sensor_index"])
            if 0 <= index < sensor_count:
                mapping[index] = row["pems_station_id"]
    return mapping


def build_events(flow: np.ndarray, neighbors: list[np.ndarray], costs: list[np.ndarray],
                 context: int, calibration_end: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    node_ids = np.arange(flow.shape[1], dtype=np.int32)
    rng.shuffle(node_ids)
    gap_plan = np.resize(np.asarray(GAP_LENGTHS, dtype=np.int32), len(node_ids))
    rng.shuffle(gap_plan)
    events: list[dict] = []
    for node, gap in zip(node_ids, gap_plan, strict=True):
        series = flow[:, node]
        starts = valid_starts(series, int(gap), context, calibration_end + context)
        if not len(starts):
            raise RuntimeError(f"No valid hidden interval for sensor index {node}, length {gap}")
        start = int(rng.choice(starts))
        neighbor_ids = neighbors[int(node)]
        events.append({
            "sensor_index": int(node),
            "gap": int(gap),
            "start": start,
            "truth": series[start:start + gap].astype(np.float32, copy=True),
            "left": series[start - context:start].astype(np.float32, copy=True),
            "right": series[start + gap:start + gap + context].astype(np.float32, copy=True),
            "neighbor_ids": neighbor_ids.copy(),
            "neighbor_costs": costs[int(node)].astype(np.float64, copy=True),
        })
    return events


def learn_edge_lag(flow: np.ndarray, source: int, target: int,
                   calibration_end: int, max_lag: int = 3) -> int:
    """Choose the source-to-target delay using calibration-period correlation."""
    best_lag = 0
    best_correlation = -np.inf
    for lag in range(max_lag + 1):
        x = flow[:calibration_end - lag or None, source]
        y = flow[lag:calibration_end, target]
        if len(x) < 20 or np.std(x) < 1e-6 or np.std(y) < 1e-6:
            continue
        correlation = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(correlation) and correlation > best_correlation:
            best_correlation = correlation
            best_lag = lag
    return best_lag


def fit_conservation_side(flow: np.ndarray, node: int, edges: list[dict],
                          side: str, calibration_end: int) -> dict | None:
    """Fit nonnegative per-link contributions for an inbound/outbound flow sum."""
    if not edges:
        return None
    max_lag = max(edge["lag"] for edge in edges)
    if side == "incoming":
        times = np.arange(max_lag, calibration_end, dtype=np.int64)
        columns = [flow[times - edge["lag"], edge["source"]] for edge in edges]
    else:
        times = np.arange(0, calibration_end - max_lag, dtype=np.int64)
        columns = [flow[times + edge["lag"], edge["target"]] for edge in edges]
    if len(times) < 100:
        return None
    design = np.column_stack(columns).astype(np.float64)
    target_values = flow[times, node].astype(np.float64)
    valid = np.isfinite(target_values) & np.isfinite(design).all(axis=1)
    if int(valid.sum()) < 100:
        return None
    coefficients, _ = nnls(design[valid], target_values[valid], maxiter=max(100, 20 * len(edges)))
    fitted = design[valid] @ coefficients
    rmse = float(np.sqrt(np.mean((fitted - target_values[valid]) ** 2)))
    return {"side": side, "edges": edges, "coefficients": coefficients,
            "rmse": rmse, "training_points": int(valid.sum())}


def fit_flow_conservation(flow: np.ndarray, directed_edges: list[tuple[int, int, float]],
                          calibration_end: int) -> tuple[list[dict], Counter]:
    """Fit upstream and downstream conservation equations using only early data."""
    edges: list[dict] = []
    for source, target, cost in directed_edges:
        edges.append({
            "source": source,
            "target": target,
            "cost": cost,
            "lag": learn_edge_lag(flow, source, target, calibration_end),
        })
    models: list[dict] = []
    for node in range(flow.shape[1]):
        incoming = [edge for edge in edges if edge["target"] == node]
        outgoing = [edge for edge in edges if edge["source"] == node]
        models.append({
            "incoming": fit_conservation_side(flow, node, incoming, "incoming", calibration_end),
            "outgoing": fit_conservation_side(flow, node, outgoing, "outgoing", calibration_end),
        })
    return models, Counter(edge["lag"] for edge in edges)


def predict_conservation_side(flow: np.ndarray, node: int, side_model: dict | None,
                              start: int, end: int, excluded_nodes: set[int]) -> tuple[np.ndarray, float] | None:
    if side_model is None:
        return None
    edges = side_model["edges"]
    if side_model["side"] == "incoming":
        if any(edge["source"] in excluded_nodes for edge in edges):
            return None
        columns = [flow[np.arange(start, end) - edge["lag"], edge["source"]] for edge in edges]
    else:
        if any(edge["target"] in excluded_nodes for edge in edges):
            return None
        columns = [flow[np.arange(start, end) + edge["lag"], edge["target"]] for edge in edges]
    design = np.column_stack(columns).astype(np.float64)
    if not np.isfinite(design).all():
        return None
    prediction = design @ side_model["coefficients"]
    confidence = 1.0 / max(side_model["rmse"] ** 2, 1.0)
    return np.maximum(prediction, 0.0).astype(np.float32), confidence


def predict_flow_conservation(flow: np.ndarray, node: int, start: int, end: int,
                              model: dict, excluded_nodes: set[int] | None = None,
                              causal: bool = False) -> np.ndarray:
    """Estimate flow as the calibrated sum of multiple inbound/outbound links."""
    excluded_nodes = excluded_nodes or set()
    sides = [model["incoming"]]
    if not causal:
        sides.append(model["outgoing"])
    predictions = [predict_conservation_side(flow, node, side, start, end, excluded_nodes)
                   for side in sides]
    predictions = [item for item in predictions if item is not None]
    if not predictions:
        return np.full(end - start, np.nan, dtype=np.float32)
    weights = np.asarray([item[1] for item in predictions], dtype=np.float64)
    values = np.asarray([item[0] for item in predictions], dtype=np.float64)
    return np.average(values, axis=0, weights=weights).astype(np.float32)


def score_events(flow: np.ndarray, events: list[dict], chrono_forward: list[np.ndarray],
                 chrono_two_sided: list[np.ndarray], calibration_end: int,
                 max_neighbors: int, conservation_models: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int, str], list[dict]] = {}
    for i, event in enumerate(events):
        node = event["sensor_index"]
        start = event["start"]
        end = start + event["gap"]
        target = flow[:, node]
        neighbor_ids = event["neighbor_ids"]
        neighbors = np.asarray([flow[:, neighbor] for neighbor in neighbor_ids])
        neighbor_gap = neighbors[:, start:end]
        calibration = [fit_linear_calibration(target, series, calibration_end)
                       for series in neighbors]
        scale = max(float(np.mean(target[:calibration_end])), 1.0)
        regional_excluded = set(int(value) for value in neighbor_ids[:min(2, max_neighbors)])

        predictions = {
            "chronos2_forward": chrono_forward[i],
            "chronos2_two_sided": chrono_two_sided[i],
            "graph_distance_weighted": graph_prediction(
                neighbor_gap, event["neighbor_costs"],
            ),
            "graph_calibrated": graph_prediction(
                neighbor_gap, event["neighbor_costs"], calibrations=calibration,
            ),
            "graph_distance_weighted_regional_outage": graph_prediction(
                neighbor_gap, event["neighbor_costs"], excluded=min(2, max_neighbors),
            ),
            "graph_calibrated_regional_outage": graph_prediction(
                neighbor_gap, event["neighbor_costs"], excluded=min(2, max_neighbors),
                calibrations=calibration,
            ),
            "flow_conservation_multinode": predict_flow_conservation(
                flow, node, start, end, conservation_models[node],
            ),
            "flow_conservation_multinode_causal": predict_flow_conservation(
                flow, node, start, end, conservation_models[node], causal=True,
            ),
            "flow_conservation_multinode_regional_outage": predict_flow_conservation(
                flow, node, start, end, conservation_models[node],
                excluded_nodes=regional_excluded,
            ),
        }
        scenario_methods = {
            "isolated_sensor": (
                "chronos2_forward", "chronos2_two_sided", "graph_distance_weighted",
                "graph_calibrated", "flow_conservation_multinode",
                "flow_conservation_multinode_causal",
            ),
            "regional_outage": (
                "chronos2_forward", "chronos2_two_sided",
                "graph_distance_weighted_regional_outage",
                "graph_calibrated_regional_outage", "flow_conservation_multinode_regional_outage",
            ),
        }
        for scenario, methods in scenario_methods.items():
            for method in methods:
                key = (scenario, event["gap"], method)
                groups.setdefault(key, []).append({
                    "truth": event["truth"], "prediction": predictions[method], "scale": scale,
                })

    rows: list[dict] = []
    for (scenario, gap, method), values in sorted(groups.items()):
        rows.append({"scenario": scenario, "gap_steps": gap, **summarize(values), "method": method})
    for scenario in ("isolated_sensor", "regional_outage"):
        methods = sorted({row["method"] for row in rows if row["scenario"] == scenario})
        for method in methods:
            all_values = [entry for (s, _gap, m), values in groups.items()
                          if s == scenario and m == method for entry in values]
            rows.append({"scenario": scenario, "gap_steps": "all", **summarize(all_values), "method": method})
    return rows


def write_report(path: Path, metadata: dict, rows: list[dict]) -> None:
    def fmt(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}"

    lines = [
        "# PEMS04 flow-preserving imputation benchmark",
        "",
        f"Tested all {metadata['sensor_count']} sensor indices with one hidden flow interval each "
        f"({metadata['total_gap_blocks']} blocks total). MAE uses the dataset's five-minute flow units; lower is better.",
        "",
        "## Isolated sensor gaps",
        "",
        "| Hidden gap | Best method | MAE | Multi-node conservation (offline): MAE / coverage | Multi-node conservation (causal): MAE / coverage | Chronos-2 two-sided MAE |",
        "|---|---|---:|---|---|---:|",
    ]
    gap_lengths = sorted({int(row["gap_steps"]) for row in rows if row["gap_steps"] != "all"})
    for gap in gap_lengths:
        isolated = [row for row in rows if row["scenario"] == "isolated_sensor" and row["gap_steps"] == gap]
        a = min(isolated, key=lambda row: row["mae"] if row["mae"] is not None else float("inf"))
        conservation = next(row for row in isolated if row["method"] == "flow_conservation_multinode")
        causal = next(row for row in isolated if row["method"] == "flow_conservation_multinode_causal")
        chronos = next(row for row in isolated if row["method"] == "chronos2_two_sided")
        lines.append(
            f"| {gap * FIVE_MINUTES_PER_STEP} min | {a['method']} | {fmt(a['mae'])} | "
            f"{fmt(conservation['mae'])} / {conservation['coverage_pct']:.1f}% | "
            f"{fmt(causal['mae'])} / {causal['coverage_pct']:.1f}% | {fmt(chronos['mae'])} |"
        )

    lines.extend([
        "",
        "## Neighbor outage stress test",
        "",
        "This hides the two closest direct graph neighbors during the target gap. Graph MAE is conditional on the values it could estimate; coverage is shown so partial results are not mistaken for complete predictions.",
        "",
        "| Hidden gap | Multi-node conservation: MAE / coverage | Calibrated graph: MAE / coverage | Chronos-2 two-sided MAE / coverage |",
        "|---|---|---|---|",
    ])
    for gap in gap_lengths:
        regional = [row for row in rows if row["scenario"] == "regional_outage" and row["gap_steps"] == gap]
        conservation = next(row for row in regional if row["method"] == "flow_conservation_multinode_regional_outage")
        graph = next(row for row in regional if row["method"] == "graph_calibrated_regional_outage")
        chronos = next(row for row in regional if row["method"] == "chronos2_two_sided")
        lines.append(
            f"| {gap * FIVE_MINUTES_PER_STEP} min | {fmt(conservation['mae'])} / {conservation['coverage_pct']:.1f}% | "
            f"{fmt(graph['mae'])} / {graph['coverage_pct']:.1f}% | {fmt(chronos['mae'])} / {chronos['coverage_pct']:.1f}% |"
        )

    isolated_graph = next(row for row in rows if row["scenario"] == "isolated_sensor"
                          and row["gap_steps"] == "all" and row["method"] == "graph_calibrated")
    isolated_chronos = next(row for row in rows if row["scenario"] == "isolated_sensor"
                            and row["gap_steps"] == "all" and row["method"] == "chronos2_two_sided")
    isolated_conservation = next(row for row in rows if row["scenario"] == "isolated_sensor"
                                 and row["gap_steps"] == "all" and row["method"] == "flow_conservation_multinode")
    isolated_causal = next(row for row in rows if row["scenario"] == "isolated_sensor"
                           and row["gap_steps"] == "all" and row["method"] == "flow_conservation_multinode_causal")
    regional_graph = next(row for row in rows if row["scenario"] == "regional_outage"
                          and row["gap_steps"] == "all" and row["method"] == "graph_calibrated_regional_outage")
    regional_conservation = next(row for row in rows if row["scenario"] == "regional_outage"
                                 and row["gap_steps"] == "all" and row["method"] == "flow_conservation_multinode_regional_outage")
    regional_chronos = next(row for row in rows if row["scenario"] == "regional_outage"
                            and row["gap_steps"] == "all" and row["method"] == "chronos2_two_sided")
    lines.extend([
        "",
        "## Pooled metrics",
        "",
        f"- Multi-node flow conservation, offline: MAE {fmt(isolated_conservation['mae'])}, "
        f"WAPE {fmt(isolated_conservation['wape_pct'])}%, coverage {isolated_conservation['coverage_pct']:.1f}%.",
        f"- Multi-node flow conservation, causal/upstream-only: MAE {fmt(isolated_causal['mae'])}, "
        f"WAPE {fmt(isolated_causal['wape_pct'])}%, coverage {isolated_causal['coverage_pct']:.1f}%.",
        f"- Calibrated single-neighbor consensus: MAE {fmt(isolated_graph['mae'])}, "
        f"WAPE {fmt(isolated_graph['wape_pct'])}%, coverage {isolated_graph['coverage_pct']:.1f}%.",
        f"- Two-sided Chronos-2: MAE {fmt(isolated_chronos['mae'])}, "
        f"WAPE {fmt(isolated_chronos['wape_pct'])}%, coverage {isolated_chronos['coverage_pct']:.1f}%.",
        f"- With two nearest neighbors unavailable, multi-node conservation MAE is {fmt(regional_conservation['mae'])} "
        f"on {regional_conservation['coverage_pct']:.1f}% of hidden values; calibrated graph is "
        f"{fmt(regional_graph['mae'])} / {regional_graph['coverage_pct']:.1f}% coverage; "
        f"two-sided Chronos-2 is {fmt(regional_chronos['mae'])} / {regional_chronos['coverage_pct']:.1f}%.",
        "- Pooled MAE is dominated by the 24- and 72-hour windows because MAE is computed per hidden value. "
        "Use the duration rows when choosing a method.",
        "",
        "## Setup",
        "",
        f"- NPZ shape: `{metadata['shape']}` (time, sensor, channel); channels: flow, occupancy, speed.",
        f"- All {metadata['sensor_count']} nodes (0–306) exist in the PEMS04 road-distance graph; "
        f"{metadata['coordinate_match_count']} have a station-ID coordinate match in `pems04_sensor_locations.csv`.",
        f"- Graph has {metadata['directed_edge_rows']} directed rows; neighbor baselines symmetrize them. "
        f"Unique neighbor degree: min {metadata['degree_min']}, median {metadata['degree_median']:.1f}, max {metadata['degree_max']}.",
        f"- Each sensor contributed one hidden interval. Gap lengths are balanced across sensors: {metadata['gap_minutes']} minutes.",
        f"- Context on each side: {metadata['context_steps']} steps (24 hours); graph calibration uses the first {metadata['calibration_days']} days.",
        "- The regional-outage case hides the two nearest direct graph neighbors during the target gap.",
        "- Flow conservation sums calibrated contributions from all incoming and outgoing directed links. Edge delays (0–3 five-minute steps) and nonnegative link weights are fitted on the first 14 days. The causal form uses incoming links only.",
        "- This is a data-calibrated flow-balance estimate, not a guaranteed physical conservation equation: `distance.csv` does not include turning ratios, lane counts, or ramp flows.",
        "- PEMS04 contains no natural nulls. These are synthetic masked holdouts; all original data remains unchanged.",
        "- The graph benchmark uses the complete 307-node `distance.csv` topology, not the partially coordinate-matched map subset.",
        "- Chronos-2 two-sided filling uses readings after the gap; use forward-only results for causal live imputation.",
        "",
        "## Reproduce",
        "",
        "```powershell",
        "python -m pip install -r requirements-imputation.txt",
        "python scripts/benchmark_pems04_imputation.py",
        "```",
        "",
        "Detailed per-method metrics are in `summary.csv`; benchmark metadata is in `benchmark.json`.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.data.is_file() or not args.distance.is_file():
        raise SystemExit("PEMS04 NPZ or distance.csv was not found")
    if args.context < 1 or args.calibration_days < 1 or args.max_neighbors < 1:
        raise SystemExit("context, calibration-days, and max-neighbors must be positive")

    with np.load(args.data, allow_pickle=False) as archive:
        if "data" not in archive.files:
            raise ValueError(f"Expected NPZ key 'data', got {archive.files}")
        tensor = np.asarray(archive["data"], dtype=np.float32)
    if tensor.ndim != 3 or tensor.shape[1] != SENSORS or tensor.shape[2] != len(CHANNEL_NAMES):
        raise ValueError(f"Expected [time, 307 sensors, 3 channels], got {tensor.shape}")
    if not np.isfinite(tensor).all():
        raise ValueError("PEMS04 has nonfinite values; this script expects a complete tensor for masking")

    flow = tensor[:, :, 0]
    neighbors, costs, degree, directed_rows, directed_edges = read_graph(
        args.distance, SENSORS, args.max_neighbors
    )
    locations = read_location_match(args.locations, SENSORS)
    calibration_end = args.calibration_days * 24 * 60 // FIVE_MINUTES_PER_STEP
    if calibration_end + 2 * args.context + max(GAP_LENGTHS) > len(flow):
        raise ValueError("Dataset is too short for the selected calibration, contexts, and gap lengths")

    events = build_events(flow, neighbors, costs, args.context, calibration_end, args.seed)
    counts = Counter(event["gap"] for event in events)
    conservation_models, edge_lags = fit_flow_conservation(flow, directed_edges, calibration_end)
    print(f"PEMS04: {len(flow):,} ticks x {flow.shape[1]} sensors; all three channels are finite.", flush=True)
    print(f"Road graph: {directed_rows} directed rows; {int((degree > 0).sum())}/{SENSORS} nodes connected; "
          f"degree median={float(np.median(degree)):.1f}.", flush=True)
    print(f"Prepared {len(events)} masked flow blocks across all 307 sensors; gap counts={dict(sorted(counts.items()))}.", flush=True)
    print(f"Fitted multi-node flow conservation; edge-delay steps: {dict(sorted(edge_lags.items()))}.", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline_start = time.time()
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
    model_load_seconds = time.time() - pipeline_start
    chrono_forward, chrono_two_sided = chronos_forecasts(pipeline, events, args.context)
    del pipeline
    print("Chronos-2 predictions complete; scoring flow conservation and graph methods...", flush=True)

    rows = score_events(flow, events, chrono_forward, chrono_two_sided,
                        calibration_end, args.max_neighbors, conservation_models)
    metadata = {
        "dataset": str(args.data),
        "shape": [int(value) for value in tensor.shape],
        "channels": list(CHANNEL_NAMES),
        "sensor_count": int(flow.shape[1]),
        "nonfinite_values_by_channel": [int((~np.isfinite(tensor[:, :, i])).sum()) for i in range(tensor.shape[2])],
        "coordinate_match_count": len(locations),
        "coordinate_unmatched_sensor_indices": sorted(set(range(SENSORS)) - set(locations)),
        "graph_file": str(args.distance),
        "directed_edge_rows": directed_rows,
        "unique_node_count": int((degree > 0).sum()),
        "degree_min": int(degree.min()),
        "degree_median": float(np.median(degree)),
        "degree_max": int(degree.max()),
        "max_neighbors_used": args.max_neighbors,
        "neighbor_baselines_symmetrized": True,
        "flow_conservation": {
            "directed_edges": len(directed_edges),
            "edge_lag_histogram_steps": {str(key): int(value) for key, value in sorted(edge_lags.items())},
            "edge_lag_max_steps": max(edge_lags) if edge_lags else 0,
            "edge_lag_selection": "maximum source-leading-target flow correlation over lags 0 to 3, fit on calibration period",
            "equation": "target flow is estimated from nonnegative least-squares sums of calibrated inbound and outbound link flows",
            "causal_variant": "uses inbound links only; it does not read values after the hidden interval",
            "calibration_days": args.calibration_days,
        },
        "gap_steps": list(GAP_LENGTHS),
        "gap_minutes": [int(gap * FIVE_MINUTES_PER_STEP) for gap in GAP_LENGTHS],
        "gap_block_counts": {str(key): int(value) for key, value in sorted(counts.items())},
        "total_gap_blocks": len(events),
        "all_sensor_indices_tested": sorted(int(event["sensor_index"]) for event in events),
        "context_steps": args.context,
        "calibration_days": args.calibration_days,
        "calibration_steps": calibration_end,
        "chronos_model": "amazon/chronos-2",
        "chronos_device": device,
        "chronos_model_load_seconds": round(model_load_seconds, 2),
        "graph_strategy": "undirected symmetrization of PEMS04 distance.csv; inverse-cost weighted direct neighbors",
        "calibrated_graph_strategy": "per-neighbor nonnegative OLS fit from first 14 days, then inverse-cost weighted predictions",
        "regional_outage_strategy": "exclude the two closest direct graph neighbors during each hidden gap",
        "metrics": {
            "mae": "mean absolute error in five-minute flow-count units",
            "rmse": "root mean squared error in five-minute flow-count units",
            "wape_pct": "sum absolute error / sum absolute ground truth",
            "normalized_mae_pct": "MAE normalized by each sensor's first-14-day mean flow",
            "coverage_pct": "fraction of hidden values receiving a prediction",
        },
        "limitations": [
            "The PEMS04 tensor has no natural null values; evaluation uses synthetic hidden intervals.",
            "The gaps are balanced by duration, not weighted to a real missingness distribution.",
            "Chronos-2 two-sided interpolation uses future readings; it is not causal for live use.",
            "Flow conservation assumes the directed distance graph follows traffic direction; ramps and detector lane differences can violate exact conservation.",
        ],
        "summary": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    summary_path = args.output_dir / "summary.csv"
    columns = ["scenario", "gap_steps", "blocks", "points", "coverage_pct", "mae", "rmse",
               "wape_pct", "normalized_mae_pct", "method"]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    write_report(args.output_dir / "report.md", metadata, rows)

    print(f"Chronos-2 device: {device}; coordinate matches: {len(locations)}/{SENSORS}; "
          f"tested target nodes: {len(events)}/{SENSORS}.")
    print(f"{'Scenario':<19} {'Method':<42} {'MAE':>9} {'RMSE':>9} {'WAPE':>9} {'Coverage':>10}")
    for row in sorted((r for r in rows if r["gap_steps"] == "all"),
                      key=lambda r: (r["scenario"], float("inf") if r["mae"] is None else r["mae"])):
        mae = "—" if row["mae"] is None else f"{row['mae']:.3f}"
        rmse = "—" if row["rmse"] is None else f"{row['rmse']:.3f}"
        wape = "—" if row["wape_pct"] is None else f"{row['wape_pct']:.2f}%"
        print(f"{row['scenario']:<19} {row['method']:<42} {mae:>9} {rmse:>9} {wape:>9} {row['coverage_pct']:>9.2f}%")
    print(f"\nReport: {args.output_dir / 'report.md'}")
    print(f"Detailed metrics: {summary_path}")


if __name__ == "__main__":
    main()
