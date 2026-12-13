"""Evaluate a causal, map-constrained flow balance model on CA-HIS holdouts.

The model uses directed OSM sensor routes and lane-share priors at splits. A
past-only net-flow residual accounts for unobserved ramps, exits, and storage.
It reads the same masked events as the OSM graph comparison benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from benchmark_ca_pems04_imputation import (
    DEFAULT_LOCATIONS,
    load_ca_flow,
    read_locations,
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOPOLOGY = ROOT / "data/geo/pems04_flow_topology_edges.csv"
DEFAULT_TOPOLOGY_SUMMARY = ROOT / "data/geo/pems04_flow_topology_summary.json"
DEFAULT_EVENTS = ROOT / "artifacts/ca_pems04_osm_graph_comparison/event_manifest.csv"
DEFAULT_BASELINE = ROOT / "artifacts/ca_pems04_osm_graph_comparison/summary.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/ca_pems04_flow_conservation"
METHOD = "osm_lane_flow_conservation_rolling"
INCREMENTAL_METHOD = "osm_lane_incremental_conservation"
FIVE_MINUTES_PER_STEP = 5
TIME_BINS = (
    ("overnight_00_06", 0, 6),
    ("morning_peak_06_10", 6, 10),
    ("daytime_10_16", 10, 16),
    ("evening_peak_16_20", 16, 20),
    ("night_20_24", 20, 24),
)
BASELINE_METHODS = {
    "chronos2_forward_only",
    "pems04_graph_neighbors_rolling",
    "pems04_multinode_balance_rolling",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5", type=Path, required=True,
                        help="Extracted ca_his_raw_2017.h5")
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS)
    parser.add_argument("--topology-edges", type=Path, default=DEFAULT_TOPOLOGY)
    parser.add_argument("--topology-summary", type=Path, default=DEFAULT_TOPOLOGY_SUMMARY)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS,
                        help="Existing holdout manifest to ensure a fair comparison")
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--coverage-threshold", type=float, default=0.999)
    parser.add_argument("--window-days", type=int, default=28)
    parser.add_argument("--max-lag", type=int, default=6,
                        help="Largest source-flow lag, in five-minute steps")
    parser.add_argument("--residual-shrinkage", type=float, default=12.0,
                        help="Prior sample count for shrinking hourly net-flow residuals")
    return parser.parse_args()


def read_time_axis(path: Path, expected_length: int) -> np.ndarray:
    with h5py.File(path, "r") as store:
        if "t/axis1" not in store:
            raise ValueError("Expected the CA-HIS HDF5 timestamp axis t/axis1")
        time_ns = np.asarray(store["t/axis1"][:], dtype=np.int64)
    if len(time_ns) != expected_length:
        raise ValueError(f"Timestamp count {len(time_ns)} does not match data length {expected_length}")
    if len(time_ns) > 1 and not np.all(np.diff(time_ns) == 5 * 60 * 1_000_000_000):
        raise ValueError("CA-HIS timestamps are not a regular five-minute sequence")
    return time_ns


def calendar_keys(time_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stamps = time_ns.astype("datetime64[ns]")
    hours = (stamps.astype("datetime64[h]").astype(np.int64) % 24).astype(np.int8)
    days = stamps.astype("datetime64[D]").astype(np.int64)
    weekdays = ((days + 3) % 7).astype(np.int8)
    day_types = np.where(weekdays >= 5, 1, 0).astype(np.int8)
    quarters = ((stamps.astype("datetime64[M]").astype(np.int64) % 12) // 3 + 1).astype(np.int8)
    return hours, day_types, quarters, stamps


def load_topology(path: Path, usable_nodes: set[int]) -> tuple[list[list[dict]], dict]:
    upstream: dict[int, list[dict]] = defaultdict(list)
    kept, dropped_unmapped = 0, 0
    lane_share_known = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"from_sensor", "to_sensor", "route_distance_m", "lane_share_prior", "lane_share_known"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Topology file needs columns: {sorted(required)}")
        for row in reader:
            source, target = int(row["from_sensor"]), int(row["to_sensor"])
            if source not in usable_nodes or target not in usable_nodes:
                dropped_unmapped += 1
                continue
            share = float(row["lane_share_prior"])
            if not math.isfinite(share) or share <= 0:
                continue
            candidate = {
                "source": source,
                "target": target,
                "lane_share": min(share, 1.0),
                "lane_share_known": row["lane_share_known"].strip().lower() == "true",
                "route_distance_m": float(row["route_distance_m"]),
                "route_class": row.get("route_class", ""),
                "upstream_route": row.get("upstream_route", ""),
                "upstream_direction": row.get("upstream_direction", ""),
                "downstream_route": row.get("downstream_route", ""),
                "downstream_direction": row.get("downstream_direction", ""),
                "split_count": int(float(row.get("split_count", 0) or 0)),
                "merge_count": int(float(row.get("merge_count", 0) or 0)),
                "last_split_distance_to_target_m": float(
                    row.get("last_split_distance_to_target_m") or "inf"
                ),
            }
            upstream[target].append(candidate)
            kept += 1
            lane_share_known += int(candidate["lane_share_known"])

    result: list[list[dict]] = [[] for _ in range(307)]
    for target, candidates in upstream.items():
        result[target] = sorted(
            candidates,
            key=lambda item: (item["route_distance_m"], item["source"]),
        )
    metadata = {
        "topology_routes_total": kept + dropped_unmapped,
        "topology_routes_with_usable_ca_his_sources_and_targets": kept,
        "topology_routes_dropped_unmapped_or_low_coverage": dropped_unmapped,
        "targets_with_upstream_approach": sum(bool(result[node]) for node in usable_nodes),
        "upstream_route_count_median": float(np.median([len(result[node]) for node in usable_nodes])) if usable_nodes else 0.0,
        "lane_share_known_routes": lane_share_known,
        "lane_share_known_pct": 100.0 * lane_share_known / kept if kept else 0.0,
    }
    return result, metadata


def select_lag(flow: np.ndarray, target: int, source: int,
               train_start: int, train_end: int, max_lag: int) -> dict | None:
    """Choose a directed travel lag by positive past-window correlation."""
    if train_end - train_start <= max_lag + 100:
        return None
    times = np.arange(train_start + max_lag, train_end, dtype=np.int64)
    y_all = flow[times, target]
    best: tuple[float, int] | None = None
    for lag in range(1, max_lag + 1):
        x_all = flow[times - lag, source]
        valid = np.isfinite(x_all) & np.isfinite(y_all)
        if int(valid.sum()) < max(100, int(0.8 * len(times))):
            continue
        x, y = x_all[valid].astype(np.float64), y_all[valid].astype(np.float64)
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(corr) and corr > 0 and (best is None or corr > best[0]):
            best = (corr, lag)
    if best is None:
        return None
    return {"source": source, "lag": best[1], "correlation": best[0]}


def fit_balance(flow: np.ndarray, target: int, candidates: list[dict],
                train_start: int, train_end: int, max_lag: int,
                hours: np.ndarray, day_types: np.ndarray,
                shrinkage: float) -> tuple[list[dict], float, dict, int]:
    """Fit route lags and a trailing, calendar-conditioned net-flow term."""
    relations = []
    for candidate in candidates:
        relation = select_lag(
            flow, target, int(candidate["source"]), train_start, train_end, max_lag,
        )
        if relation is not None:
            relations.append({**candidate, **relation})
    if not relations:
        return [], 0.0, {}, 0

    times = np.arange(train_start + max_lag, train_end, dtype=np.int64)
    total_inflow = np.zeros(len(times), dtype=np.float64)
    complete = np.isfinite(flow[times, target])
    for relation in relations:
        source_values = flow[times - int(relation["lag"]), int(relation["source"])]
        complete &= np.isfinite(source_values)
        total_inflow += float(relation["lane_share"]) * np.nan_to_num(source_values, nan=0.0)
    residual = flow[times, target].astype(np.float64) - total_inflow
    complete &= np.isfinite(residual)
    if int(complete.sum()) < max(100, 50 * len(relations)):
        return relations, 0.0, {}, int(complete.sum())

    valid_times = times[complete]
    valid_residual = residual[complete]
    global_residual = float(np.median(valid_residual))
    residual_by_calendar: dict[tuple[int, int], float] = {}
    for day_type in (0, 1):
        for hour in range(24):
            select = (day_types[valid_times] == day_type) & (hours[valid_times] == hour)
            values = valid_residual[select]
            if len(values) == 0:
                continue
            local = float(np.median(values))
            weight = len(values) / (len(values) + max(shrinkage, 0.0))
            residual_by_calendar[(day_type, hour)] = (
                weight * local + (1.0 - weight) * global_residual
            )
    return relations, global_residual, residual_by_calendar, int(complete.sum())


def predict_balance(flow: np.ndarray, target: int, start: int, end: int,
                    relations: list[dict], global_residual: float,
                    residual_by_calendar: dict[tuple[int, int], float],
                    hours: np.ndarray, day_types: np.ndarray) -> np.ndarray:
    if not relations:
        return np.full(end - start, np.nan, dtype=np.float32)
    times = np.arange(start, end, dtype=np.int64)
    values = np.zeros(len(times), dtype=np.float64)
    complete = np.ones(len(times), dtype=bool)
    for relation in relations:
        source_times = times - int(relation["lag"])
        if np.any(source_times >= times):
            raise AssertionError("Causality violation: source flow is not strictly in the past")
        source_values = flow[source_times, int(relation["source"])]
        complete &= np.isfinite(source_values)
        values += float(relation["lane_share"]) * np.nan_to_num(source_values, nan=0.0)
    residuals = np.asarray([
        residual_by_calendar.get((int(day_types[t]), int(hours[t])), global_residual)
        for t in times
    ], dtype=np.float64)
    values[complete] += residuals[complete]
    result = np.full(len(times), np.nan, dtype=np.float32)
    result[complete] = np.maximum(values[complete], 0.0).astype(np.float32)
    return result


def fit_incremental_residual(flow: np.ndarray, target: int, relations: list[dict],
                             train_start: int, train_end: int, max_lag: int,
                             hours: np.ndarray, day_types: np.ndarray,
                             shrinkage: float) -> tuple[float, dict, int]:
    """Calibrate changes in unobserved net flow, using past adjacent pairs only."""
    if not relations:
        return 0.0, {}, 0
    first = train_start + max_lag + 1
    times = np.arange(first, train_end, dtype=np.int64)
    if len(times) == 0:
        return 0.0, {}, 0
    flow_change = flow[times, target].astype(np.float64) - flow[times - 1, target].astype(np.float64)
    route_change = np.zeros(len(times), dtype=np.float64)
    complete = np.isfinite(flow_change)
    for relation in relations:
        source_times = times - int(relation["lag"])
        previous_times = source_times - 1
        values_now = flow[source_times, int(relation["source"])].astype(np.float64)
        values_before = flow[previous_times, int(relation["source"])].astype(np.float64)
        complete &= np.isfinite(values_now) & np.isfinite(values_before)
        route_change += float(relation["lane_share"]) * (values_now - values_before)
    residual = flow_change - route_change
    complete &= np.isfinite(residual)
    if int(complete.sum()) < max(100, 50 * len(relations)):
        return 0.0, {}, int(complete.sum())

    valid_times = times[complete]
    valid_residual = residual[complete]
    global_residual = float(np.median(valid_residual))
    by_calendar: dict[tuple[int, int], float] = {}
    for day_type in (0, 1):
        for hour in range(24):
            selected = (day_types[valid_times] == day_type) & (hours[valid_times] == hour)
            values = valid_residual[selected]
            if len(values) == 0:
                continue
            local = float(np.median(values))
            weight = len(values) / (len(values) + max(shrinkage, 0.0))
            by_calendar[(day_type, hour)] = weight * local + (1.0 - weight) * global_residual
    return global_residual, by_calendar, int(complete.sum())


def predict_incremental(flow: np.ndarray, target: int, start: int, end: int,
                        relations: list[dict], global_increment: float,
                        increment_by_calendar: dict[tuple[int, int], float],
                        hours: np.ndarray, day_types: np.ndarray) -> np.ndarray:
    """Propagate upstream flow changes from the last observed target value."""
    if not relations:
        return np.full(end - start, np.nan, dtype=np.float32)
    times = np.arange(start, end, dtype=np.int64)
    values = np.zeros(len(times), dtype=np.float64)
    baseline_value = 0.0
    complete = np.ones(len(times), dtype=bool)
    baseline_complete = True
    baseline_time = start - 1
    for relation in relations:
        lag = int(relation["lag"])
        source = int(relation["source"])
        source_times = times - lag
        if np.any(source_times >= times) or baseline_time - lag < 0:
            raise AssertionError("Causality violation: source flow is not strictly in the past")
        source_values = flow[source_times, source].astype(np.float64)
        baseline_source = float(flow[baseline_time - lag, source])
        complete &= np.isfinite(source_values)
        baseline_complete &= math.isfinite(baseline_source)
        share = float(relation["lane_share"])
        values += share * np.nan_to_num(source_values, nan=0.0)
        baseline_value += share * (baseline_source if math.isfinite(baseline_source) else 0.0)
    increments = np.asarray([
        increment_by_calendar.get((int(day_types[t]), int(hours[t])), global_increment)
        for t in times
    ], dtype=np.float64)
    result = np.full(len(times), np.nan, dtype=np.float32)
    if not baseline_complete:
        return result
    last_observed = float(flow[baseline_time, target])
    complete &= math.isfinite(last_observed)
    result[complete] = np.maximum(
        last_observed + values[complete] - baseline_value + increments[complete], 0.0,
    ).astype(np.float32)
    return result


def carry_forward(prediction: np.ndarray, target: np.ndarray, start: int) -> tuple[np.ndarray, int]:
    result = np.asarray(prediction, dtype=np.float32).copy()
    last = float(target[start - 1])
    fallback_count = 0
    for i in range(len(result)):
        if np.isfinite(result[i]):
            last = float(result[i])
        else:
            result[i] = last
            fallback_count += 1
    return result, fallback_count


def metric_row(events: list[dict], predictions: list[np.ndarray],
               model_predictions: list[np.ndarray], slice_type: str,
               slice_name: str, method: str) -> dict:
    truth = np.concatenate([event["truth"] for event in events])
    pred = np.concatenate(predictions)
    raw_pred = np.concatenate(model_predictions)
    scales = np.concatenate([
        np.full(len(event["truth"]), event["scale"], dtype=np.float64)
        for event in events
    ])
    valid = np.isfinite(truth) & np.isfinite(pred)
    error = np.abs(pred[valid] - truth[valid])
    resolved_truth = truth[valid]
    resolved_scale = scales[valid]
    total_points = len(truth)
    return {
        "graph_variant": "osm_flow_topology",
        "slice_type": slice_type,
        "slice": slice_name,
        "blocks": len(events),
        "points": total_points,
        "coverage_pct": 100.0 * int(valid.sum()) / total_points if total_points else 0.0,
        "mae": float(error.mean()) if len(error) else None,
        "rmse": float(np.sqrt(np.mean((pred[valid] - resolved_truth) ** 2))) if len(error) else None,
        "wape_pct": 100.0 * float(error.sum()) / max(float(np.abs(resolved_truth).sum()), 1e-9) if len(error) else None,
        "normalized_mae_pct": 100.0 * float(np.mean(error / np.maximum(resolved_scale, 1.0))) if len(error) else None,
        "model_coverage_pct": 100.0 * float(np.isfinite(raw_pred).sum()) / total_points if total_points else 0.0,
        "fallback_pct": 100.0 * float((~np.isfinite(raw_pred)).sum()) / total_points if total_points else 0.0,
        "method": method,
    }


def add_baseline_rows(baseline_path: Path, rows: list[dict]) -> list[dict]:
    with baseline_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("graph_variant") != "distance_csv" or row.get("method") not in BASELINE_METHODS:
                continue
            rows.append({
                key: row.get(key, "") for key in (
                    "graph_variant", "slice_type", "slice", "blocks", "points", "coverage_pct",
                    "mae", "rmse", "wape_pct", "normalized_mae_pct", "model_coverage_pct",
                    "fallback_pct", "method",
                )
            })
    return rows


def write_report(path: Path, metadata: dict, rows: list[dict]) -> None:
    def table(slice_type: str, heading: str, order: list[str] | None = None) -> list[str]:
        selected = [row for row in rows if row["slice_type"] == slice_type]
        if order:
            rank = {value: i for i, value in enumerate(order)}
            selected.sort(key=lambda row: (rank.get(row["slice"], 999), row["method"]))
        else:
            selected.sort(key=lambda row: (row["slice"], row["method"]))
        lines = [
            f"## {heading}", "",
            "| Graph | Slice | Method | MAE | WAPE | Normalized MAE | Model coverage | Fallback |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in selected:
            fmt = lambda value, suffix="": "—" if value in (None, "") else f"{float(value):.2f}{suffix}"
            lines.append(
                f"| {row['graph_variant']} | {row['slice']} | {row['method']} | "
                f"{fmt(row['mae'])} | {fmt(row['wape_pct'], '%')} | "
                f"{fmt(row['normalized_mae_pct'], '%')} | "
                f"{fmt(row['model_coverage_pct'], '%')} | {fmt(row['fallback_pct'], '%')} |"
            )
        lines.append("")
        return lines

    overall = {
        row["method"]: row for row in rows
        if row["slice_type"] == "overall" and row["slice"] == "all"
    }
    prior = overall.get("pems04_multinode_balance_rolling")
    comparisons = []
    for method, label in (
        (METHOD, "level conservation"),
        (INCREMENTAL_METHOD, "incremental conservation"),
    ):
        physical = overall.get(method)
        if prior and physical and prior["mae"] not in (None, "") and physical["mae"] not in (None, ""):
            mae_delta = float(physical["mae"]) - float(prior["mae"])
            wape_delta = float(physical["wape_pct"]) - float(prior["wape_pct"])
            comparisons.append(
                f"Compared with previous rolling multi-node balance, {label} changes "
                f"MAE by {mae_delta:+.3f} and WAPE by {wape_delta:+.3f} percentage points."
            )
    lines = [
        "# OSM lane flow-conservation benchmark", "",
        f"Evaluated {metadata['evaluation_blocks']} masked events and "
        f"{metadata['evaluation_points']:,} missing observations on the same holdout set "
        "used by the previous CA-HIS/PEMS04 comparison.", "",
        f"The map has directed routes for {metadata['topology']['targets_with_upstream_approach']} "
        f"targets; {metadata['topology']['topology_routes_with_usable_ca_his_sources_and_targets']} "
        f"routes connect sensors with reliable CA-HIS data. Lane shares are explicitly known "
        f"for {metadata['topology']['lane_share_known_routes']} mapped routes "
        f"({metadata['topology']['lane_share_known_pct']:.1f}%).", "",
        "## Model", "",
        "Two causal formulations are evaluated. The level form is "
        "`max(0, Σ_i s_ij Q_i(t − lag_i) + R̂_j(hour, day type))`. "
        "Each upstream route i contributes its measured flow multiplied by the OSM lane-share "
        "prior at the last mapped split within 5 km of j; routes without a nearby split use "
        "share 1. The directed lag is selected from 1–6 five-minute steps using only the "
        "preceding 28 days.", "",
        "`R̂` is a past-only net-flow closure term: the median difference between the target "
        "flow and lane-weighted upstream sum in the rolling window, calibrated by hour and "
        "weekday/weekend with shrinkage to the window-wide median. It represents unobserved "
        "ramps, exits, queues/storage changes, and imperfect lane priors. This makes the "
        "equation conservation-like with an explicit residual; it is not an exact closed-network "
        "conservation law because the map and sensor set do not cover every road entrance or exit.", "",
        "The incremental form starts from the last observed target value and adds the change "
        "in the lane-weighted upstream sum since that baseline, plus a past-only median "
        "correction for changes in net inflow. It is intended to reduce sensitivity to static "
        "offsets and overlapping routes while retaining the map-derived split shares.", "",
        "All upstream sensor values used for prediction are at least one five-minute step older "
        "than the imputed timestamp. If a required upstream series is unavailable, the score "
        "uses recursive persistence and reports that share as fallback.", "",
        "## Overall comparison", "",
        "The first three methods are copied from the previous benchmark summary; the new "
        "topology method is evaluated on its exact `distance_csv` event manifest.", "",
    ]
    lines.extend(comparisons)
    level = overall.get(METHOD)
    incremental = overall.get(INCREMENTAL_METHOD)
    graph_balance = overall.get("pems04_multinode_balance_rolling")
    if level and graph_balance and level["mae"] not in (None, "") and graph_balance["mae"] not in (None, ""):
        if float(level["mae"]) < float(graph_balance["mae"]):
            lines.append("The level-conservation formulation beats the previous multi-node baseline on MAE in this run.")
        else:
            lines.append("The level-conservation formulation does not beat the previous multi-node baseline on MAE in this run; its map-based route priors need better turn ratios or route de-duplication.")
    if incremental and level and incremental["mae"] not in (None, "") and level["mae"] not in (None, ""):
        if float(incremental["mae"]) < float(level["mae"]):
            lines.append("The incremental form improves overall MAE over the level form in this run.")
        else:
            lines.append("The incremental form accumulates upstream-change error over longer gaps in this run; the gap table shows where it stops helping.")
    lines.append("")
    lines.extend(table("overall", "Overall", ["all"]))
    lines.extend(table("gap", "By missing interval", ["5min", "10min", "20min", "45min", "120min", "360min", "720min", "1440min"]))
    lines.extend(table("time_of_day", "By time of day", [label for label, _, _ in TIME_BINS]))
    lines.extend(table("day_type", "By weekday/weekend", ["weekday", "weekend"]))
    lines.extend(table("quarter", "By quarter", ["Q1", "Q2", "Q3", "Q4"]))
    lines.extend([
        "## Reproducibility and limits", "",
        f"- Topology inputs: `{metadata['topology_file']}` and `{metadata['topology_summary_file']}`.",
        f"- Holdouts: `{metadata['events_file']}` (only `distance_csv` events are used).",
        f"- Calibration: trailing {metadata['window_days']} days; no target values at or after the gap start are used.",
        "- OSM lane tags can be incomplete or describe current roads rather than the 2017 collection period. Unknown split shares fall back to 1.",
        "- Route flow sensors are not guaranteed to be independent; overlapping routes and missing ramps can make a literal sum inaccurate. The residual closes the past-window mean/median balance but cannot recover unobserved instantaneous flows.",
        "- This is a masked imputation test on reliable mapped nodes, not evidence that the flow equation forecasts unmasked network conditions without calibration.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    for path in (args.input_h5, args.locations, args.topology_edges, args.topology_summary,
                 args.events, args.baseline_summary):
        if not path.is_file():
            raise SystemExit(f"Required input does not exist: {path}")
    if not 0 < args.coverage_threshold <= 1 or args.window_days < 1 or args.max_lag < 1:
        raise SystemExit("coverage threshold, window days, and max lag must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    locations = read_locations(args.locations)
    flow, load_metadata, _ = load_ca_flow(
        args.input_h5, locations, args.coverage_threshold,
    )
    usable_nodes = {
        node for node in locations
        if np.isfinite(flow[:, node]).mean() >= args.coverage_threshold
    }
    time_ns = read_time_axis(args.input_h5, len(flow))
    hours, day_types, _, _ = calendar_keys(time_ns)
    topology, topology_metadata = load_topology(args.topology_edges, usable_nodes)
    window_steps = args.window_days * 24 * 60 // FIVE_MINUTES_PER_STEP
    by_timestamp = {int(value): index for index, value in enumerate(time_ns)}

    with args.events.open(newline="", encoding="utf-8-sig") as handle:
        manifest_rows = [row for row in csv.DictReader(handle) if row.get("graph_variant") == "distance_csv"]
    if not manifest_rows:
        raise ValueError("No distance_csv holdouts were found in the event manifest")

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    score_manifest: list[dict] = []
    started = time.time()
    for index, row in enumerate(manifest_rows, 1):
        target = int(row["pems04_node"])
        gap = int(row["gap_steps"])
        timestamp_ns = int(np.datetime64(row["start_timestamp"], "m").astype("datetime64[ns]").astype(np.int64))
        if timestamp_ns not in by_timestamp:
            raise ValueError(f"Holdout start timestamp not found in CA-HIS axis: {row['start_timestamp']}")
        start = by_timestamp[timestamp_ns]
        end = start + gap
        if target not in usable_nodes:
            raise ValueError(f"Holdout target {target} does not meet the CA-HIS coverage threshold")
        train_start = max(0, start - window_steps)
        if start - train_start != window_steps:
            raise ValueError(f"Holdout {row['start_timestamp']} lacks the full rolling history")
        if int(row.get("rolling_window_start_index", train_start)) != train_start:
            raise ValueError("Existing event manifest and requested rolling window do not match")

        relations, global_residual, residual_by_calendar, training_points = fit_balance(
            flow, target, topology[target], train_start, start, args.max_lag,
            hours, day_types, args.residual_shrinkage,
        )
        level_prediction = predict_balance(
            flow, target, start, end, relations, global_residual,
            residual_by_calendar, hours, day_types,
        )
        incremental_residual, incremental_by_calendar, incremental_training_points = fit_incremental_residual(
            flow, target, relations, train_start, start, args.max_lag,
            hours, day_types, args.residual_shrinkage,
        )
        incremental_prediction = predict_incremental(
            flow, target, start, end, relations, incremental_residual,
            incremental_by_calendar, hours, day_types,
        )
        level_final, level_fallback = carry_forward(level_prediction, flow[:, target], start)
        incremental_final, incremental_fallback = carry_forward(
            incremental_prediction, flow[:, target], start,
        )
        truth = flow[start:end, target].astype(np.float32)
        if not np.isfinite(truth).all():
            raise ValueError(f"Holdout target has naturally missing values: node={target}, start={row['start_timestamp']}")
        scale = max(float(np.nanmean(flow[train_start:start, target])), 1.0)
        slices = (
            ("overall", "all"),
            ("gap", f"{gap * FIVE_MINUTES_PER_STEP}min"),
            ("time_of_day", row["time_of_day"]),
            ("day_type", row["day_type"]),
            ("quarter", row["quarter"]),
            ("time_of_day_day_type", f"{row['time_of_day']}|{row['day_type']}"),
        )
        for method, raw, final in (
            (METHOD, level_prediction, level_final),
            (INCREMENTAL_METHOD, incremental_prediction, incremental_final),
        ):
            event = {
                "truth": truth,
                "prediction": final,
                "model_prediction": raw,
                "scale": scale,
                "gap": gap,
                "time_of_day": row["time_of_day"],
                "day_type": row["day_type"],
                "quarter": row["quarter"],
            }
            for slice_type, slice_name in slices:
                grouped[(slice_type, slice_name, method)].append(event)
        score_manifest.append({
            **row,
            "topology_upstream_routes": len(topology[target]),
            "fitted_upstream_routes": len(relations),
            "known_lane_share_routes": sum(bool(item["lane_share_known"]) for item in relations),
            "lane_share_weight_sum": round(sum(float(item["lane_share"]) for item in relations), 5),
            "source_lags_steps": ";".join(str(item["lag"]) for item in relations),
            "source_nodes": ";".join(str(item["source"]) for item in relations),
            "net_flow_residual_global": round(global_residual, 5),
            "residual_training_points": training_points,
            "level_model_fallback_points": level_fallback,
            "incremental_model_fallback_points": incremental_fallback,
            "incremental_residual_global": round(incremental_residual, 5),
            "incremental_residual_training_points": incremental_training_points,
            "normalization_flow_mean": scale,
            "prediction_source_times_strictly_before_target": True,
        })
        if index % 80 == 0 or index == len(manifest_rows):
            print(f"Scored {index}/{len(manifest_rows)} holdouts", flush=True)

    rows = []
    for (slice_type, slice_name, method), events in sorted(grouped.items()):
        rows.append(metric_row(
            events,
            [event["prediction"] for event in events],
            [event["model_prediction"] for event in events],
            slice_type, slice_name, method,
        ))
    add_baseline_rows(args.baseline_summary, rows)
    rows.sort(key=lambda row: (row["slice_type"], row["slice"], row["method"]))

    topology_summary = json.loads(args.topology_summary.read_text(encoding="utf-8"))
    metadata = {
        **load_metadata,
        "dataset": str(args.input_h5),
        "locations_file": str(args.locations),
        "topology_file": str(args.topology_edges),
        "topology_summary_file": str(args.topology_summary),
        "topology": {**topology_summary, **topology_metadata},
        "events_file": str(args.events),
        "evaluation_blocks": len(manifest_rows),
        "evaluation_points": int(sum(int(row["gap_steps"]) for row in manifest_rows)),
        "reliable_node_count": len(usable_nodes),
        "coverage_threshold": args.coverage_threshold,
        "window_days": args.window_days,
        "window_steps": window_steps,
        "max_lag_steps": args.max_lag,
        "residual_shrinkage_prior_points": args.residual_shrinkage,
        "methods": [METHOD, INCREMENTAL_METHOD],
        "causal": {
            "future_values_used_for_prediction": False,
            "source_flow_lags": f"1..{args.max_lag} five-minute steps",
            "calibration_window": "trailing window [gap_start-window, gap_start)",
            "split_shares": "OSM lane-share prior at the last mapped split within 5 km; 1 if unavailable",
            "net_flow_residual": "past-only median residual by hour and weekday/weekend, shrunk to trailing-window median",
            "fallback": "recursive persistence from last observed/imputed target value",
        },
        "elapsed_seconds": round(time.time() - started, 2),
        "summary": rows,
    }
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8",
    )
    columns = [
        "graph_variant", "slice_type", "slice", "blocks", "points", "coverage_pct", "mae",
        "rmse", "wape_pct", "normalized_mae_pct", "model_coverage_pct", "fallback_pct", "method",
    ]
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "event_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_manifest[0]))
        writer.writeheader()
        writer.writerows(score_manifest)
    write_report(args.output_dir / "report.md", metadata, rows)
    print(f"Report: {args.output_dir / 'report.md'}", flush=True)
    print(f"Metrics: {args.output_dir / 'summary.csv'}", flush=True)
    print(f"Event manifest: {args.output_dir / 'event_manifest.csv'}", flush=True)


if __name__ == "__main__":
    main()
