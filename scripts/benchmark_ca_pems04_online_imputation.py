"""Causal, rolling-window comparison of imputers on PEMS04 nodes in CA-HIS.

Only 307-node identities with a known PeMS station ID are joined to CA-HIS.
Every prediction uses target history before the gap, plus graph sensor values
strictly earlier than the timestamp being imputed. Event dates are stratified
by quarter, weekday/weekend, and time of day.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from chronos import Chronos2Pipeline
from scipy.optimize import nnls

from benchmark_ca_pems04_imputation import (
    DEFAULT_DISTANCE,
    DEFAULT_LOCATIONS,
    load_ca_flow,
    read_directed_edges,
    read_locations,
)
from benchmark_null_imputation import FIVE_MINUTES_PER_STEP, GAP_LENGTHS, summarize


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts/ca_pems04_online_imputation_benchmark"
SENSOR_COUNT = 307
TIME_BINS = (
    ("overnight_00_06", 0, 6),
    ("morning_peak_06_10", 6, 10),
    ("daytime_10_16", 10, 16),
    ("evening_peak_16_20", 16, 20),
    ("night_20_24", 20, 24),
)
METHODS = (
    "chronos2_forward_only",
    "pems04_graph_neighbors_rolling",
    "pems04_multinode_balance_rolling",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5", type=Path, required=True,
                        help="Extracted ca_his_raw_2017.h5")
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS)
    parser.add_argument("--distance", type=Path, default=DEFAULT_DISTANCE)
    parser.add_argument("--comparison-distance", type=Path, default=None,
                        help="Optional second graph file, scored on the exact same holdouts.")
    parser.add_argument("--comparison-name", default="osm_gated",
                        help="Label for --comparison-distance in result tables.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--coverage-threshold", type=float, default=0.999)
    parser.add_argument("--context", type=int, default=288,
                        help="Past-only Chronos context length in five-minute steps")
    parser.add_argument("--window-days", type=int, default=28,
                        help="Trailing calibration window, ending before each gap")
    parser.add_argument("--max-lag", type=int, default=6,
                        help="Maximum strictly-past graph lag in five-minute steps")
    parser.add_argument("--max-hops", type=int, default=2,
                        help="Include graph sensors this many edges away")
    parser.add_argument("--max-neighbors", type=int, default=8)
    parser.add_argument("--samples-per-stratum", type=int, default=2,
                        help="Blocks per gap x quarter x weekday/weekend x time-of-day")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_time_axis(path: Path, expected_length: int) -> np.ndarray:
    with h5py.File(path, "r") as store:
        if "t/axis1" not in store:
            raise ValueError("Expected the CA-HIS HDF5 timestamp axis t/axis1")
        time_ns = np.asarray(store["t/axis1"][:], dtype=np.int64)
    if len(time_ns) != expected_length:
        raise ValueError(f"Timestamp count {len(time_ns)} does not match data length {expected_length}")
    differences = np.diff(time_ns)
    expected_step = 5 * 60 * 1_000_000_000
    if len(differences) and not np.all(differences == expected_step):
        raise ValueError("CA-HIS timestamps are not a regular five-minute sequence")
    return time_ns


def read_match_confidence(path: Path) -> dict[int, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if "match_confidence" not in (reader.fieldnames or []):
            return {}
        return {
            int(row["sensor_index"]): row["match_confidence"]
            for row in reader
        }


def calendar_columns(time_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode the naive wall-clock labels stored on the CA-HIS index."""
    stamps = time_ns.astype("datetime64[ns]")
    hours = (stamps.astype("datetime64[h]").astype(np.int64) % 24).astype(np.int16)
    days = stamps.astype("datetime64[D]").astype(np.int64)
    weekdays = ((days + 3) % 7).astype(np.int8)  # Monday=0, Sunday=6
    months = ((stamps.astype("datetime64[M]").astype(np.int64) % 12) + 1).astype(np.int8)
    quarters = ((months - 1) // 3 + 1).astype(np.int8)
    return hours, weekdays, quarters, stamps


def time_bin(hour: int) -> str:
    for label, start, end in TIME_BINS:
        if start <= hour < end:
            return label
    raise ValueError(f"Invalid hour of day: {hour}")


def build_graph_candidates(
    edges: list[tuple[int, int, float]],
    mapped_nodes: set[int],
    max_hops: int,
    max_neighbors: int,
) -> tuple[list[list[dict]], dict]:
    """Find mapped sensor candidates over the symmetrized PEMS04 road graph."""
    adjacency: list[dict[int, float]] = [dict() for _ in range(SENSOR_COUNT)]
    for source, target, cost in edges:
        weight = max(float(cost), 0.05)
        adjacency[source][target] = min(weight, adjacency[source].get(target, float("inf")))
        adjacency[target][source] = min(weight, adjacency[target].get(source, float("inf")))

    candidates: list[list[dict]] = [[] for _ in range(SENSOR_COUNT)]
    for target in mapped_nodes:
        frontier: list[tuple[int, float, frozenset[int]]] = [(target, 0.0, frozenset({target}))]
        best: dict[int, tuple[int, float]] = {}
        for hop in range(1, max_hops + 1):
            next_frontier = []
            for current, path_cost, visited in frontier:
                for source, edge_cost in adjacency[current].items():
                    if source in visited:
                        continue
                    new_cost = path_cost + edge_cost
                    next_frontier.append((source, new_cost, visited | {source}))
                    if source in mapped_nodes and source != target:
                        old = best.get(source)
                        option = (hop, new_cost)
                        if old is None or option < old:
                            best[source] = option
            frontier = next_frontier
        ordered = sorted(
            ({"source": source, "path_cost": cost, "hops": hops}
             for source, (hops, cost) in best.items()),
            key=lambda item: (item["hops"], item["path_cost"], item["source"]),
        )[:max_neighbors]
        candidates[target] = ordered

    counts = [len(candidates[node]) for node in mapped_nodes]
    stats = {
        "original_directed_edge_count": len(edges),
        "mapped_nodes": len(mapped_nodes),
        "symmetrized_graph_edge_count": sum(len(node_edges) for node_edges in adjacency) // 2,
        "mapped_nodes_with_graph_candidates": sum(count > 0 for count in counts),
        "mapped_nodes_without_graph_candidates": sum(count == 0 for count in counts),
        "max_hops": max_hops,
        "max_neighbors_per_target": max_neighbors,
        "candidate_count_min": min(counts, default=0),
        "candidate_count_median": float(np.median(counts)) if counts else 0.0,
        "candidate_count_max": max(counts, default=0),
        "candidate_sources_by_hop": {
            str(hop): sum(
                item["hops"] == hop
                for node in mapped_nodes for item in candidates[node]
            )
            for hop in range(1, max_hops + 1)
        },
    }
    return candidates, stats


def _fit_relation(flow: np.ndarray, target: int, source: int,
                  train_start: int, train_end: int, max_lag: int) -> dict | None:
    """Fit a lagged affine relation using target rows strictly before train_end."""
    if train_end - train_start <= max_lag + 100:
        return None
    target_times = np.arange(train_start + max_lag, train_end, dtype=np.int64)
    y_all = flow[target_times, target]
    best: tuple[float, int, np.ndarray, np.ndarray] | None = None
    for lag in range(1, max_lag + 1):
        source_times = target_times - lag
        if np.any(source_times >= target_times):
            raise AssertionError("Causality violation: graph source is not strictly in the past")
        x_all = flow[source_times, source]
        valid = np.isfinite(x_all) & np.isfinite(y_all)
        if int(valid.sum()) < max(100, int(0.8 * len(target_times))):
            continue
        x, y = x_all[valid].astype(np.float64), y_all[valid].astype(np.float64)
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(corr) and corr > 0 and (best is None or corr > best[0]):
            best = (corr, lag, x, y)
    if best is None:
        return None
    corr, lag, x, y = best
    variance = float(np.var(x))
    slope = float(np.cov(x, y, ddof=0)[0, 1] / variance) if variance > 1e-9 else 0.0
    slope = float(np.clip(slope, 0.0, 5.0))
    intercept = float(np.mean(y) - slope * np.mean(x))
    return {
        "source": source,
        "lag": lag,
        "slope": slope,
        "intercept": intercept,
        "correlation": corr,
        "train_pairs": int(len(x)),
    }


def fit_rolling_models(flow: np.ndarray, target: int, candidates: list[dict],
                       gap_start: int, window_steps: int, max_lag: int) -> tuple[list[dict], dict | None, float]:
    """Fit target-specific graph relations on [gap_start-window, gap_start)."""
    train_start = max(0, gap_start - window_steps)
    relations = []
    for candidate in candidates:
        relation = _fit_relation(
            flow, target, int(candidate["source"]), train_start, gap_start, max_lag,
        )
        if relation is None:
            continue
        relation["path_cost"] = float(candidate["path_cost"])
        relation["hops"] = int(candidate["hops"])
        relation["weight"] = (
            relation["correlation"] ** 2
            / max(relation["path_cost"], 0.05)
            / (2 ** (relation["hops"] - 1))
        )
        relations.append(relation)

    if not relations:
        return relations, None, max(float(np.nanmean(flow[train_start:gap_start, target])), 1.0)

    target_times = np.arange(train_start + max_lag, gap_start, dtype=np.int64)
    design = np.column_stack([
        flow[target_times - relation["lag"], relation["source"]]
        for relation in relations
    ]).astype(np.float64)
    y = flow[target_times, target].astype(np.float64)
    valid = np.isfinite(y) & np.isfinite(design).all(axis=1)
    if int(valid.sum()) < max(100, 50 * len(relations)):
        model = None
    else:
        augmented = np.column_stack([design[valid], np.ones(int(valid.sum()))])
        coefficients, _ = nnls(
            augmented, y[valid], maxiter=max(100, 30 * augmented.shape[1]),
        )
        model = {
            "relations": relations,
            "coefficients": coefficients[:-1],
            "intercept": float(coefficients[-1]),
            "training_points": int(valid.sum()),
        }
    scale = max(float(np.nanmean(flow[train_start:gap_start, target])), 1.0)
    return relations, model, scale


def predict_lagged_graph(flow: np.ndarray, start: int, end: int,
                         relations: list[dict]) -> np.ndarray:
    times = np.arange(start, end, dtype=np.int64)
    weighted_sum = np.zeros(len(times), dtype=np.float64)
    weight_sum = np.zeros(len(times), dtype=np.float64)
    for relation in relations:
        source_times = times - int(relation["lag"])
        if np.any(source_times >= times):
            raise AssertionError("Causality violation: prediction read a current/future graph value")
        values = flow[source_times, int(relation["source"])]
        valid = np.isfinite(values)
        if not valid.any():
            continue
        prediction = relation["slope"] * values[valid] + relation["intercept"]
        weight = float(relation["weight"])
        weighted_sum[valid] += np.maximum(prediction, 0.0) * weight
        weight_sum[valid] += weight
    return np.divide(
        weighted_sum, weight_sum,
        out=np.full(len(times), np.nan, dtype=np.float32),
        where=weight_sum > 0,
    ).astype(np.float32)


def predict_multinode_balance(flow: np.ndarray, start: int, end: int,
                              model: dict | None) -> np.ndarray:
    if model is None:
        return np.full(end - start, np.nan, dtype=np.float32)
    times = np.arange(start, end, dtype=np.int64)
    relations = model["relations"]
    columns = []
    for relation in relations:
        source_times = times - int(relation["lag"])
        if np.any(source_times >= times):
            raise AssertionError("Causality violation: prediction read a current/future graph value")
        columns.append(flow[source_times, int(relation["source"])])
    design = np.column_stack(columns).astype(np.float64)
    finite = np.isfinite(design)
    coefficients = model["coefficients"]
    total_weight = float(coefficients.sum())
    available_weight = finite @ coefficients
    weighted_values = np.nansum(design * coefficients[None, :], axis=1)
    estimates = np.full(end - start, np.nan, dtype=np.float64)
    enough = (
        available_weight >= 0.5 * total_weight
        if total_weight > 1e-9 else np.ones(end - start, dtype=bool)
    )
    estimates[enough] = model["intercept"] + weighted_values[enough]
    if total_weight > 1e-9:
        partial = enough & (available_weight < total_weight)
        estimates[partial] = (
            model["intercept"]
            + weighted_values[partial] * total_weight / available_weight[partial]
        )
    return np.maximum(estimates, 0.0).astype(np.float32)


def persistence_fallback(prediction: np.ndarray, target: np.ndarray,
                         start: int) -> tuple[np.ndarray, int]:
    """Fill unsupported values by carrying the last observed/imputed value forward."""
    result = np.asarray(prediction, dtype=np.float32).copy()
    last = float(target[start - 1])
    fallback_count = 0
    for index in range(len(result)):
        if np.isfinite(result[index]):
            last = float(result[index])
        else:
            result[index] = last
            fallback_count += 1
    return result, fallback_count


def make_events(flow: np.ndarray, time_ns: np.ndarray, usable_nodes: list[int],
                candidates: list[list[dict]], context: int, window_steps: int,
                samples_per_stratum: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    hours, weekdays, quarters, stamps = calendar_columns(time_ns)
    minimum_start = window_steps + context
    events: list[dict] = []
    used_nodes_by_gap: dict[int, set[int]] = defaultdict(set)

    for gap in GAP_LENGTHS:
        max_start = len(flow) - int(gap)
        gap_used = used_nodes_by_gap[int(gap)]
        for quarter in range(1, 5):
            for label, hour_start, hour_end in TIME_BINS:
                for day_type, weekend in (("weekday", False), ("weekend", True)):
                    day_mask = weekdays >= 5 if weekend else weekdays < 5
                    starts = np.flatnonzero(
                        (np.arange(len(flow)) >= minimum_start)
                        & (np.arange(len(flow)) <= max_start)
                        & (quarters == quarter)
                        & (hours >= hour_start)
                        & (hours < hour_end)
                        & day_mask
                    )
                    starts = rng.permutation(starts)
                    made = 0
                    for start in starts:
                        available_nodes = [node for node in usable_nodes if node not in gap_used]
                        if not available_nodes:
                            break
                        for node in rng.permutation(available_nodes):
                            left_start = int(start) - context
                            gap_end = int(start) + int(gap)
                            # Ground truth is checked only to construct/evaluate a masked holdout.
                            # The predictors receive only values with timestamps before each prediction.
                            if not np.isfinite(flow[left_start:gap_end, node]).all():
                                continue
                            target = flow[:, node]
                            history_start = int(start) - window_steps
                            scale = max(float(np.nanmean(target[history_start:int(start)])), 1.0)
                            events.append({
                                "sensor_index": int(node),
                                "gap": int(gap),
                                "start": int(start),
                                "truth": target[int(start):gap_end].astype(np.float32, copy=True),
                                "left": target[left_start:int(start)].astype(np.float32, copy=True),
                                "time_of_day": label,
                                "day_type": day_type,
                                "quarter": f"Q{quarter}",
                                "start_timestamp": np.datetime_as_string(stamps[int(start)], unit="m"),
                                "history_start": history_start,
                                "scale": scale,
                                "candidate_count": len(candidates[int(node)]),
                            })
                            gap_used.add(int(node))
                            made += 1
                            break
                        if made >= samples_per_stratum:
                            break
                    if made < samples_per_stratum:
                        raise RuntimeError(
                            f"Only sampled {made}/{samples_per_stratum} holdouts for "
                            f"gap={gap}, quarter=Q{quarter}, {label}, {day_type}"
                        )
    return events


def chronos_forward_forecasts(pipeline: Chronos2Pipeline, events: list[dict],
                              context: int) -> list[np.ndarray]:
    """Forecast each gap from left context only; never submit right-side values."""
    forecasts: list[np.ndarray | None] = [None] * len(events)
    quantiles = np.asarray(pipeline.quantiles, dtype=np.float64)
    median_index = int(np.argmin(np.abs(quantiles - 0.5)))
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, event in enumerate(events):
        by_length[event["gap"]].append(index)
    for gap, indices in sorted(by_length.items()):
        inputs = [events[index]["left"] for index in indices]
        predicted = pipeline.predict(
            inputs,
            prediction_length=gap,
            context_length=context,
            batch_size=32,
        )
        for offset, event_index in enumerate(indices):
            forecasts[event_index] = np.maximum(
                predicted[offset][0, median_index].detach().cpu().numpy(), 0.0,
            ).astype(np.float32)
    return [np.asarray(value) for value in forecasts]


def score_events(flow: np.ndarray, events: list[dict], forecasts: list[np.ndarray],
                 candidates: list[list[dict]], window_steps: int,
                 max_lag: int, graph_variant: str,
                 include_chronos: bool = True) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    manifest = []
    for index, event in enumerate(events):
        node, start, gap = event["sensor_index"], event["start"], event["gap"]
        end = start + gap
        relations, balance_model, scale = fit_rolling_models(
            flow, node, candidates[node], start, window_steps, max_lag,
        )
        graph_prediction = predict_lagged_graph(flow, start, end, relations)
        balance_prediction = predict_multinode_balance(flow, start, end, balance_model)
        predictions = {
            "pems04_graph_neighbors_rolling": graph_prediction,
            "pems04_multinode_balance_rolling": balance_prediction,
        }
        if include_chronos:
            predictions["chronos2_forward_only"] = forecasts[index]
        common = {
            "truth": event["truth"],
            "scale": scale,
        }
        slices = (
            ("overall", "all"),
            ("gap", f"{gap * FIVE_MINUTES_PER_STEP}min"),
            ("time_of_day", event["time_of_day"]),
            ("day_type", event["day_type"]),
            ("quarter", event["quarter"]),
            ("time_of_day_day_type", f"{event['time_of_day']}|{event['day_type']}"),
        )
        for slice_type, slice_name in slices:
            for method, prediction in predictions.items():
                completed, fallback_points = persistence_fallback(
                    prediction, flow[:, node], start,
                )
                grouped[(graph_variant, slice_type, slice_name, method)].append({
                    **common,
                    "prediction": completed,
                    "model_prediction": prediction,
                    "fallback_points": fallback_points,
                })
        manifest.append({
            "graph_variant": graph_variant,
            "pems04_node": node,
            "gap_steps": gap,
            "gap_minutes": gap * FIVE_MINUTES_PER_STEP,
            "start_timestamp": event["start_timestamp"],
            "time_of_day": event["time_of_day"],
            "day_type": event["day_type"],
            "quarter": event["quarter"],
            "rolling_window_start_index": event["history_start"],
            "rolling_window_end_exclusive_index": start,
            "rolling_window_steps": window_steps,
            "graph_candidate_count": len(candidates[node]),
            "fitted_graph_relations": len(relations),
            "flow_balance_fitted": balance_model is not None,
            "graph_fallback_points": persistence_fallback(
                graph_prediction, flow[:, node], start,
            )[1],
            "flow_balance_fallback_points": persistence_fallback(
                balance_prediction, flow[:, node], start,
            )[1],
            "normalization_flow_mean": scale,
            "prediction_source_times_strictly_before_target": True,
        })

    rows = []
    for (variant, slice_type, slice_name, method), values in sorted(grouped.items()):
        result = summarize(values)
        total_points = sum(len(value["truth"]) for value in values)
        actual_values = np.concatenate([value["truth"] for value in values]).astype(np.float64)
        predicted_values = np.concatenate([value["prediction"] for value in values]).astype(np.float64)
        valid_values = np.isfinite(actual_values) & np.isfinite(predicted_values)
        actual_valid = actual_values[valid_values]
        predicted_valid = predicted_values[valid_values]
        total_sum_squares = float(np.sum((actual_valid - actual_valid.mean()) ** 2)) if len(actual_valid) else 0.0
        residual_sum_squares = float(np.sum((actual_valid - predicted_valid) ** 2)) if len(actual_valid) else 0.0
        r_squared = (
            1.0 - residual_sum_squares / total_sum_squares
            if total_sum_squares > 1e-12 else None
        )
        model_points = sum(
            int(np.isfinite(value["model_prediction"]).sum()) for value in values
        )
        fallback_points = sum(int(value["fallback_points"]) for value in values)
        rows.append({
            "slice_type": slice_type,
            "slice": slice_name,
            "blocks": result["blocks"],
            "points": result["points"],
            "coverage_pct": result["coverage_pct"],
            "mae": result["mae"],
            "rmse": result["rmse"],
            "r2": r_squared,
            "wape_pct": result["wape_pct"],
            "normalized_mae_pct": result["normalized_mae_pct"],
            "model_coverage_pct": 100.0 * model_points / total_points if total_points else 0.0,
            "fallback_pct": 100.0 * fallback_points / total_points if total_points else 0.0,
            "graph_variant": variant,
            "method": method,
        })
    return rows, manifest


def write_report(path: Path, metadata: dict, rows: list[dict]) -> None:
    def table(slice_type: str, heading: str, order: list[str] | None = None) -> list[str]:
        selected = [row for row in rows if row["slice_type"] == slice_type]
        if order:
            rank = {value: index for index, value in enumerate(order)}
            selected.sort(key=lambda row: rank.get(row["slice"], 999))
        else:
            selected.sort(key=lambda row: row["slice"])
        lines = [
            f"## {heading}",
            "",
            "| Graph | Slice | Method | MAE | R² | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in selected:
            mae = "—" if row["mae"] is None else f"{row['mae']:.2f}"
            r2 = "—" if row.get("r2") is None else f"{row['r2']:.4f}"
            wape = "—" if row["wape_pct"] is None else f"{row['wape_pct']:.2f}%"
            nmae = "—" if row["normalized_mae_pct"] is None else f"{row['normalized_mae_pct']:.2f}%"
            lines.append(
                f"| {row.get('graph_variant', 'distance_csv')} | {row['slice']} | "
                f"{row['method']} | {mae} | {r2} | {wape} | "
                f"{nmae} | {row['coverage_pct']:.1f}% | "
                f"{row['model_coverage_pct']:.1f}% | {row['fallback_pct']:.2f}% |"
            )
        lines.append("")
        return lines

    lines = [
        "# Online CA-HIS imputation with the PEMS04 graph",
        "",
        f"Compared {metadata['evaluation_blocks']} causal holdouts across "
        f"{metadata['reliable_node_count']} mapped sensors. Each prediction uses only "
        "values strictly earlier than the timestamp being imputed.",
        "",
        f"PEMS04 station-ID crosswalk: {metadata['mapped_node_count']}/307 nodes "
        f"({metadata['mapping_confidence_counts'].get('high', 0)} high-confidence, "
        f"{metadata['mapping_confidence_counts'].get('medium', 0)} medium-confidence); "
        f"{metadata['reliable_node_count']} meet the CA-HIS coverage threshold. "
        f"{metadata['unmapped_node_count']} node identities remain unresolved.",
        "",
        f"Calibration rolls over the trailing {metadata['window_days']} days and ends "
        "immediately before each gap. Graph sensor inputs have lags of at least "
        f"{metadata['minimum_graph_lag_steps']} five-minute step(s).",
        "",
        f"Holdouts cover {metadata['quarter_count']} quarters, weekdays and weekends, "
        f"and {len(TIME_BINS)} time-of-day bins. There are "
        f"{metadata['samples_per_stratum']} blocks in each gap/quarter/day-type/time-bin stratum.",
        "",
        "Graph variants use the same event manifest and the same Chronos forecasts. "
        "The OSM-gated graph removes only edges with a confident sensor-to-road snap "
        "that is disconnected or has an implausibly long road route; uncertain edges remain.",
        "",
        "Normalized MAE is mean absolute error divided by that event's mean target flow "
        "in its trailing calibration window. WAPE is total absolute error divided by "
        "total absolute observed flow among predictions with output. R² is pooled over all "
        "scored points in each slice: 1 − residual sum of squares / total sum of squares; "
        "negative values mean the predictions lose to a constant slice-mean estimate.",
        "",
    ]
    lines.extend(table("overall", "Overall", ["all"]))
    baseline = {
        row["method"]: row for row in rows
        if row["slice_type"] == "overall" and row.get("graph_variant") == "distance_csv"
    }
    comparisons = sorted({
        row.get("graph_variant", "") for row in rows
        if row["slice_type"] == "overall"
        and row.get("graph_variant") not in (None, "distance_csv")
    })
    if comparisons:
        compare_name = comparisons[0]
        comparison = {
            row["method"]: row for row in rows
            if row["slice_type"] == "overall" and row.get("graph_variant") == compare_name
        }
        lines.extend([
            "## OSM-gating comparison",
            "",
            "Deltas are OSM-gated minus original; WAPE and normalized-MAE deltas are percentage points.",
            "",
            "| Method | Baseline MAE | OSM MAE | Δ MAE | Baseline WAPE | OSM WAPE | Δ WAPE | Baseline model coverage | OSM model coverage |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        mae_deltas = []
        for method in ("pems04_graph_neighbors_rolling", "pems04_multinode_balance_rolling"):
            before, after = baseline.get(method), comparison.get(method)
            if not before or not after or before["mae"] is None or after["mae"] is None:
                continue
            mae_delta = after["mae"] - before["mae"]
            wape_delta = after["wape_pct"] - before["wape_pct"]
            mae_deltas.append(mae_delta)
            lines.append(
                f"| {method} | {before['mae']:.3f} | {after['mae']:.3f} | "
                f"{mae_delta:+.3f} | {before['wape_pct']:.3f}% | "
                f"{after['wape_pct']:.3f}% | {wape_delta:+.3f} pp | "
                f"{before['model_coverage_pct']:.2f}% | {after['model_coverage_pct']:.2f}% |"
            )
        lines.append("")
        if mae_deltas and all(delta < 0 for delta in mae_deltas):
            conclusion = "Both graph methods improved MAE in this comparison; confirm the gain on additional holdouts before treating it as general."
        elif mae_deltas and all(delta > 0 for delta in mae_deltas):
            conclusion = "Both graph methods had higher MAE after gating, so this run shows no imputation benefit from the map screen."
        else:
            conclusion = "The effects are mixed and very small; this run does not show a meaningful accuracy gain from map gating. Use it as a conservative topology check, not as an accuracy improvement claim."
        lines.extend([conclusion, ""])
    lines.extend(table(
        "gap",
        "By missing interval",
        [f"{gap * FIVE_MINUTES_PER_STEP}min" for gap in GAP_LENGTHS],
    ))
    lines.extend(table(
        "time_of_day",
        "By time of day",
        [label for label, _, _ in TIME_BINS],
    ))
    lines.extend(table("day_type", "By weekday/weekend", ["weekday", "weekend"]))
    lines.extend(table("quarter", "By quarter", ["Q1", "Q2", "Q3", "Q4"]))
    lines.extend([
        "## Causality and limitations",
        "",
        "- Chronos-2 receives only the 24 hours before the gap; no right context is submitted.",
        "- Both graph imputers read mapped neighboring sensors at time t-lag, with lag >= 1. They never read a sensor at t or later for a prediction at t.",
        "- The graph includes mapped sensors one or two edges away in the symmetrized PEMS04 topology, including paths through PEMS04 nodes whose station identity is not mapped to CA-HIS.",
        "- Graph calibration is a rolling, target-specific affine relation; the multi-node method fits nonnegative link weights on the same trailing history.",
        "- If a graph estimate is unavailable, the online pipeline carries the last observed/imputed target value forward. The report separates model coverage from fallback share.",
        "- This is an approximate data-calibrated flow model. distance.csv lacks turn ratios, lane counts, and ramp flows, so it does not enforce exact physical conservation.",
        "- Events use observed target truth only as hidden labels for scoring. The target context, calibration history, and graph predictor inputs end before each imputed timestamp.",
        "- Natural nulls are concentrated in one low-coverage sensor, excluded by the configured coverage threshold; this masked holdout evaluates the other mapped sensors.",
        "",
        "Full metrics: summary.csv; evaluated windows: event_manifest.csv; station mapping: pems04_to_ca_mapping.csv; full settings and metadata: benchmark.json.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.input_h5.is_file():
        raise SystemExit(f"CA-HIS HDF5 file not found: {args.input_h5}")
    if not args.locations.is_file() or not args.distance.is_file():
        raise SystemExit("PEMS04 locations or distance graph is missing")
    if args.comparison_distance is not None and not args.comparison_distance.is_file():
        raise SystemExit(f"Comparison distance graph not found: {args.comparison_distance}")
    if not 0 < args.coverage_threshold <= 1:
        raise SystemExit("coverage-threshold must be in (0, 1]")
    if min(args.context, args.window_days, args.max_lag, args.max_hops,
           args.max_neighbors, args.samples_per_stratum) < 1:
        raise SystemExit("context, window-days, max-lag, hops, neighbors, and samples must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    locations = read_locations(args.locations)
    flow, load_metadata, mapping_rows = load_ca_flow(
        args.input_h5, locations, args.coverage_threshold,
    )
    match_confidence = read_match_confidence(args.locations)
    for row in mapping_rows:
        row["match_confidence"] = match_confidence.get(int(row["pems04_node"]), "")
    confidence_counts: dict[str, int] = {}
    for confidence in match_confidence.values():
        confidence_counts[confidence] = confidence_counts.get(confidence, 0) + 1
    time_ns = read_time_axis(args.input_h5, len(flow))
    usable_nodes = sorted(
        int(row["pems04_node"]) for row in mapping_rows if row["used_for_benchmark"]
    )
    graph_inputs = [("distance_csv", args.distance)]
    if args.comparison_distance is not None:
        graph_inputs.append((args.comparison_name, args.comparison_distance))
    graph_variants = []
    for name, path in graph_inputs:
        edges = read_directed_edges(path)
        candidates, graph_metadata = build_graph_candidates(
            edges, set(usable_nodes), args.max_hops, args.max_neighbors,
        )
        graph_variants.append({
            "name": name,
            "path": path,
            "edges": edges,
            "candidates": candidates,
            "metadata": graph_metadata,
        })
    graph_metadata = graph_variants[0]["metadata"]
    candidates = graph_variants[0]["candidates"]
    window_steps = args.window_days * 24 * 60 // FIVE_MINUTES_PER_STEP
    events = make_events(
        flow, time_ns, usable_nodes, candidates, args.context,
        window_steps, args.samples_per_stratum, args.seed,
    )
    print(
        f"Mapped/reliable sensors: {len(usable_nodes)}/307; "
        f"causal holdouts: {len(events)}; trailing calibration: {args.window_days} days; "
        f"graph hops: {args.max_hops}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
    model_load_seconds = time.time() - started
    forecasts = chronos_forward_forecasts(pipeline, events, args.context)
    del pipeline
    print("Past-only Chronos forecasts complete; fitting rolling graph models...", flush=True)
    rows, manifest = [], []
    for index, variant in enumerate(graph_variants):
        variant_rows, variant_manifest = score_events(
            flow, events, forecasts, variant["candidates"], window_steps,
            args.max_lag, variant["name"], include_chronos=(index == 0),
        )
        rows.extend(variant_rows)
        manifest.extend(variant_manifest)
        print(f"Scored {variant['name']} graph on {len(events)} identical holdouts", flush=True)
    metadata = {
        **load_metadata,
        "dataset": str(args.input_h5),
        "locations_file": str(args.locations),
        "distance_file": str(args.distance),
        "graph_variants": [
            {"name": item["name"], "distance_file": str(item["path"]),
             "graph": item["metadata"]}
            for item in graph_variants
        ],
        "total_pems04_nodes": SENSOR_COUNT,
        "mapped_node_count": len(locations),
        "reliable_node_count": len(usable_nodes),
        "unmapped_node_count": SENSOR_COUNT - len(locations),
        "mapping_confidence_counts": confidence_counts,
        "coverage_threshold": args.coverage_threshold,
        "evaluation_blocks": len(events),
        "samples_per_stratum": args.samples_per_stratum,
        "quarter_count": 4,
        "time_of_day_bins": [label for label, _, _ in TIME_BINS],
        "day_types": ["weekday", "weekend"],
        "tested_gap_steps": list(GAP_LENGTHS),
        "tested_gap_minutes": [int(gap * FIVE_MINUTES_PER_STEP) for gap in GAP_LENGTHS],
        "context_steps": args.context,
        "window_days": args.window_days,
        "window_steps": window_steps,
        "minimum_graph_lag_steps": 1,
        "max_graph_lag_steps": args.max_lag,
        "max_graph_hops": args.max_hops,
        "graph": graph_metadata,
        "causal": {
            "future_values_used_for_prediction": False,
            "chronos": "past context only",
            "graph_values": "timestamps strictly before each target timestamp",
            "rolling_calibration": "trailing window [gap_start-window, gap_start)",
            "graph_lags": f"1..{args.max_lag} five-minute steps",
            "unsupported_graph_estimate_fallback": "recursive persistence from last observed/imputed estimate",
        },
        "chronos": {
            "model": "amazon/chronos-2",
            "device": device,
            "model_load_seconds": round(model_load_seconds, 2),
            "method": "forward-only median forecast",
        },
        "methods": list(METHODS),
        "time_axis_first": np.datetime_as_string(time_ns[0].astype("datetime64[ns]"), unit="m"),
        "time_axis_last": np.datetime_as_string(time_ns[-1].astype("datetime64[ns]"), unit="m"),
        "summary": rows,
    }

    with (args.output_dir / "benchmark.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
    summary_columns = [
        "graph_variant", "slice_type", "slice", "blocks", "points", "coverage_pct", "mae",
        "rmse", "r2", "wape_pct", "normalized_mae_pct", "model_coverage_pct",
        "fallback_pct", "method",
    ]
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(rows)
    manifest_columns = [
        "graph_variant", "pems04_node", "gap_steps", "gap_minutes", "start_timestamp",
        "time_of_day", "day_type", "quarter", "rolling_window_start_index",
        "rolling_window_end_exclusive_index", "rolling_window_steps",
        "graph_candidate_count", "fitted_graph_relations", "flow_balance_fitted",
        "graph_fallback_points", "flow_balance_fallback_points",
        "normalization_flow_mean", "prediction_source_times_strictly_before_target",
    ]
    with (args.output_dir / "event_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_columns)
        writer.writeheader()
        writer.writerows(manifest)
    mapping_columns = [
        "pems04_node", "pems_station_id", "ca_h5_column", "latitude",
        "longitude", "match_confidence", "ca_coverage_pct",
        "used_for_benchmark", "status",
    ]
    with (args.output_dir / "pems04_to_ca_mapping.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_columns)
        writer.writeheader()
        writer.writerows(mapping_rows)
    write_report(args.output_dir / "report.md", metadata, rows)
    print(f"Report: {args.output_dir / 'report.md'}", flush=True)
    print(f"Metrics: {args.output_dir / 'summary.csv'}", flush=True)
    print(f"Event manifest: {args.output_dir / 'event_manifest.csv'}", flush=True)


if __name__ == "__main__":
    main()
