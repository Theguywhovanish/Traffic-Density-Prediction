"""Benchmark Chronos-2 and a coordinate graph for filling traffic-flow gaps.

The 2017 CA-HIS file has no ground truth for its naturally missing cells, so
this script masks observed contiguous windows and scores the reconstructions.
It uses a 2017 sensor-coordinate match and creates a k-nearest-coordinate graph.

Example (from the repository root, with the optional requirements installed):

    python scripts/benchmark_null_imputation.py \
      --input-h5 C:/data/ca_his_raw_2017.h5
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COORDINATES = ROOT / "data/geo/coordinates_PEMS04.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/null_imputation_benchmark"
GAP_LENGTHS = (1, 2, 4, 9, 24, 72, 288, 864)
FIVE_MINUTES_PER_STEP = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5", type=Path, required=True,
                        help="Extracted ca_his_raw_2017.h5 from the supplied archive")
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDINATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--year", default="2017")
    parser.add_argument("--samples-per-length", type=int, default=12,
                        help="Number of hidden blocks per tested duration")
    parser.add_argument("--target-pool", type=int, default=48,
                        help="Candidate target sensors; each must have matched coordinates")
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--context", type=int, default=288,
                        help="Chronos context and clean observed context on each side (5-min steps)")
    parser.add_argument("--calibration-days", type=int, default=14,
                        help="Initial days used only to calibrate graph neighbor flow scales")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_coordinates(path: Path, year: str) -> dict[str, tuple[float, float]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        needed = {"year", "sensor_id", "lat", "lon"}
        if not needed.issubset(rows.fieldnames or []):
            raise ValueError(f"Coordinate file needs columns: {sorted(needed)}")
        coordinates = {
            row["sensor_id"]: (float(row["lat"]), float(row["lon"]))
            for row in rows
            if row["year"] == year and row["lat"] and row["lon"]
        }
    if not coordinates:
        raise ValueError(f"No coordinates found for year {year} in {path}")
    return coordinates


def haversine_matrix(lat_lon: np.ndarray) -> np.ndarray:
    """Great-circle distance matrix in kilometers."""
    radians = np.radians(lat_lon.astype(np.float64))
    lat = radians[:, 0]
    lon = radians[:, 1]
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 6371.0088 * (2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def scan_coverage(dataset: h5py.Dataset, columns: np.ndarray,
                  block_rows: int = 2048) -> np.ndarray:
    missing = np.zeros(len(columns), dtype=np.int64)
    for start in range(0, dataset.shape[0], block_rows):
        values = np.asarray(dataset[start:start + block_rows, columns])
        missing += (~np.isfinite(values)).sum(axis=0)
    return 1.0 - missing / dataset.shape[0]


def choose_graph(ids: np.ndarray, coordinates: dict[str, tuple[float, float]],
                 coverage: np.ndarray, neighbor_count: int, target_pool: int,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matched = np.asarray([i for i, sensor_id in enumerate(ids) if str(sensor_id) in coordinates], dtype=np.int64)
    if len(matched) < neighbor_count + 2:
        raise ValueError("Too few HDF5 sensors match the coordinate file")
    matched_ids = ids[matched].astype(str)
    lat_lon = np.asarray([coordinates[sensor_id] for sensor_id in matched_ids], dtype=np.float64)
    distances = haversine_matrix(lat_lon)
    np.fill_diagonal(distances, np.inf)

    reliable = coverage >= 0.999
    eligible_local = np.flatnonzero(reliable[matched])
    if len(eligible_local) < neighbor_count + 1:
        raise ValueError("Not enough coordinate-matched sensors have at least 99.9% coverage")

    eligible_distances = distances[:, eligible_local].copy()
    eligible_distances[eligible_local, np.arange(len(eligible_local))] = np.inf
    order = np.argsort(eligible_distances, axis=1)[:, :neighbor_count]
    neighbors = eligible_local[order]
    neighbor_distances = np.take_along_axis(eligible_distances, order, axis=1)

    candidate_targets = np.flatnonzero(reliable[matched])
    rng.shuffle(candidate_targets)
    targets: list[int] = []
    for node in candidate_targets:
        if np.isfinite(neighbor_distances[node]).all() and (neighbor_distances[node] < 50).all():
            targets.append(int(node))
            if len(targets) >= target_pool:
                break
    if not targets:
        raise ValueError("Could not find target sensors with nearby reliable graph neighbors")
    target_local = np.asarray(targets, dtype=np.int64)
    return matched, neighbors, target_local, neighbor_distances


def valid_starts(series: np.ndarray, gap: int, context: int,
                 minimum_start: int) -> np.ndarray:
    """Find held-out gaps with complete left, target, and right ground truth."""
    invalid = (~np.isfinite(series)).astype(np.int64)
    prefix = np.concatenate(([0], np.cumsum(invalid)))
    first = max(minimum_start, context)
    last = len(series) - gap - context
    if last < first:
        return np.empty(0, dtype=np.int64)
    starts = np.arange(first, last + 1, dtype=np.int64)
    bad = prefix[starts + gap + context] - prefix[starts - context]
    return starts[bad == 0]


def make_events(data: np.ndarray, node_columns: dict[int, int], target_local: np.ndarray,
                neighbors: np.ndarray, neighbor_distances: np.ndarray,
                samples_per_length: int, context: int, calibration_end: int,
                rng: np.random.Generator) -> list[dict]:
    events: list[dict] = []
    for gap in GAP_LENGTHS:
        pool = target_local.copy()
        rng.shuffle(pool)
        made = 0
        for node in pool:
            global_column = node_columns[int(node)]
            series = data[:, global_column]
            starts = valid_starts(series, gap, context, calibration_end + context)
            if not len(starts):
                continue
            start = int(rng.choice(starts))
            neighbor_nodes = neighbors[node]
            neighbor_columns = np.asarray([node_columns[int(n)] for n in neighbor_nodes], dtype=np.int64)
            truth = series[start:start + gap].astype(np.float32, copy=True)
            left = series[start - context:start].astype(np.float32, copy=True)
            right = series[start + gap:start + gap + context].astype(np.float32, copy=True)
            events.append({
                "sensor_local": int(node),
                "sensor_column": int(global_column),
                "sensor_id": str(node),
                "gap": gap,
                "start": start,
                "truth": truth,
                "left": left,
                "right": right,
                "neighbor_columns": neighbor_columns,
                "neighbor_nodes": neighbor_nodes.copy(),
                "neighbor_distances": neighbor_distances[node].astype(np.float64, copy=True),
            })
            made += 1
            if made >= samples_per_length:
                break
        if made < samples_per_length:
            raise RuntimeError(f"Only found {made}/{samples_per_length} clean test windows for gap={gap}")
    return events


def fit_linear_calibration(target: np.ndarray, neighbor: np.ndarray,
                           train_end: int) -> tuple[float, float]:
    y = target[:train_end]
    x = neighbor[:train_end]
    keep = np.isfinite(x) & np.isfinite(y)
    if int(keep.sum()) < 100:
        return 0.0, float(np.nanmean(y[keep])) if keep.any() else 0.0
    x = x[keep].astype(np.float64)
    y = y[keep].astype(np.float64)
    variance = float(np.var(x))
    slope = float(np.cov(x, y, ddof=0)[0, 1] / variance) if variance > 1e-9 else 0.0
    slope = float(np.clip(slope, 0.0, 5.0))
    intercept = float(np.mean(y) - slope * np.mean(x))
    return slope, intercept


def graph_prediction(neighbor_values: np.ndarray, distances: np.ndarray,
                     excluded: int = 0,
                     calibrations: list[tuple[float, float]] | None = None) -> np.ndarray:
    """Predict one interval from the closest available coordinate neighbors."""
    gap_length = neighbor_values.shape[1]
    use = np.arange(excluded, neighbor_values.shape[0])
    if not len(use):
        return np.full(gap_length, np.nan, dtype=np.float32)
    weights = 1.0 / np.maximum(distances[use], 0.05)
    weights /= weights.sum()
    predictions = np.full((len(use), gap_length), np.nan, dtype=np.float64)
    for out_index, neighbor_index in enumerate(use):
        values = neighbor_values[neighbor_index]
        if calibrations is not None:
            slope, intercept = calibrations[neighbor_index]
            predictions[out_index] = slope * values + intercept
        else:
            predictions[out_index] = values
    valid = np.isfinite(predictions)
    weighted = valid * weights[:, None]
    denominator = weighted.sum(axis=0)
    estimate = np.divide(np.nansum(predictions * weighted, axis=0), denominator,
                         out=np.full(gap_length, np.nan), where=denominator > 0)
    return np.maximum(estimate, 0.0).astype(np.float32)


def chronos_forecasts(pipeline: Chronos2Pipeline, events: list[dict],
                      context: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return forward-only and two-sided Chronos-2 median forecasts."""
    forward: list[np.ndarray | None] = [None] * len(events)
    two_sided: list[np.ndarray | None] = [None] * len(events)
    quantiles = np.asarray(pipeline.quantiles, dtype=np.float64)
    median_index = int(np.argmin(np.abs(quantiles - 0.5)))
    by_length: dict[int, list[int]] = {}
    for index, event in enumerate(events):
        by_length.setdefault(event["gap"], []).append(index)

    for gap, indices in by_length.items():
        inputs: list[np.ndarray] = []
        for index in indices:
            event = events[index]
            inputs.append(event["left"])
            inputs.append(event["right"][::-1].copy())
        predictions = pipeline.predict(
            inputs,
            prediction_length=gap,
            context_length=context,
            batch_size=32,
        )
        for event_offset, event_index in enumerate(indices):
            left_prediction = predictions[2 * event_offset][0, median_index].detach().cpu().numpy()
            right_reversed = predictions[2 * event_offset + 1][0, median_index].detach().cpu().numpy()
            left_prediction = np.maximum(left_prediction, 0.0).astype(np.float32)
            right_prediction = np.maximum(right_reversed[::-1], 0.0).astype(np.float32)
            ramp = np.linspace(0.0, 1.0, gap + 2, dtype=np.float32)[1:-1]
            forward[event_index] = left_prediction
            two_sided[event_index] = (1 - ramp) * left_prediction + ramp * right_prediction
    return ([np.asarray(v) for v in forward], [np.asarray(v) for v in two_sided])


def interpolate_prediction(event: dict) -> np.ndarray:
    return np.linspace(event["left"][-1], event["right"][0], event["gap"] + 2,
                       dtype=np.float32)[1:-1]


def summarize(values: list[dict]) -> dict:
    actual = np.concatenate([row["truth"] for row in values])
    predicted = np.concatenate([row["prediction"] for row in values])
    scales = np.concatenate([np.full(len(row["truth"]), row["scale"], dtype=np.float64) for row in values])
    resolved = np.isfinite(predicted)
    errors = np.abs(predicted[resolved] - actual[resolved])
    truth = actual[resolved]
    scale = scales[resolved]
    total = len(actual)
    return {
        "blocks": len(values),
        "points": total,
        "coverage_pct": 100.0 * float(resolved.sum()) / total if total else 0.0,
        "mae": float(errors.mean()) if len(errors) else None,
        "rmse": float(np.sqrt(np.mean((predicted[resolved] - truth) ** 2))) if len(errors) else None,
        "wape_pct": 100.0 * float(errors.sum()) / max(float(np.abs(truth).sum()), 1e-9) if len(errors) else None,
        "normalized_mae_pct": 100.0 * float(np.mean(errors / np.maximum(scale, 1.0))) if len(errors) else None,
    }


def run_benchmark(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(args.seed)
    coordinates = load_coordinates(args.coordinates, args.year)
    calibration_end = args.calibration_days * 24 * 60 // FIVE_MINUTES_PER_STEP

    with h5py.File(args.input_h5, "r") as store:
        if "t/axis0" not in store or "t/block0_values" not in store:
            raise ValueError("Expected pandas HDF5 keys t/axis0 and t/block0_values")
        dataset = store["t/block0_values"]
        ids = np.asarray([value.decode("utf-8") for value in store["t/axis0"][:]])
        matched_columns = np.asarray(
            [i for i, sensor_id in enumerate(ids) if sensor_id in coordinates],
            dtype=np.int64,
        )
        print(f"Scanning missingness for {len(matched_columns):,} coordinate-matched sensors...", flush=True)
        coverage = np.ones(len(ids), dtype=np.float64)
        coverage[matched_columns] = scan_coverage(dataset, matched_columns)
        print(f"Coverage scan complete; reliable matched sensors: "
              f"{int(np.sum(coverage[matched_columns] >= 0.999)):,}", flush=True)
        matched, neighbors, target_local, neighbor_distances = choose_graph(
            ids, coordinates, coverage, args.neighbors, args.target_pool, rng
        )
        used_nodes = np.unique(np.concatenate([target_local, neighbors[target_local].ravel()]))
        h5_columns = np.sort(matched[used_nodes])
        raw = np.empty((dataset.shape[0], len(h5_columns)), dtype=np.float32)
        hdf_shape = tuple(int(value) for value in dataset.shape)
        for start in range(0, dataset.shape[0], 2048):
            raw[start:start + 2048] = np.asarray(dataset[start:start + 2048, h5_columns], dtype=np.float32)

    column_position = {int(column): index for index, column in enumerate(h5_columns)}
    node_columns = {int(node): column_position[int(matched[node])] for node in used_nodes}
    events = make_events(
        raw, node_columns, target_local, neighbors, neighbor_distances,
        args.samples_per_length, args.context, calibration_end, rng,
    )
    print(f"Prepared {len(events):,} held-out blocks at lengths {list(GAP_LENGTHS)} steps; "
          "loading Chronos-2...", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
    model_load_seconds = time.time() - started
    chrono_forward, chrono_two_sided = chronos_forecasts(pipeline, events, args.context)
    print("Chronos-2 inference complete; scoring graph and temporal methods...", flush=True)
    del pipeline

    rows_by_group: dict[tuple[str, int, str], list[dict]] = {}
    for index, event in enumerate(events):
        start = event["start"]
        end = start + event["gap"]
        node = event["sensor_local"]
        target_series = raw[:, event["sensor_column"]]
        neighbor_series = np.asarray([raw[:, node_columns[int(n)]] for n in event["neighbor_nodes"]])
        neighbor_gap = neighbor_series[:, start:end]
        calibrations = [fit_linear_calibration(target_series, series, calibration_end)
                        for series in neighbor_series]
        scale = max(float(np.nanmean(target_series[:calibration_end])), 1.0)
        predictions = {
            "linear_interpolation": interpolate_prediction(event),
            "chronos2_forward": chrono_forward[index],
            "chronos2_two_sided": chrono_two_sided[index],
            "graph_distance_weighted": graph_prediction(
                neighbor_gap, event["neighbor_distances"], excluded=0,
            ),
            "graph_calibrated": graph_prediction(
                neighbor_gap, event["neighbor_distances"], excluded=0,
                calibrations=calibrations,
            ),
            "graph_distance_weighted_regional_outage": graph_prediction(
                neighbor_gap, event["neighbor_distances"],
                excluded=min(2, args.neighbors - 1),
            ),
            "graph_calibrated_regional_outage": graph_prediction(
                neighbor_gap, event["neighbor_distances"],
                excluded=min(2, args.neighbors - 1), calibrations=calibrations,
            ),
        }
        scenario_methods = {
            "isolated_sensor": (
                "linear_interpolation", "chronos2_forward", "chronos2_two_sided",
                "graph_distance_weighted", "graph_calibrated",
            ),
            "regional_outage": (
                "linear_interpolation", "chronos2_forward", "chronos2_two_sided",
                "graph_distance_weighted_regional_outage",
                "graph_calibrated_regional_outage",
            ),
        }
        for scenario, methods in scenario_methods.items():
            for method in methods:
                key = (scenario, event["gap"], method)
                rows_by_group.setdefault(key, []).append({
                    "truth": event["truth"], "prediction": predictions[method], "scale": scale,
                })

    summary_rows: list[dict] = []
    for (scenario, gap, method), values in sorted(rows_by_group.items()):
        summary = summarize(values)
        summary_rows.append({"scenario": scenario, "gap_steps": gap, **summary, "method": method})
    # Aggregate each method across the seven gap durations as a separate row.
    for scenario in ("isolated_sensor", "regional_outage"):
        for method in sorted({row["method"] for row in summary_rows if row["scenario"] == scenario}):
            grouped = [entry for (s, _gap, m), rows in rows_by_group.items()
                       if s == scenario and m == method for entry in rows]
            summary_rows.append({"scenario": scenario, "gap_steps": "all", **summarize(grouped), "method": method})

    meta = {
        "dataset": str(args.input_h5),
        "coordinate_file": str(args.coordinates),
        "coordinate_year": args.year,
        "hdf5_shape": list(hdf_shape),
        "matched_sensor_count": int(len(matched)),
        "target_sensor_count": int(len(target_local)),
        "target_sensor_ids": [str(ids[matched[node]]) for node in target_local],
        "reliable_matched_sensor_count": int(np.sum(coverage[matched] >= 0.999)),
        "tested_gap_steps": list(GAP_LENGTHS),
        "tested_gap_minutes": [int(gap * FIVE_MINUTES_PER_STEP) for gap in GAP_LENGTHS],
        "blocks_per_gap": args.samples_per_length,
        "total_gap_blocks": len(events),
        "context_steps_each_side": args.context,
        "calibration_days": args.calibration_days,
        "calibration_steps": calibration_end,
        "graph": {
            "construction": "five nearest sensors by great-circle coordinate distance",
            "neighbor_count": args.neighbors,
            "weights": "inverse distance, with distance floored at 50 m",
            "calibration": "per-neighbor nonnegative OLS scale/intercept fitted on first 14 days",
            "regional_outage": "hide the two closest graph neighbors during the target gap",
            "median_neighbor_distance_km": float(np.median(neighbor_distances[target_local])),
        },
        "chronos": {
            "model": "amazon/chronos-2",
            "device": device,
            "model_load_seconds": round(model_load_seconds, 2),
            "forward": "forecast gap from left context only",
            "two_sided": "blend left-context and reversed right-context forecasts across the gap",
        },
        "metrics": {
            "mae": "mean absolute error in original flow units",
            "rmse": "root mean squared error in original flow units",
            "wape_pct": "sum absolute error / sum absolute ground truth",
            "normalized_mae_pct": "MAE normalized by each sensor's first-14-day mean flow",
            "coverage_pct": "fraction of hidden values that received a prediction",
        },
        "limitations": [
            "Hidden observed windows approximate missing intervals; actual null values have no known truth.",
            "The spatial graph is coordinate k-nearest-neighbor, not a verified directed roadway graph.",
            "This coordinate file matches only part of the 8,600 HDF5 sensors; results describe matched sensors.",
            "Chronos-2 is used as a forecasting model: two-sided filling uses observations after each gap.",
        ],
        "summary": summary_rows,
    }
    return meta, summary_rows


def main() -> None:
    args = parse_args()
    if args.samples_per_length < 1 or args.target_pool < 1 or args.neighbors < 3:
        raise SystemExit("samples-per-length and target-pool must be positive; neighbors must be >= 3")
    if args.context < 1:
        raise SystemExit("context must be at least one timestep")
    if not args.input_h5.is_file():
        raise SystemExit(f"HDF5 file not found: {args.input_h5}")
    if not args.coordinates.is_file():
        raise SystemExit(f"Coordinate file not found: {args.coordinates}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata, rows = run_benchmark(args)
    json_path = args.output_dir / "benchmark.json"
    csv_path = args.output_dir / "summary.csv"
    json_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    columns = ["scenario", "gap_steps", "blocks", "points", "coverage_pct",
               "mae", "rmse", "wape_pct", "normalized_mae_pct", "method"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Chronos-2 device: {metadata['chronos']['device']}")
    print(f"Coordinate-matched sensors: {metadata['matched_sensor_count']:,}; "
          f"reliable (>=99.9% observed): {metadata['reliable_matched_sensor_count']:,}")
    print(f"Masked blocks: {metadata['total_gap_blocks']:,}; "
          f"lengths (minutes): {metadata['tested_gap_minutes']}")
    print(f"Graph median neighbor distance: {metadata['graph']['median_neighbor_distance_km']:.3f} km")
    print("\nOverall metrics (grouped by scenario and method):")
    print(f"{'Scenario':<19} {'Method':<38} {'MAE':>9} {'RMSE':>9} {'WAPE':>9} {'Coverage':>10}")
    for row in rows:
        if row["gap_steps"] != "all":
            continue
        print(f"{row['scenario']:<19} {row['method']:<38} {row['mae']:>9.3f} "
              f"{row['rmse']:>9.3f} {row['wape_pct']:>8.2f}% {row['coverage_pct']:>9.2f}%")
    print(f"\nDetailed metrics: {csv_path}")
    print(f"Benchmark metadata: {json_path}")


if __name__ == "__main__":
    main()
