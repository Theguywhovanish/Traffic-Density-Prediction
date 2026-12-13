"""Compare a causal graph autoregressive flow model with Chronos-2 on PEMS04.

The temporal split is chronological. The graph model is fitted only on the first
70% of the series. At each sampled test origin, both methods see observations
up to that origin; the graph model rolls its own predictions forward, while
Chronos-2 receives only the observed context and forecasts forward directly.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from chronos import Chronos2Pipeline
from scipy.optimize import nnls


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/pems04.npz"
DEFAULT_DISTANCE = ROOT / "data/raw/distance.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/pems04_ar_vs_chronos"
HORIZONS = (3, 6, 12)  # five-minute steps: 15, 30, 60 minutes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--distance", type=Path, default=DEFAULT_DISTANCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--context", type=int, default=288,
                        help="Chronos context length in five-minute steps (288 = 24 hours)")
    parser.add_argument("--origin-count", type=int, default=64,
                        help="Evenly spaced rolling forecast origins sampled from the test period")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--self-lags", type=int, default=12)
    parser.add_argument("--neighbor-lags", type=int, default=4,
                        help="Use upstream flows at origin, origin-1, ..., origin-(lags-1)")
    parser.add_argument("--max-flow-gain", type=float, default=0.98,
                        help="Cap the sum of nonnegative AR weights to keep recursive rollouts stable")
    return parser.parse_args()


def load_flow(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "data" not in archive.files:
            raise ValueError(f"Expected NPZ key 'data', got {archive.files}")
        tensor = np.asarray(archive["data"], dtype=np.float32)
    if tensor.ndim != 3 or tensor.shape[2] < 1:
        raise ValueError(f"Expected [time, sensor, channel] PEMS04 data, got {tensor.shape}")
    flow = tensor[:, :, 0]
    if not np.isfinite(flow).all() or np.any(flow < 0):
        raise ValueError("Flow channel must contain finite, nonnegative values")
    return flow


def read_directed_parents(path: Path, sensor_count: int) -> tuple[list[list[int]], list[dict]]:
    parents: list[set[int]] = [set() for _ in range(sensor_count)]
    edges_by_pair: dict[tuple[int, int], float] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"from", "to", "cost"}.issubset(reader.fieldnames or []):
            raise ValueError("distance.csv needs from,to,cost columns")
        for row in reader:
            source, target = int(row["from"]), int(row["to"])
            cost = float(row["cost"])
            if not (0 <= source < sensor_count and 0 <= target < sensor_count):
                raise ValueError(f"Edge {source}->{target} is outside 0..{sensor_count - 1}")
            if source == target or not np.isfinite(cost) or cost < 0:
                continue
            pair = (source, target)
            edges_by_pair[pair] = min(cost, edges_by_pair.get(pair, float("inf")))
            parents[target].add(source)
    edge_rows = [
        {"source": source, "target": target, "cost": cost}
        for (source, target), cost in sorted(edges_by_pair.items())
    ]
    return [sorted(nodes) for nodes in parents], edge_rows


def ar_feature_matrix(flow: np.ndarray, origins: np.ndarray, node: int,
                      parents: list[int], self_lags: int,
                      neighbor_lags: int) -> np.ndarray:
    columns = [flow[origins - lag, node] for lag in range(self_lags)]
    for source in parents:
        columns.extend(flow[origins - lag, source] for lag in range(neighbor_lags))
    return np.column_stack(columns).astype(np.float64)


def fit_graph_ar(flow: np.ndarray, parents: list[list[int]], train_end: int,
                 self_lags: int, neighbor_lags: int,
                 max_flow_gain: float, fit_start: int = 0,
                 anchor_models: list[dict] | None = None,
                 anchor_strength: float = 0.0) -> tuple[list[dict], dict]:
    """Fit one nonnegative one-step flow equation per node on a past-only interval.

    When ``anchor_models`` are supplied, a small quadratic penalty keeps the
    recent-window fit near the current champion. ``anchor_strength`` is the
    penalty weight relative to one training example.
    """
    first_origin = max(fit_start + self_lags - 1, fit_start + neighbor_lags - 1)
    # Each training target is at origin+1, so the latest target remains < train_end.
    origins = np.arange(first_origin, train_end - 1, dtype=np.int64)
    models: list[dict] = []
    total_features = 0
    clipped_models = 0
    for node, sources in enumerate(parents):
        X = ar_feature_matrix(flow, origins, node, sources, self_lags, neighbor_lags)
        y = flow[origins + 1, node].astype(np.float64)
        scales = np.maximum(np.std(X, axis=0), 1.0)
        target_scale = max(float(np.std(y)), float(np.mean(y)), 1.0)
        scaled_X = X / scales
        design = np.column_stack((scaled_X, np.ones(len(scaled_X), dtype=np.float64)))
        response = y / target_scale
        if anchor_models is not None and anchor_strength > 0:
            prior = anchor_models[node]["coefficients"] * scales / target_scale
            penalty = np.sqrt(len(y) * anchor_strength)
            regularizer = np.column_stack((np.eye(len(prior)) * penalty,
                                           np.zeros(len(prior), dtype=np.float64)))
            design = np.vstack((design, regularizer))
            response = np.concatenate((response, prior * penalty))
        weights, _ = nnls(
            design,
            response,
            maxiter=max(100, 10 * design.shape[1]),
        )
        coefficients = weights[:-1] * target_scale / scales
        intercept = float(weights[-1] * target_scale)

        # A row-sum cap makes the recursive network update contractive.
        coefficient_sum = float(coefficients.sum())
        if coefficient_sum > max_flow_gain:
            coefficients *= max_flow_gain / coefficient_sum
            intercept = max(float(np.mean(y - X @ coefficients)), 0.0)
            clipped_models += 1
        models.append({
            "coefficients": coefficients,
            "intercept": intercept,
            "parents": sources,
            "feature_count": int(len(coefficients)),
            "coefficient_sum": float(coefficients.sum()),
        })
        total_features += len(coefficients)

    metadata = {
        "training_start_index": int(fit_start),
        "training_examples_per_node": int(len(origins)),
        "training_target_index_first": int(origins[0] + 1),
        "training_target_index_last_exclusive": int(origins[-1] + 2),
        "self_lags": self_lags,
        "neighbor_lags": neighbor_lags,
        "mean_features_per_node": float(total_features / len(models)),
        "models_capped_for_recursive_stability": clipped_models,
        "max_flow_gain": max_flow_gain,
        "coefficient_sign_constraint": "all flow and intercept coefficients are nonnegative",
    }
    return models, metadata


def predict_graph_ar(flow: np.ndarray, origin: int, models: list[dict],
                     self_lags: int, neighbor_lags: int,
                     max_horizon: int) -> np.ndarray:
    """Recursively forecast all nodes; after origin, feed predictions only."""
    sensor_count = flow.shape[1]
    history_length = max(self_lags, neighbor_lags)
    history = flow[origin - history_length + 1:origin + 1].astype(np.float64).copy()
    if history.shape != (history_length, sensor_count):
        raise ValueError(f"Insufficient past flow history at origin {origin}")

    forecasts = np.empty((max_horizon, sensor_count), dtype=np.float32)
    for step in range(max_horizon):
        next_values = np.empty(sensor_count, dtype=np.float64)
        for node, model in enumerate(models):
            sources = model["parents"]
            features = [history[-1 - lag, node] for lag in range(self_lags)]
            for source in sources:
                features.extend(history[-1 - lag, source] for lag in range(neighbor_lags))
            estimate = model["intercept"] + float(np.dot(model["coefficients"], features))
            next_values[node] = max(estimate, 0.0)
        forecasts[step] = next_values.astype(np.float32)
        history = np.vstack((history[1:], next_values))
    return forecasts


def forecast_chronos(pipeline: Chronos2Pipeline, flow: np.ndarray,
                     origins: np.ndarray, context: int, max_horizon: int,
                     batch_size: int) -> tuple[np.ndarray, float]:
    sensor_count = flow.shape[1]
    forecasts = np.empty((len(origins), sensor_count, max_horizon), dtype=np.float32)
    quantiles = np.asarray(pipeline.quantiles, dtype=np.float64)
    median_index = int(np.argmin(np.abs(quantiles - 0.5)))
    started = time.time()
    for index, origin in enumerate(origins):
        history = flow[int(origin) - context + 1:int(origin) + 1]
        if history.shape[0] != context:
            raise ValueError(f"Chronos context crosses the beginning of the series at {origin}")
        if int(origin) < 0 or int(origin) + max_horizon >= len(flow):
            raise ValueError(f"Forecast at {origin} exceeds the available series")
        inputs = [history[:, sensor].astype(np.float32, copy=False) for sensor in range(sensor_count)]
        predicted = pipeline.predict(
            inputs,
            prediction_length=max_horizon,
            context_length=context,
            batch_size=batch_size,
        )
        for sensor in range(sensor_count):
            values = predicted[sensor][0, median_index].detach().cpu().numpy()
            forecasts[index, sensor] = np.maximum(values, 0.0).astype(np.float32)
        if (index + 1) % 8 == 0 or index + 1 == len(origins):
            print(f"Chronos-2 forecast origins: {index + 1}/{len(origins)}", flush=True)
    return forecasts, time.time() - started


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    y = np.asarray(actual, dtype=np.float64).reshape(-1)
    yhat = np.asarray(predicted, dtype=np.float64).reshape(-1)
    error = yhat - y
    denominator = float(np.sum(np.abs(y)))
    total_sum_squares = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "samples": int(len(y)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "wape_pct": 100.0 * float(np.sum(np.abs(error))) / max(denominator, 1e-9),
        "r2_pooled": 1.0 - float(np.sum(error ** 2)) / total_sum_squares
        if total_sum_squares > 1e-12 else None,
        "actual_mean": float(np.mean(y)),
    }


def build_summary(flow: np.ndarray, origins: np.ndarray,
                  predictions: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for horizon in HORIZONS:
        actual = flow[origins + horizon, :]
        methods = {
            "graph_ar_flow_balance": predictions["graph_ar_flow_balance"][:, :, horizon - 1],
            "chronos2_zero_shot": predictions["chronos2_zero_shot"][:, :, horizon - 1],
            "last_value_persistence": np.repeat(flow[origins, :][:, :, None], 1, axis=2)[:, :, 0],
        }
        for method, predicted in methods.items():
            rows.append({
                "method": method,
                "horizon_steps": horizon,
                "horizon_minutes": horizon * 5,
                "forecast_origins": int(len(origins)),
                **metrics(actual, predicted),
            })
    return rows


def write_report(path: Path, metadata: dict, rows: list[dict]) -> None:
    methods = ("graph_ar_flow_balance", "chronos2_zero_shot", "last_value_persistence")
    lines = [
        "# PEMS04 graph autoregression vs Chronos-2", "",
        f"PEMS04 flow forecast on {metadata['sensor_count']} sensors "
        f"(node IDs 0–{metadata['sensor_count'] - 1}), with a chronological "
        f"{metadata['train_ratio']:.0%}/{1 - metadata['train_ratio']:.0%} split. "
        f"The first {metadata['train_end']} of {metadata['time_steps']} ticks train the graph model; "
        f"the remaining {metadata['test_steps']} ticks form the test period.", "",
        f"Evaluation uses {metadata['forecast_origins']} evenly spaced origins within the test period, "
        f"all sensors at each origin ({metadata['forecast_origins'] * metadata['sensor_count']:,} sensor-origin pairs per horizon). "
        "At each origin, only readings through that origin are inputs. The target values are used only for scoring.", "",
        "## Models", "",
        "- **Graph AR flow balance:** one-step, per-node nonnegative least-squares equations using the node's previous "
        f"{metadata['graph_ar']['self_lags']} flow readings and the directed graph parents' previous "
        f"{metadata['graph_ar']['neighbor_lags']} readings. The equation is fitted only on the training portion. "
        "The whole graph is recursively rolled forward for 12 steps, feeding predictions (never actual future readings) "
        "back as inputs. A row-sum cap controls recursive instability.",
        f"- **Chronos-2:** pretrained zero-shot model, with a {metadata['chronos_context_steps']}-step "
        f"({metadata['chronos_context_steps'] * 5}-minute) observed context ending at each origin; it predicts 12 steps ahead directly.",
        "- **Persistence:** repeats the last observed flow at the origin as a simple reference.",
        "- The full directed PEMS04 `distance.csv` graph is used (all sensors); it has no lane counts or turn ratios. "
        "The graph AR coefficients are learned from training data and nonnegative, so this is a graph-constrained flow-balance model, "
        "not exact physical conservation at every road junction.", "",
        "## Results", "",
        "Flow is measured in vehicles per five-minute interval. R² is pooled across sensor-origin pairs at each horizon; "
        "it can be negative when a method is worse than predicting the test-slice mean.", "",
        "| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Samples |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        for method in methods:
            row = next(item for item in rows if item["horizon_steps"] == horizon and item["method"] == method)
            lines.append(
                f"| {row['horizon_minutes']} min | {method} | {row['mae']:.3f} | "
                f"{row['rmse']:.3f} | {row['wape_pct']:.2f}% | {row['r2_pooled']:.4f} | {row['samples']:,} |"
            )
    lines.extend(["", "## Result", ""])
    chronos_wins = True
    for horizon in HORIZONS:
        ar_row = next(item for item in rows if item["horizon_steps"] == horizon and item["method"] == "graph_ar_flow_balance")
        chrono_row = next(item for item in rows if item["horizon_steps"] == horizon and item["method"] == "chronos2_zero_shot")
        persistence_row = next(item for item in rows if item["horizon_steps"] == horizon and item["method"] == "last_value_persistence")
        beats_ar = all(chrono_row[metric] < ar_row[metric] for metric in ("mae", "rmse", "wape_pct"))
        chronos_wins &= beats_ar
        lines.append(
            f"At {horizon * 5} minutes, Chronos-2 MAE is {chrono_row['mae']:.2f} "
            f"versus {ar_row['mae']:.2f} for graph AR and {persistence_row['mae']:.2f} for persistence."
        )
    if chronos_wins:
        lines.append("Chronos-2 has lower MAE, RMSE, and WAPE than graph AR at all evaluated horizons.")
    lines.append(
        f"Chronos-2 used {metadata['chronos_inference_seconds']:.1f}s on {metadata['chronos_device']} "
        f"for {metadata['forecast_origins']} origins ({metadata['chronos_inference_seconds'] / max(metadata['forecast_origins'], 1):.2f}s/origin across all sensors); "
        f"graph AR fitting took {metadata['graph_fit_seconds']:.1f}s."
    )
    lines.extend(["", "## Leakage controls and limits", ""])
    lines.extend([
        f"- Train targets are indices below {metadata['train_end']}; no AR fitting row has a target in the test period.",
        "- Chronos context ends exactly at the forecast origin. Every requested target is later than that origin.",
        "- For the graph AR forecast, only predictions are appended after an origin; actual test readings are read again only when a later rolling forecast origin is issued.",
        "- The NPZ contains 307 nodes indexed 0–306. The benchmark keeps every node; no sensor is silently removed.",
        "- Chronos-2 is pretrained and not fine-tuned on this PEMS04 training split. This comparison measures zero-shot Chronos against a PEMS04-fitted graph model.",
        "- The fixed, evenly spaced test origins give a reproducible sampled rolling-origin evaluation, not a score over every possible five-minute origin.",
        "- The PEMS04 graph records sensor adjacency and distance, not measured turn fractions or complete road link flows. Results do not establish exact junction-level conservation.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.data.is_file() or not args.distance.is_file():
        raise SystemExit("PEMS04 data or distance.csv is missing")
    if not 0.5 < args.train_ratio < 0.95:
        raise SystemExit("train-ratio must be between 0.5 and 0.95")
    if min(args.context, args.origin_count, args.batch_size, args.self_lags, args.neighbor_lags) < 1:
        raise SystemExit("context, origins, batch-size, and lag settings must be positive")
    if not 0 < args.max_flow_gain <= 1:
        raise SystemExit("max-flow-gain must be in (0, 1]")

    started = time.time()
    flow = load_flow(args.data)
    time_steps, sensor_count = flow.shape
    train_end = int(time_steps * args.train_ratio)
    first_origin = train_end - 1
    last_origin = time_steps - max(HORIZONS) - 1
    if first_origin - args.context + 1 < 0 or last_origin < first_origin:
        raise ValueError("Dataset is too short for the context and requested split")
    origins = np.unique(np.linspace(
        first_origin, last_origin, num=min(args.origin_count, last_origin - first_origin + 1),
        dtype=np.int64,
    ))
    parents, edges = read_directed_parents(args.distance, sensor_count)
    print(
        f"Dataset: {time_steps:,} ticks x {sensor_count} sensors; split={train_end}/{time_steps - train_end}; "
        f"directed graph edges={len(edges)}; sampled origins={len(origins)}.",
        flush=True,
    )

    fit_started = time.time()
    models, graph_metadata = fit_graph_ar(
        flow, parents, train_end, args.self_lags, args.neighbor_lags,
        args.max_flow_gain,
    )
    fit_seconds = time.time() - fit_started
    print(f"Fitted 1-step graph AR models for {sensor_count} nodes in {fit_seconds:.1f}s.", flush=True)

    ar_predictions = np.empty((len(origins), sensor_count, max(HORIZONS)), dtype=np.float32)
    for index, origin in enumerate(origins):
        ar_predictions[index] = predict_graph_ar(
            flow, int(origin), models, args.self_lags, args.neighbor_lags,
            max(HORIZONS),
        ).T
        if (index + 1) % 16 == 0 or index + 1 == len(origins):
            print(f"Graph AR rollout origins: {index + 1}/{len(origins)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading amazon/chronos-2 on {device}...", flush=True)
    chrono_load_start = time.time()
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
    chrono_load_seconds = time.time() - chrono_load_start
    chronos_predictions, chrono_inference_seconds = forecast_chronos(
        pipeline, flow, origins, args.context, max(HORIZONS), args.batch_size,
    )
    del pipeline

    persistence = np.repeat(flow[origins, :, None], max(HORIZONS), axis=2).astype(np.float32)
    predictions = {
        "graph_ar_flow_balance": ar_predictions,
        "chronos2_zero_shot": chronos_predictions,
        "last_value_persistence": persistence,
    }
    rows = build_summary(flow, origins, predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prediction_path = args.output_dir / "forecast_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "origin_index", "target_index", "sensor_index", "horizon_steps",
            "horizon_minutes", "actual_flow", "graph_ar_flow_balance",
            "chronos2_zero_shot", "last_value_persistence",
        ])
        for origin_index, origin in enumerate(origins):
            for horizon in HORIZONS:
                target_index = int(origin) + horizon
                for sensor in range(sensor_count):
                    writer.writerow([
                        int(origin), target_index, sensor, horizon, horizon * 5,
                        float(flow[target_index, sensor]),
                        float(ar_predictions[origin_index, sensor, horizon - 1]),
                        float(chronos_predictions[origin_index, sensor, horizon - 1]),
                        float(persistence[origin_index, sensor, horizon - 1]),
                    ])

    metadata = {
        "dataset": str(args.data),
        "distance_graph": str(args.distance),
        "time_steps": int(time_steps),
        "sensor_count": int(sensor_count),
        "sensor_indices": [0, sensor_count - 1],
        "channels_used": ["flow"],
        "flow_units": "vehicles per five-minute interval",
        "train_ratio": args.train_ratio,
        "train_end": train_end,
        "test_start": train_end,
        "test_steps": time_steps - train_end,
        "forecast_origins": int(len(origins)),
        "forecast_origin_indices": [int(value) for value in origins],
        "points_per_horizon": int(len(origins) * sensor_count),
        "horizon_steps": list(HORIZONS),
        "horizon_minutes": [value * 5 for value in HORIZONS],
        "graph_edge_count": len(edges),
        "graph_parent_count_min": min((len(value) for value in parents), default=0),
        "graph_parent_count_median": float(np.median([len(value) for value in parents])),
        "graph_parent_count_max": max((len(value) for value in parents), default=0),
        "graph_ar": graph_metadata,
        "chronos_model": "amazon/chronos-2",
        "chronos_zero_shot_on_pems04": True,
        "chronos_device": device,
        "chronos_context_steps": args.context,
        "chronos_batch_size": args.batch_size,
        "chronos_model_load_seconds": round(chrono_load_seconds, 2),
        "chronos_inference_seconds": round(chrono_inference_seconds, 2),
        "graph_fit_seconds": round(fit_seconds, 2),
        "leakage_checks": {
            "graph_fit_targets_below_train_end": True,
            "chronos_context_includes_only_indices_at_or_before_origin": True,
            "graph_recursive_test_inputs_after_origin_are_model_predictions": True,
            "actual_test_values_used_only_as_labels_or_at_later_rolling_origins": True,
        },
        "elapsed_seconds": round(time.time() - started, 2),
        "summary": rows,
        "outputs": {"summary": "summary.csv", "predictions": "forecast_predictions.csv"},
    }
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8",
    )
    columns = [
        "method", "horizon_steps", "horizon_minutes", "forecast_origins", "samples",
        "mae", "rmse", "wape_pct", "r2_pooled", "actual_mean",
    ]
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    write_report(args.output_dir / "report.md", metadata, rows)
    print(f"Report: {args.output_dir / 'report.md'}", flush=True)
    print(f"Summary: {args.output_dir / 'summary.csv'}", flush=True)
    print(f"Predictions: {prediction_path}", flush=True)


if __name__ == "__main__":
    main()
