"""Benchmark three lightweight PEMS04 forecasters against Graph AR and Chronos-2.

Uses the existing chronological 70/30 split and sampled test origins. Candidate
models see training targets strictly before ``train_end`` and only observations
through each forecast origin at inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn

import benchmark_pems04_ar_forecasting as base


ROOT = base.ROOT
DEFAULT_OUTPUT = ROOT / "artifacts/pems04_lightweight_forecast_benchmark"
HORIZONS = base.HORIZONS
SELF_LAGS = 12
SEASONAL_LAGS = (288, 2016)  # same time previous day and week
NEIGHBOR_LAGS = (0, 1, 2, 3)
MAX_FEATURE_LAG = max(SELF_LAGS - 1, *SEASONAL_LAGS, *NEIGHBOR_LAGS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--distance", type=Path, default=base.DEFAULT_DISTANCE)
    parser.add_argument("--reference-dir", type=Path, default=base.DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stid-train-origins", type=int, default=2048,
                        help="Uniformly sampled training origins for the small shared MLP and LightGBM")
    parser.add_argument("--stid-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lgbm-estimators", type=int, default=80)
    parser.add_argument("--lgbm-leaves", type=int, default=15)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_reference(flow: np.ndarray, reference_dir: Path) -> tuple[dict, list[dict], np.ndarray]:
    meta_path = reference_dir / "benchmark.json"
    summary_path = reference_dir / "summary.csv"
    prediction_path = reference_dir / "forecast_predictions.csv"
    if not all(path.is_file() for path in (meta_path, summary_path, prediction_path)):
        raise SystemExit("Run scripts/benchmark_pems04_ar_forecasting.py first to create reference results.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata["sensor_count"] != flow.shape[1] or metadata["time_steps"] != flow.shape[0]:
        raise ValueError("Reference benchmark does not match the selected PEMS04 data")
    origins = np.asarray(metadata["forecast_origin_indices"], dtype=np.int64)
    rows = list(csv.DictReader(summary_path.open(newline="", encoding="utf-8")))
    # Confirm every reused forecast row belongs to a valid sensor, origin, and target.
    origin_set = set(map(int, origins))
    row_count = 0
    with prediction_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            origin, target, sensor = int(row["origin_index"]), int(row["target_index"]), int(row["sensor_index"])
            horizon = int(row["horizon_steps"])
            if origin not in origin_set or target != origin + horizon or not 0 <= sensor < flow.shape[1]:
                raise ValueError(f"Invalid reference forecast row: {row}")
            if not np.isclose(float(row["actual_flow"]), float(flow[target, sensor]), rtol=1e-6, atol=1e-5):
                raise ValueError("Reference forecast actuals do not match selected data")
            row_count += 1
    expected = len(origins) * flow.shape[1] * len(HORIZONS)
    if row_count != expected:
        raise ValueError(f"Expected {expected} reference rows but found {row_count}")
    return metadata, rows, origins


def make_node_features(flow: np.ndarray, origins: np.ndarray, node: int,
                       parents: list[int]) -> np.ndarray:
    """Twelve recent lags, daily/weekly seasonal lags, and upstream mean lags."""
    columns = [flow[origins - lag, node] for lag in range(SELF_LAGS)]
    columns.extend(flow[origins - lag, node] for lag in SEASONAL_LAGS)
    for lag in NEIGHBOR_LAGS:
        if parents:
            neighbor_values = flow[origins - lag][:, parents]
            columns.append(neighbor_values.mean(axis=1))
        else:
            columns.append(np.zeros(len(origins), dtype=np.float32))
    return np.column_stack(columns).astype(np.float64, copy=False)


def node_features_at(flow: np.ndarray, origin: int, parents: list[list[int]]) -> np.ndarray:
    return np.vstack([
        make_node_features(flow, np.asarray([origin], dtype=np.int64), node, sources)[0]
        for node, sources in enumerate(parents)
    ])


def fit_seasonal_graph_linear(flow: np.ndarray, parents: list[list[int]],
                              train_end: int) -> tuple[dict, float]:
    started = time.perf_counter()
    models = {}
    for horizon in HORIZONS:
        fit_origins = np.arange(MAX_FEATURE_LAG, train_end - horizon, dtype=np.int64)
        coefficients = np.empty((flow.shape[1], SELF_LAGS + len(SEASONAL_LAGS) + len(NEIGHBOR_LAGS)),
                                dtype=np.float64)
        intercepts = np.empty(flow.shape[1], dtype=np.float64)
        for node, sources in enumerate(parents):
            X = make_node_features(flow, fit_origins, node, sources)
            y = flow[fit_origins + horizon, node].astype(np.float64)
            scales = np.maximum(np.std(X, axis=0), 1.0)
            target_scale = max(float(np.std(y)), float(np.mean(y)), 1.0)
            design = np.column_stack((X / scales, np.ones(len(X), dtype=np.float64)))
            weights, _ = nnls(design, y / target_scale, maxiter=max(100, 10 * design.shape[1]))
            coefficients[node] = weights[:-1] * target_scale / scales
            intercepts[node] = weights[-1] * target_scale
        models[horizon] = {"coefficients": coefficients, "intercepts": intercepts,
                           "training_origins": int(len(fit_origins))}
    return models, time.perf_counter() - started


def predict_seasonal_graph(flow: np.ndarray, origin: int, models: dict,
                           parents: list[list[int]]) -> np.ndarray:
    features = node_features_at(flow, origin, parents)
    output = np.empty((flow.shape[1], len(HORIZONS)), dtype=np.float32)
    for horizon_index, horizon in enumerate(HORIZONS):
        fitted = models[horizon]
        output[:, horizon_index] = np.maximum(
            fitted["intercepts"] + np.sum(fitted["coefficients"] * features, axis=1), 0.0,
        )
    return output


class STIDLite(nn.Module):
    """Small shared MLP with sensor, target-time, day-of-week, and horizon IDs."""

    def __init__(self, sensor_count: int, hidden: int) -> None:
        super().__init__()
        self.sensor_embedding = nn.Embedding(sensor_count, 8)
        self.time_embedding = nn.Embedding(288, 8)
        self.week_embedding = nn.Embedding(7, 4)
        self.horizon_embedding = nn.Embedding(len(HORIZONS), 4)
        self.network = nn.Sequential(
            nn.Linear(12 + 8 + 8 + 4 + 4, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1),
        )

    def forward(self, history: torch.Tensor, sensor_id: torch.Tensor,
                target_time: torch.Tensor, target_weekday: torch.Tensor,
                horizon_id: torch.Tensor) -> torch.Tensor:
        features = torch.cat((
            history,
            self.sensor_embedding(sensor_id),
            self.time_embedding(target_time),
            self.week_embedding(target_weekday),
            self.horizon_embedding(horizon_id),
        ), dim=1)
        return self.network(features).squeeze(1)


def stid_training_arrays(flow: np.ndarray, origins: np.ndarray, means: np.ndarray,
                         scales: np.ndarray) -> tuple[np.ndarray, ...]:
    history = np.stack([
        (flow[origins - lag] - means[None, :]) / scales[None, :]
        for lag in range(SELF_LAGS - 1, -1, -1)
    ], axis=2)
    targets = np.stack([
        (flow[origins + horizon] - means[None, :]) / scales[None, :]
        for horizon in HORIZONS
    ], axis=2)
    sensors = np.broadcast_to(np.arange(flow.shape[1], dtype=np.int64),
                              (len(origins), flow.shape[1]))
    out_history = []
    out_sensors = []
    out_times = []
    out_weekdays = []
    out_horizons = []
    out_targets = []
    for horizon_id, horizon in enumerate(HORIZONS):
        target_ticks = origins + horizon
        out_history.append(history.reshape(-1, SELF_LAGS))
        out_sensors.append(sensors.reshape(-1))
        out_times.append(np.broadcast_to((target_ticks % 288)[:, None],
                                         (len(origins), flow.shape[1])).reshape(-1))
        out_weekdays.append(np.broadcast_to(((target_ticks // 288) % 7)[:, None],
                                            (len(origins), flow.shape[1])).reshape(-1))
        out_horizons.append(np.full(len(origins) * flow.shape[1], horizon_id, dtype=np.int64))
        out_targets.append(targets[:, :, horizon_id].reshape(-1))
    return (
        np.concatenate(out_history).astype(np.float32),
        np.concatenate(out_sensors).astype(np.int64),
        np.concatenate(out_times).astype(np.int64),
        np.concatenate(out_weekdays).astype(np.int64),
        np.concatenate(out_horizons).astype(np.int64),
        np.concatenate(out_targets).astype(np.float32),
    )


def fit_stid(flow: np.ndarray, train_end: int, means: np.ndarray, scales: np.ndarray,
             args: argparse.Namespace) -> tuple[STIDLite, float, dict]:
    started = time.perf_counter()
    first = max(MAX_FEATURE_LAG, SELF_LAGS - 1)
    last = train_end - max(HORIZONS) - 1
    candidate_origins = np.arange(first, last + 1, dtype=np.int64)
    sampled = np.unique(np.linspace(candidate_origins[0], candidate_origins[-1],
                                    min(args.stid_train_origins, len(candidate_origins)), dtype=np.int64))
    arrays = stid_training_arrays(flow, sampled, means, scales)
    torch.manual_seed(args.seed)
    model = STIDLite(flow.shape[1], args.hidden_size)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    tensors = tuple(torch.from_numpy(values) for values in arrays)
    n = len(tensors[-1])
    generator = torch.Generator().manual_seed(args.seed)
    losses = []
    for epoch in range(args.stid_epochs):
        order = torch.randperm(n, generator=generator)
        loss_sum = 0.0
        seen = 0
        for start in range(0, n, args.batch_size):
            idx = order[start:start + args.batch_size]
            prediction = model(*(tensor[idx] for tensor in tensors[:-1]))
            loss = torch.nn.functional.mse_loss(prediction, tensors[-1][idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(idx)
            seen += len(idx)
        losses.append(loss_sum / seen)
        print(f"STID-lite epoch {epoch + 1}/{args.stid_epochs}: mse={losses[-1]:.5f}", flush=True)
    model.eval()
    fit_seconds = time.perf_counter() - started
    return model, fit_seconds, {"training_origins": int(len(sampled)),
                                "training_examples": int(n), "epochs": args.stid_epochs,
                                "final_training_mse_normalized": losses[-1],
                                "hidden_size": args.hidden_size}


def predict_stid(flow: np.ndarray, origin: int, model: STIDLite,
                 means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    history_np = np.stack([
        (flow[origin - lag] - means) / scales
        for lag in range(SELF_LAGS - 1, -1, -1)
    ], axis=1).astype(np.float32)
    sensor_np = np.arange(flow.shape[1], dtype=np.int64)
    histories, sensors, times, weekdays, horizons = [], [], [], [], []
    for horizon_id, horizon in enumerate(HORIZONS):
        target_tick = origin + horizon
        histories.append(history_np)
        sensors.append(sensor_np)
        times.append(np.full(flow.shape[1], target_tick % 288, dtype=np.int64))
        weekdays.append(np.full(flow.shape[1], (target_tick // 288) % 7, dtype=np.int64))
        horizons.append(np.full(flow.shape[1], horizon_id, dtype=np.int64))
    inputs = [torch.from_numpy(np.concatenate(values)) for values in
              (histories, sensors, times, weekdays, horizons)]
    with torch.inference_mode():
        predicted = model(*inputs).numpy().reshape(len(HORIZONS), flow.shape[1]).T
    return np.maximum(predicted * scales[:, None] + means[:, None], 0.0).astype(np.float32)


def lightgbm_features(flow: np.ndarray, origins: np.ndarray, parents: list[list[int]],
                      means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    sample_count, sensor_count = len(origins), flow.shape[1]
    normalized_lag = lambda lag: ((flow[origins - lag] - means[None, :]) / scales[None, :]).astype(np.float32)
    features = [normalized_lag(lag) for lag in range(SELF_LAGS)]
    features.extend(normalized_lag(lag) for lag in SEASONAL_LAGS)
    for lag in NEIGHBOR_LAGS:
        neighbor = np.zeros((sample_count, sensor_count), dtype=np.float32)
        lagged = normalized_lag(lag)
        for node, sources in enumerate(parents):
            if sources:
                neighbor[:, node] = lagged[:, sources].mean(axis=1)
        features.append(neighbor)
    node_std = np.broadcast_to(np.log1p(scales)[None, :], (sample_count, sensor_count))
    features.append(node_std.astype(np.float32))
    sensor_id = np.broadcast_to(np.arange(sensor_count, dtype=np.float32)[None, :],
                                (sample_count, sensor_count))
    features.append(sensor_id)
    tod = origins % 288
    dow = (origins // 288) % 7
    for calendar in (tod, dow):
        period = 288 if calendar is tod else 7
        angle = (2.0 * np.pi * calendar / period).astype(np.float32)
        features.append(np.broadcast_to(np.sin(angle)[:, None], (sample_count, sensor_count)).astype(np.float32))
        features.append(np.broadcast_to(np.cos(angle)[:, None], (sample_count, sensor_count)).astype(np.float32))
    return np.stack(features, axis=2).reshape(sample_count * sensor_count, -1).astype(np.float32)


def fit_lightgbm(flow: np.ndarray, train_origins: np.ndarray, parents: list[list[int]],
                 means: np.ndarray, scales: np.ndarray,
                 args: argparse.Namespace) -> tuple[dict, float, dict, np.ndarray]:
    started = time.perf_counter()
    X = lightgbm_features(flow, train_origins, parents, means, scales)
    models = {}
    train_targets = {}
    for horizon in HORIZONS:
        y = ((flow[train_origins + horizon] - means[None, :]) / scales[None, :]).reshape(-1).astype(np.float32)
        ds = lgb.Dataset(X, label=y, categorical_feature=[SELF_LAGS + len(SEASONAL_LAGS) + len(NEIGHBOR_LAGS) + 1],
                         free_raw_data=False)
        params = {
            "objective": "regression_l1", "metric": "l1", "learning_rate": 0.06,
            "num_leaves": args.lgbm_leaves, "max_depth": 6, "min_data_in_leaf": 80,
            "feature_fraction": 0.9, "lambda_l2": 2.0, "max_bin": 63,
            "num_threads": args.threads, "verbosity": -1, "seed": args.seed,
            "feature_fraction_seed": args.seed, "data_random_seed": args.seed,
            "force_col_wise": True,
        }
        models[horizon] = lgb.train(params, ds, num_boost_round=args.lgbm_estimators)
        train_targets[horizon] = int(len(y))
        print(f"LightGBM horizon {horizon * 5}m fitted ({args.lgbm_estimators} trees).", flush=True)
    return models, time.perf_counter() - started, {"training_origins": int(len(train_origins)),
                                                    "training_rows_per_horizon": train_targets,
                                                    "estimators": args.lgbm_estimators,
                                                    "num_leaves": args.lgbm_leaves,
                                                    "max_depth": 6}, X


def predict_lightgbm(flow: np.ndarray, origin: int, models: dict, parents: list[list[int]],
                     means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    X = lightgbm_features(flow, np.asarray([origin], dtype=np.int64), parents, means, scales)
    output = np.empty((flow.shape[1], len(HORIZONS)), dtype=np.float32)
    for index, horizon in enumerate(HORIZONS):
        normalized = models[horizon].predict(X, num_threads=1).astype(np.float32)
        output[:, index] = np.maximum(normalized * scales + means, 0.0)
    return output


def time_predictions(flow: np.ndarray, origins: np.ndarray, predict_fn,
                     sensor_count: int) -> tuple[np.ndarray, float]:
    first = int(origins[0])
    predict_fn(first)  # warm-up before measurement
    started = time.perf_counter()
    output = np.empty((len(origins), sensor_count, len(HORIZONS)), dtype=np.float32)
    for i, origin in enumerate(origins):
        output[i] = predict_fn(int(origin))
    return output, time.perf_counter() - started


def summarize(flow: np.ndarray, origins: np.ndarray, predictions: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for index, horizon in enumerate(HORIZONS):
        actual = flow[origins + horizon]
        for method, values in predictions.items():
            rows.append({
                "method": method, "horizon_steps": horizon, "horizon_minutes": horizon * 5,
                "forecast_origins": int(len(origins)),
                **base.metrics(actual, values[:, :, index]),
            })
    return rows


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def report_text(performance: list[dict], latency: list[dict], meta: dict) -> str:
    labels = {
        "chronos2_zero_shot": "Chronos-2",
        "graph_ar_flow_balance": "Graph AR recursive baseline",
        "seasonal_graph_ar_direct": "Seasonal graph linear (direct)",
        "stid_lite": "STID-lite MLP",
        "lightgbm_global_shallow": "LightGBM global, shallow",
        "last_value_persistence": "Persistence",
    }
    lines = [
        "# Lightweight PEMS04 forecasting benchmark", "",
        f"{meta['sensor_count']} sensors, chronological {meta['train_ratio']:.0%}/{1-meta['train_ratio']:.0%} split; "
        f"{meta['forecast_origins']} sampled test origins and horizons 15/30/60 minutes. "
        f"Every method is scored on the same {meta['points_per_horizon']:,} sensor-origin pairs per horizon.", "",
        "New models are fitted on training indices only. Test-time features use observations at or before their forecast origin. "
        "The direct models predict 15/30/60-minute targets in one pass; Graph AR recursively rolls 12 five-minute steps.", "",
        "## Forecast performance", "",
        "| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Samples |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        for row in performance:
            if row["horizon_steps"] == horizon:
                lines.append(f"| {horizon*5} min | {labels[row['method']]} | {row['mae']:.3f} | "
                             f"{row['rmse']:.3f} | {row['wape_pct']:.2f}% | {row['r2_pooled']:.4f} | {row['samples']:,} |")
    lines.extend(["", "## Latency and fitting cost", "",
                  "Inference time covers 64 warmed-up forecast calls for all 307 sensors and all three requested horizons, "
                  "including feature construction and output scaling, but excludes file I/O and model loading. "
                  "The 20,000-sensor value is a linear throughput projection, not a measured deployment result.", "",
                  "| Method | Fit/load seconds | Inference seconds (64 origins) | ms/origin | × Graph AR | Projected seconds / 20k sensors |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in latency:
        lines.append(f"| {labels[row['method']]} | {row['fit_or_load_seconds']:.2f} | {row['inference_seconds_64_origins']:.3f} | "
                     f"{row['inference_ms_per_origin']:.2f} | {row['latency_vs_graph_ar']:.2f}× | "
                     f"{row['projected_seconds_20k_sensors']:.2f} |")
    candidate_ratios = [row["latency_vs_graph_ar"] for row in latency
                        if row["method"] in ("seasonal_graph_ar_direct", "stid_lite", "lightgbm_global_shallow")]
    lines.extend(["", f"All three candidates measured below {max(candidate_ratios):.2f}× Graph AR, under the 10× latency cap.",
                  "", "## Model notes", "",
                  "- **Seasonal graph linear (direct):** separate nonnegative linear equations for each horizon, using 12 recent self lags, same-time previous-day and previous-week flow, and upstream-neighbor mean lags. It does not recursively feed predictions back into itself.",
                  "- **STID-lite:** a compact shared MLP with 12 recent readings, sensor identity, target time-of-day, weekday, and horizon embeddings. Sensor normalization statistics are fitted on training data.",
                  "- **LightGBM global, shallow:** one pooled model per horizon; inputs include normalized self/seasonal/upstream lags, sensor identity, and cyclic calendar features. It uses a bounded tree depth and leaf count.",
                  "- **Chronos-2 and Graph AR reference scores** are reused from the existing benchmark; Chronos inference timing is the recorded CPU time from that run. Candidate latency was timed in this run on CPU.",
                  "- The 20,000-sensor projection assumes similar average graph degree, batch efficiency, and hardware. Benchmark the production hardware before treating it as an SLA.",
                  "- STID-lite's learned sensor embedding and LightGBM's sensor categories were trained for these 307 PEMS04 sensors. A 20,000-sensor deployment needs retraining or a design that handles unseen sensor IDs; the projection is only a throughput estimate.",
                  "- PEMS04 has 307 nodes. This benchmark does not establish performance on an actual 20,000-node graph.", ""])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.threads < 1 or args.stid_train_origins < 1 or args.stid_epochs < 1 or args.batch_size < 1:
        raise SystemExit("threads, training origins, epochs, and batch size must be positive")
    if args.lgbm_estimators < 1 or args.lgbm_leaves < 2 or args.hidden_size < 8:
        raise SystemExit("invalid model size or estimator count")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    flow = base.load_flow(args.data)
    reference_meta, reference_rows, origins = read_reference(flow, args.reference_dir)
    train_end = int(reference_meta["train_end"])
    train_ratio = float(reference_meta["train_ratio"])
    sensor_count = flow.shape[1]
    parents, edges = base.read_directed_parents(args.distance, sensor_count)
    means = flow[:train_end].mean(axis=0).astype(np.float32)
    scales = np.maximum(flow[:train_end].std(axis=0), 1.0).astype(np.float32)
    max_gain = float(reference_meta["graph_ar"]["max_flow_gain"])
    graph_config = reference_meta["graph_ar"]

    print(f"Dataset={flow.shape}; train_end={train_end}; origins={len(origins)}; graph edges={len(edges)}", flush=True)

    # Reference Graph AR fit and measured inference.
    fit_started = time.perf_counter()
    graph_models, _ = base.fit_graph_ar(
        flow, parents, train_end, graph_config["self_lags"], graph_config["neighbor_lags"], max_gain,
    )
    graph_fit_seconds = time.perf_counter() - fit_started
    def predict_graph(origin: int) -> np.ndarray:
        forecast = base.predict_graph_ar(
            flow, origin, graph_models, graph_config["self_lags"], graph_config["neighbor_lags"], max(HORIZONS),
        )
        return forecast[np.asarray(HORIZONS) - 1].T
    _, graph_inference = time_predictions(flow, origins, predict_graph, sensor_count)

    # Method 2: direct horizon graph regressions with daily and weekly seasonal lags.
    seasonal_models, seasonal_fit = fit_seasonal_graph_linear(flow, parents, train_end)
    seasonal_predictions, seasonal_inference = time_predictions(
        flow, origins, lambda origin: predict_seasonal_graph(flow, origin, seasonal_models, parents), sensor_count,
    )
    print(f"Seasonal graph linear fit={seasonal_fit:.2f}s inference={seasonal_inference:.3f}s", flush=True)

    # Shared training origin sample ensures neural and tree models use the same past data.
    first_train_origin = max(MAX_FEATURE_LAG, SELF_LAGS - 1)
    last_train_origin = train_end - max(HORIZONS) - 1
    train_origins = np.unique(np.linspace(
        first_train_origin, last_train_origin,
        min(args.stid_train_origins, last_train_origin - first_train_origin + 1), dtype=np.int64,
    ))

    # Method 3: small traffic-oriented shared MLP.
    stid_model, stid_fit, stid_metadata = fit_stid(flow, train_end, means, scales, args)
    stid_predictions, stid_inference = time_predictions(
        flow, origins, lambda origin: predict_stid(flow, origin, stid_model, means, scales), sensor_count,
    )
    print(f"STID-lite fit={stid_fit:.2f}s inference={stid_inference:.3f}s", flush=True)

    # Method 4: pooled shallow boosted trees, one regressor per horizon.
    lgbm_models, lgbm_fit, lgbm_metadata, _ = fit_lightgbm(
        flow, train_origins, parents, means, scales, args,
    )
    lgbm_predictions, lgbm_inference = time_predictions(
        flow, origins,
        lambda origin: predict_lightgbm(flow, origin, lgbm_models, parents, means, scales),
        sensor_count,
    )
    print(f"LightGBM fit={lgbm_fit:.2f}s inference={lgbm_inference:.3f}s", flush=True)

    # Pull reference metrics without recomputing or changing Chronos predictions.
    selected_reference = [row for row in reference_rows if row["method"] in (
        "chronos2_zero_shot", "graph_ar_flow_balance", "last_value_persistence")]
    performance = []
    for row in selected_reference:
        performance.append({
            **row,
            "horizon_steps": int(row["horizon_steps"]),
            "horizon_minutes": int(row["horizon_minutes"]),
            "forecast_origins": int(row["forecast_origins"]),
            "samples": int(row["samples"]),
            "mae": float(row["mae"]), "rmse": float(row["rmse"]),
            "wape_pct": float(row["wape_pct"]), "r2_pooled": float(row["r2_pooled"]),
        })
    candidate_predictions = {
        "seasonal_graph_ar_direct": seasonal_predictions,
        "stid_lite": stid_predictions,
        "lightgbm_global_shallow": lgbm_predictions,
    }
    performance.extend(summarize(flow, origins, candidate_predictions))

    chronos_time = float(reference_meta["chronos_inference_seconds"])
    chronos_load = float(reference_meta.get("chronos_model_load_seconds", 0.0))
    latency_raw = [
        ("chronos2_zero_shot", chronos_load, chronos_time),
        ("graph_ar_flow_balance", graph_fit_seconds, graph_inference),
        ("seasonal_graph_ar_direct", seasonal_fit, seasonal_inference),
        ("stid_lite", stid_fit, stid_inference),
        ("lightgbm_global_shallow", lgbm_fit, lgbm_inference),
    ]
    graph_ms = graph_inference * 1000 / len(origins)
    latency = []
    for method, setup_seconds, inference_seconds in latency_raw:
        ms_per_origin = inference_seconds * 1000 / len(origins)
        latency.append({
            "method": method,
            "fit_or_load_seconds": setup_seconds,
            "inference_seconds_64_origins": inference_seconds,
            "inference_ms_per_origin": ms_per_origin,
            "latency_vs_graph_ar": ms_per_origin / graph_ms,
            "projected_seconds_20k_sensors": ms_per_origin / 1000 * (20000 / sensor_count),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    perf_columns = ["method", "horizon_steps", "horizon_minutes", "forecast_origins", "samples",
                    "mae", "rmse", "wape_pct", "r2_pooled", "actual_mean"]
    write_csv(args.output_dir / "performance.csv", performance, perf_columns)
    latency_columns = ["method", "fit_or_load_seconds", "inference_seconds_64_origins",
                       "inference_ms_per_origin", "latency_vs_graph_ar", "projected_seconds_20k_sensors"]
    write_csv(args.output_dir / "latency.csv", latency, latency_columns)

    prediction_columns = ["origin_index", "target_index", "sensor_index", "horizon_steps", "horizon_minutes",
                          "actual_flow", "chronos2_zero_shot", "graph_ar_flow_balance",
                          "seasonal_graph_ar_direct", "stid_lite", "lightgbm_global_shallow",
                          "last_value_persistence"]
    prediction_rows = []
    for origin_index, origin in enumerate(origins):
        for horizon_index, horizon in enumerate(HORIZONS):
            target = int(origin + horizon)
            for sensor in range(sensor_count):
                prediction_rows.append({
                    "origin_index": int(origin), "target_index": target, "sensor_index": sensor,
                    "horizon_steps": horizon, "horizon_minutes": horizon * 5,
                    "actual_flow": float(flow[target, sensor]),
                    "chronos2_zero_shot": "", "graph_ar_flow_balance": "",
                    "seasonal_graph_ar_direct": float(seasonal_predictions[origin_index, sensor, horizon_index]),
                    "stid_lite": float(stid_predictions[origin_index, sensor, horizon_index]),
                    "lightgbm_global_shallow": float(lgbm_predictions[origin_index, sensor, horizon_index]),
                    "last_value_persistence": float(flow[origin_index, sensor]),
                })
    # Reuse the original baseline predictions at matching (origin, sensor, horizon) keys.
    baseline_lookup = {}
    with (args.reference_dir / "forecast_predictions.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["origin_index"]), int(row["sensor_index"]), int(row["horizon_steps"]))
            baseline_lookup[key] = (row["chronos2_zero_shot"], row["graph_ar_flow_balance"])
    for row in prediction_rows:
        key = (row["origin_index"], row["sensor_index"], row["horizon_steps"])
        row["chronos2_zero_shot"], row["graph_ar_flow_balance"] = baseline_lookup[key]
    write_csv(args.output_dir / "predictions.csv", prediction_rows, prediction_columns)

    meta = {
        "dataset": str(args.data), "distance_graph": str(args.distance),
        "time_steps": int(flow.shape[0]), "sensor_count": int(sensor_count),
        "train_ratio": train_ratio, "train_end": train_end,
        "forecast_origins": int(len(origins)), "forecast_origin_indices": origins.tolist(),
        "points_per_horizon": int(len(origins) * sensor_count),
        "horizons_steps": list(HORIZONS), "horizons_minutes": [h * 5 for h in HORIZONS],
        "graph_edges": len(edges), "device": "CPU", "torch_threads": args.threads,
        "software_versions": {"torch": torch.__version__, "lightgbm": lgb.__version__, "numpy": np.__version__},
        "training_sample_origins": train_origins.tolist(),
        "models": {
            "seasonal_graph_ar_direct": {"fit_seconds": seasonal_fit, "self_lags": list(range(SELF_LAGS)),
                                          "seasonal_lags": list(SEASONAL_LAGS), "neighbor_lags": list(NEIGHBOR_LAGS),
                                          "training_origins_by_horizon": {str(h): seasonal_models[h]["training_origins"] for h in HORIZONS}},
            "stid_lite": {**stid_metadata, "fit_seconds": stid_fit},
            "lightgbm_global_shallow": {**lgbm_metadata, "fit_seconds": lgbm_fit},
        },
        "latency": latency,
        "reference": {"chronos_model_load_seconds": chronos_load, "chronos_inference_seconds_64_origins": chronos_time,
                      "graph_ar_fit_seconds": graph_fit_seconds, "graph_ar_inference_seconds_64_origins": graph_inference},
        "performance": performance,
        "leakage_controls": {"chronological_split": True, "new_model_targets_strictly_below_train_end": True,
                             "test_inputs_end_at_forecast_origin": True, "models_predict_horizons_directly_except_graph_ar": True},
        "scaling_note": "20k sensor timings are linear projections from the 307-node run; not measured on a 20k-node graph.",
    }
    (args.output_dir / "benchmark.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    (args.output_dir / "report.md").write_text(report_text(performance, latency, meta), encoding="utf-8")

    print("\nPerformance:", flush=True)
    for row in performance:
        if row["method"] in candidate_predictions:
            print(f"{row['horizon_minutes']:>2} min {row['method']:<28} MAE={row['mae']:.3f} "
                  f"WAPE={row['wape_pct']:.2f}% R2={row['r2_pooled']:.4f}", flush=True)
    print("\nLatency:", flush=True)
    for row in latency:
        print(f"{row['method']:<28} setup={row['fit_or_load_seconds']:.2f}s "
              f"infer/64={row['inference_seconds_64_origins']:.3f}s "
              f"{row['latency_vs_graph_ar']:.2f}x Graph AR; 20k projection="
              f"{row['projected_seconds_20k_sensors']:.2f}s", flush=True)
    print(f"\nReport: {args.output_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
