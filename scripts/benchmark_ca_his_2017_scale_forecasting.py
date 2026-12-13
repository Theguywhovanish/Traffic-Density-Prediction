"""Scale lightweight causal traffic forecasters to the full CA-HIS 2017 panel.

CA-HIS contains 8,600 station IDs, so this benchmark uses all available unique
sensors rather than fabricating the requested 10,000. The graph is a sensor
similarity graph built from training-period flow correlations only; CA-HIS in
this repository has no road-coordinate graph for all 8,600 stations.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import tempfile
import time
from pathlib import Path

import h5py
import lightgbm as lgb
import numpy as np
import torch
from scipy.optimize import nnls

import benchmark_pems04_ar_forecasting as base
from benchmark_pems04_lightweight_forecasters import STIDLite


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path(tempfile.gettempdir()) / "codex_ca_his_2017" / "ca_his_raw_2017.h5"
DEFAULT_OUTPUT = ROOT / "artifacts/ca_his_2017_scale_forecast_benchmark"
HORIZONS = (3, 6, 12)
SELF_LAGS = 12
SEASONAL_LAGS = (288, 2016)
NEIGHBOR_LAGS = (0, 1, 2, 3)
MAX_FEATURE_LAG = max(SELF_LAGS - 1, *SEASONAL_LAGS, *NEIGHBOR_LAGS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--origin-count", type=int, default=64)
    parser.add_argument("--origin-strategy", choices=("evenly-spaced", "hour-stratified"),
                        default="evenly-spaced",
                        help="Select test origins evenly across the test interval or balance by hour of day.")
    parser.add_argument("--train-sample-origins", type=int, default=512)
    parser.add_argument("--correlation-origins", type=int, default=2048)
    parser.add_argument("--correlation-neighbors", type=int, default=8)
    parser.add_argument("--stid-epochs", type=int, default=3)
    parser.add_argument("--stid-hidden-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lgbm-estimators", type=int, default=80)
    parser.add_argument("--lgbm-leaves", type=int, default=15)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def check_hdf5(input_h5: Path, train_ratio: float) -> tuple[int, int, int, list[str], np.ndarray]:
    with h5py.File(input_h5, "r") as store:
        if "t/axis0" not in store or "t/axis1" not in store or "t/block0_values" not in store:
            raise ValueError("Expected CA-HIS HDF5 table t with axis0, axis1, and block0_values")
        values = store["t/block0_values"]
        sensor_ids = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in store["t/axis0"][:]
        ]
        time_ns = np.asarray(store["t/axis1"][:], dtype=np.int64)
        if values.ndim != 2 or values.shape != (len(time_ns), len(sensor_ids)):
            raise ValueError(f"Unexpected CA-HIS matrix dimensions: {values.shape}")
    if len(set(sensor_ids)) != len(sensor_ids):
        raise ValueError("CA-HIS contains duplicate sensor IDs; refusing an ambiguous sensor axis")
    if len(time_ns) < 10_000 or len(sensor_ids) < 100:
        raise ValueError(f"CA-HIS scale is unexpectedly small: {len(time_ns)} x {len(sensor_ids)}")
    step_ns = 5 * 60 * 1_000_000_000
    if not np.all(np.diff(time_ns) == step_ns):
        raise ValueError("CA-HIS timestamps are not a continuous five-minute index")
    train_end = int(len(time_ns) * train_ratio)
    return len(time_ns), len(sensor_ids), train_end, sensor_ids, time_ns


def materialize_causal_panel(input_h5: Path, temp_dir: Path, time_steps: int,
                             sensor_count: int, train_end: int, chunk_rows: int):
    """Convert HDF5 into disk-backed float32 forward-filled values and observed mask."""
    value_path = temp_dir / "ca_his_flow_ffill.f32"
    mask_path = temp_dir / "ca_his_observed.u8"
    flow = np.memmap(value_path, mode="w+", dtype=np.float32, shape=(time_steps, sensor_count))
    observed = np.memmap(mask_path, mode="w+", dtype=np.uint8, shape=(time_steps, sensor_count))
    counts = np.zeros(sensor_count, dtype=np.int64)
    sums = np.zeros(sensor_count, dtype=np.float64)
    sum_squares = np.zeros(sensor_count, dtype=np.float64)
    last = np.full(sensor_count, np.nan, dtype=np.float32)
    column_index = np.arange(sensor_count)[None, :]
    started = time.perf_counter()

    with h5py.File(input_h5, "r") as store:
        source = store["t/block0_values"]
        for start in range(0, time_steps, chunk_rows):
            end = min(start + chunk_rows, time_steps)
            raw = np.asarray(source[start:end, :], dtype=np.float32)
            valid = np.isfinite(raw)
            observed[start:end, :] = valid.astype(np.uint8)

            train_rows = max(0, min(end, train_end) - start)
            if train_rows:
                train_values = raw[:train_rows]
                train_valid = valid[:train_rows]
                counts += train_valid.sum(axis=0, dtype=np.int64)
                sums += np.where(train_valid, train_values, 0.0).sum(axis=0, dtype=np.float64)
                sum_squares += np.where(train_valid, train_values * train_values, 0.0).sum(axis=0, dtype=np.float64)

            previous_row = np.where(valid, np.arange(end - start, dtype=np.int32)[:, None], -1)
            np.maximum.accumulate(previous_row, axis=0, out=previous_row)
            filled = raw[np.maximum(previous_row, 0), column_index]
            no_observation_yet = previous_row < 0
            if np.any(no_observation_yet):
                filled = np.where(no_observation_yet, last[None, :], filled)
            flow[start:end, :] = filled
            last = filled[-1].copy()
            if end % (chunk_rows * 16) == 0 or end == time_steps:
                print(f"CA-HIS load/causal fill: {end:,}/{time_steps:,} ticks", flush=True)

    flow.flush()
    observed.flush()
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    variances = np.divide(sum_squares, counts, out=np.ones_like(sum_squares), where=counts > 0) - means**2
    scales = np.maximum(np.sqrt(np.maximum(variances, 0.0)), 1.0)
    # Keep every station with at least one train observation. Individual early
    # training examples lacking history are filtered later; a sensor need not
    # have been online from the first week of 2017 to be scored in the test.
    active_global = np.flatnonzero(counts > 0).astype(np.int64)
    if not len(active_global):
        raise ValueError("No CA-HIS sensors have training observations and causal history")
    metadata = {
        "causal_fill_seconds": time.perf_counter() - started,
        "train_observed_counts_min": int(counts.min()),
        "train_observed_counts_median": float(np.median(counts)),
        "train_observed_counts_max": int(counts.max()),
        "train_coverage_min_pct": float((counts / train_end).min() * 100),
        "train_coverage_median_pct": float(np.median(counts / train_end) * 100),
        "train_coverage_mean_pct": float((counts / train_end).mean() * 100),
        "active_sensor_count": int(len(active_global)),
        "sensors_without_train_observation": int(sensor_count - len(active_global)),
    }
    return flow, observed, active_global, means.astype(np.float32), scales.astype(np.float32), counts, metadata


def sample_train_origins(train_end: int, count: int, rng: np.random.Generator) -> np.ndarray:
    first = MAX_FEATURE_LAG
    last = train_end - max(HORIZONS) - 1
    if last < first:
        raise ValueError("Training split is too short for weekly features and requested horizons")
    population = np.arange(first, last + 1, dtype=np.int64)
    sampled = rng.choice(population, size=min(count, len(population)), replace=False)
    return np.sort(sampled)


def sample_hour_stratified_origins(time_ns: np.ndarray, first_test_origin: int,
                                   last_test_origin: int, count: int,
                                   rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Pick balanced hours from representative test dates, keeping each date dense.

    Origins are distributed across the held-out period using approximately
    equal date quantiles. For the default 64 origins this produces 4 dates with
    16 hourly observations each, and every hour of day occurs two or three
    times. This avoids pretending 64 isolated points are a continuous replay.
    """
    if count < 1:
        raise ValueError("origin count must be positive")
    ticks = np.arange(first_test_origin, last_test_origin + 1, dtype=np.int64)
    times = np.asarray(time_ns[ticks]).astype("datetime64[ns]")
    dates = times.astype("datetime64[D]")
    hours = ((times - dates.astype("datetime64[ns]")).astype("timedelta64[h]").astype(np.int64))
    available_dates = np.unique(dates)
    date_count = min(len(available_dates), max(1, int(np.ceil(count / 16))))
    # Midpoint quantiles avoid choosing partial first/last days at the split edges.
    date_positions = np.floor((np.arange(date_count) + 0.5) * len(available_dates) / date_count).astype(int)
    selected_dates = available_dates[np.minimum(date_positions, len(available_dates) - 1)]

    base_per_hour, extra_hours = divmod(count, 24)
    per_hour = np.full(24, base_per_hour, dtype=np.int64)
    per_hour[:extra_hours] += 1

    # Assign each hour's required observations to distinct representative days,
    # while keeping the number of origins per day as balanced as possible.
    day_hours: list[set[int]] = [set() for _ in selected_dates]
    day_loads = np.zeros(len(selected_dates), dtype=np.int64)
    for hour, needed in enumerate(per_hour.tolist()):
        eligible = [d for d in range(len(selected_dates)) if hour not in day_hours[d]]
        if needed > len(eligible):
            raise ValueError("origin count is too high for hour-stratified selection")
        eligible.sort(key=lambda d: (day_loads[d], (d - hour) % len(selected_dates)))
        for day_index in eligible[:needed]:
            day_hours[day_index].add(hour)
            day_loads[day_index] += 1

    origin_list: list[int] = []
    date_counts: dict[str, int] = {}
    for day_index, date in enumerate(selected_dates):
        date_mask = dates == date
        for hour in sorted(day_hours[day_index]):
            candidates = ticks[date_mask & (hours == hour)]
            if not len(candidates):
                raise ValueError(f"No valid test origin for {date} at hour {hour:02d}")
            origin_list.append(int(rng.choice(candidates)))
        date_counts[str(date)] = int(day_loads[day_index])

    origins = np.asarray(sorted(origin_list), dtype=np.int64)
    if len(origins) != count or len(np.unique(origins)) != count:
        raise AssertionError("Hour-stratified selector did not produce the requested unique origins")
    selected_times = np.asarray(time_ns[origins]).astype("datetime64[ns]")
    selected_hours = ((selected_times - selected_times.astype("datetime64[D]").astype("datetime64[ns]")
                       ).astype("timedelta64[h]").astype(np.int64))
    hour_counts = {f"{hour:02d}": int(np.sum(selected_hours == hour)) for hour in range(24)}
    gaps_minutes = np.diff(origins) * 5
    sampling_meta = {
        "strategy": "hour-stratified",
        "hour_of_day_counts": hour_counts,
        "selected_test_dates": [str(date) for date in selected_dates],
        "origins_per_selected_date": date_counts,
        "median_gap_minutes": float(np.median(gaps_minutes)) if len(gaps_minutes) else None,
        "max_gap_minutes": int(np.max(gaps_minutes)) if len(gaps_minutes) else None,
        "interpretation": "Balanced hour-of-day samples grouped on representative dates; not a full rolling replay.",
    }
    return origins, sampling_meta


def build_correlation_graph(flow: np.ndarray, active_global: np.ndarray, train_end: int,
                            origin_count: int, neighbor_count: int,
                            rng: np.random.Generator,
                            train_means: np.ndarray) -> tuple[list[list[int]], np.ndarray, float]:
    started = time.perf_counter()
    population = np.arange(MAX_FEATURE_LAG, train_end, dtype=np.int64)
    sample_times = np.sort(rng.choice(population, size=min(origin_count, len(population)), replace=False))
    sample = np.asarray(flow[sample_times, :][:, active_global], dtype=np.float32)
    sample_means = np.nanmean(sample, axis=0)
    sample_means = np.where(np.isfinite(sample_means), sample_means, train_means[active_global])
    sample = np.where(np.isfinite(sample), sample, sample_means[None, :])
    centered = sample - sample.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(centered * centered, axis=0, keepdims=True))
    normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    correlations = normalized.T @ normalized
    np.fill_diagonal(correlations, -np.inf)
    k = min(neighbor_count, max(len(active_global) - 1, 0))
    neighbors: list[list[int]] = []
    for node in range(len(active_global)):
        if not k:
            neighbors.append([])
            continue
        chosen = np.argpartition(correlations[node], -k)[-k:]
        chosen = chosen[np.argsort(correlations[node, chosen])[::-1]]
        chosen = [int(peer) for peer in chosen if correlations[node, peer] > 0]
        neighbors.append(chosen)
    elapsed = time.perf_counter() - started
    return neighbors, correlations, elapsed


def node_training_features(flow: np.ndarray, origins: np.ndarray, node_global: int,
                           neighbor_globals: list[int]) -> np.ndarray:
    current = flow[origins, node_global]
    columns = [np.where(np.isfinite(values := flow[origins - lag, node_global]), values, current)
               for lag in range(SELF_LAGS)]
    columns.extend(np.where(np.isfinite(values := flow[origins - lag, node_global]), values, current)
                   for lag in SEASONAL_LAGS)
    for lag in NEIGHBOR_LAGS:
        if neighbor_globals:
            neighbor_values = flow[origins[:, None] - lag, np.asarray(neighbor_globals)[None, :]]
            neighbor_current = flow[origins[:, None], np.asarray(neighbor_globals)[None, :]]
            neighbor_values = np.where(np.isfinite(neighbor_values), neighbor_values, neighbor_current)
            columns.append(neighbor_values.mean(axis=1))
        else:
            columns.append(np.zeros(len(origins), dtype=np.float32))
    return np.column_stack(columns).astype(np.float64, copy=False)


def fit_direct_graph(flow: np.ndarray, observed: np.ndarray, active_global: np.ndarray,
                     neighbors: list[list[int]], train_origins: np.ndarray,
                     train_end: int) -> tuple[dict, float, dict]:
    started = time.perf_counter()
    models = {}
    examples_by_horizon = {}
    feature_count = SELF_LAGS + len(SEASONAL_LAGS) + len(NEIGHBOR_LAGS)
    for horizon in HORIZONS:
        origins = train_origins[train_origins + horizon < train_end]
        coefficients = np.zeros((len(active_global), feature_count), dtype=np.float32)
        intercepts = np.zeros(len(active_global), dtype=np.float32)
        counts = np.zeros(len(active_global), dtype=np.int32)
        for local_node, global_node in enumerate(active_global):
            peer_globals = active_global[np.asarray(neighbors[local_node], dtype=np.int64)]
            X = node_training_features(flow, origins, int(global_node), list(map(int, peer_globals)))
            y = np.asarray(flow[origins + horizon, global_node], dtype=np.float64)
            valid = np.asarray(observed[origins + horizon, global_node], dtype=bool) & np.isfinite(X).all(axis=1)
            X, y = X[valid], y[valid]
            counts[local_node] = len(y)
            if len(y) < max(50, feature_count * 3):
                intercepts[local_node] = float(np.mean(y)) if len(y) else 0.0
                continue
            x_scales = np.maximum(np.std(X, axis=0), 1.0)
            y_scale = max(float(np.std(y)), float(np.mean(np.abs(y))), 1.0)
            design = np.column_stack((X / x_scales, np.ones(len(X), dtype=np.float64)))
            weights, _ = nnls(design, y / y_scale, maxiter=max(100, 10 * design.shape[1]))
            coefficients[local_node] = (weights[:-1] * y_scale / x_scales).astype(np.float32)
            intercepts[local_node] = float(weights[-1] * y_scale)
            if local_node % 2000 == 0 and local_node:
                print(f"Seasonal direct fits {horizon*5}m: {local_node:,}/{len(active_global):,}", flush=True)
        models[horizon] = {"coefficients": coefficients, "intercepts": intercepts}
        examples_by_horizon[str(horizon)] = {
            "median_per_sensor": float(np.median(counts)),
            "minimum_per_sensor": int(counts.min()),
            "sensors_using_constant_fallback": int(np.count_nonzero(counts < max(50, feature_count * 3))),
        }
    return models, time.perf_counter() - started, examples_by_horizon


def direct_features_at(flow: np.ndarray, origin: int, active_global: np.ndarray,
                       neighbor_index: np.ndarray, neighbor_valid: np.ndarray) -> np.ndarray:
    current = np.asarray(flow[origin, active_global])
    columns = [np.where(np.isfinite(values := np.asarray(flow[origin - lag, active_global])), values, current)
               for lag in range(SELF_LAGS)]
    columns.extend(np.where(np.isfinite(values := np.asarray(flow[origin - lag, active_global])), values, current)
                   for lag in SEASONAL_LAGS)
    degree = neighbor_valid.sum(axis=1).clip(min=1)
    for lag in NEIGHBOR_LAGS:
        values = np.asarray(flow[origin - lag, active_global])
        neighbor_current = current[neighbor_index]
        values = np.where(np.isfinite(values), values, current)
        neighbor_values = np.where(np.isfinite(values[neighbor_index]), values[neighbor_index], neighbor_current)
        aggregate = (neighbor_values * neighbor_valid).sum(axis=1) / degree
        columns.append(aggregate)
    return np.column_stack(columns).astype(np.float32, copy=False)


def predict_direct_graph(flow: np.ndarray, origin: int, models: dict,
                         active_global: np.ndarray, neighbor_index: np.ndarray,
                         neighbor_valid: np.ndarray) -> np.ndarray:
    X = direct_features_at(flow, origin, active_global, neighbor_index, neighbor_valid)
    output = np.empty((len(active_global), len(HORIZONS)), dtype=np.float32)
    for hidx, horizon in enumerate(HORIZONS):
        model = models[horizon]
        output[:, hidx] = np.maximum(model["intercepts"] + np.sum(model["coefficients"] * X, axis=1), 0.0)
    return output


def ar_training_features(flow: np.ndarray, origins: np.ndarray, node_global: int,
                          peer_globals: np.ndarray, neighbor_count: int) -> np.ndarray:
    feature_count = SELF_LAGS + len(NEIGHBOR_LAGS) * neighbor_count
    X = np.zeros((len(origins), feature_count), dtype=np.float64)
    for lag in range(SELF_LAGS):
        X[:, lag] = flow[origins - lag, node_global]
    for lag_index, lag in enumerate(NEIGHBOR_LAGS):
        if len(peer_globals):
            left = SELF_LAGS + lag_index * neighbor_count
            X[:, left:left + len(peer_globals)] = flow[origins[:, None] - lag, peer_globals[None, :]]
    return X


def fit_graph_ar(flow: np.ndarray, observed: np.ndarray, active_global: np.ndarray,
                 neighbors: list[list[int]], train_origins: np.ndarray,
                 train_end: int, max_flow_gain: float = 0.98) -> tuple[dict, float, dict]:
    started = time.perf_counter()
    node_count = len(active_global)
    neighbor_count = max((len(items) for items in neighbors), default=0)
    feature_count = SELF_LAGS + len(NEIGHBOR_LAGS) * neighbor_count
    coefficients = np.zeros((node_count, feature_count), dtype=np.float32)
    intercepts = np.zeros(node_count, dtype=np.float32)
    local_neighbors = np.zeros((node_count, neighbor_count), dtype=np.int32)
    neighbor_valid = np.zeros((node_count, neighbor_count), dtype=np.float32)
    counts = np.zeros(node_count, dtype=np.int32)
    for node, peers in enumerate(neighbors):
        if peers:
            local_neighbors[node, :len(peers)] = peers
            neighbor_valid[node, :len(peers)] = 1.0
        global_peers = active_global[np.asarray(peers, dtype=np.int64)] if peers else np.asarray([], dtype=np.int64)
        X = ar_training_features(flow, train_origins, int(active_global[node]), global_peers, neighbor_count)
        y = np.asarray(flow[train_origins + 1, active_global[node]], dtype=np.float64)
        valid = (train_origins + 1 < train_end)
        valid &= np.asarray(observed[train_origins + 1, active_global[node]], dtype=bool)
        valid &= np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[valid], y[valid]
        counts[node] = len(y)
        if len(y) < max(60, feature_count * 2):
            intercepts[node] = float(np.mean(y)) if len(y) else 0.0
            continue
        x_scales = np.maximum(np.std(X, axis=0), 1.0)
        y_scale = max(float(np.std(y)), float(np.mean(np.abs(y))), 1.0)
        design = np.column_stack((X / x_scales, np.ones(len(X), dtype=np.float64)))
        weights, _ = nnls(design, y / y_scale, maxiter=max(100, 10 * design.shape[1]))
        coef = weights[:-1] * y_scale / x_scales
        coef_sum = float(coef.sum())
        if coef_sum > max_flow_gain:
            coef *= max_flow_gain / coef_sum
            intercept = max(float(np.mean(y - X @ coef)), 0.0)
        else:
            intercept = float(weights[-1] * y_scale)
        coefficients[node] = coef.astype(np.float32)
        intercepts[node] = intercept
        if node % 2000 == 0 and node:
            print(f"Graph AR fits: {node:,}/{node_count:,}", flush=True)
    return {
        "coefficients": coefficients, "intercepts": intercepts,
        "neighbor_index": local_neighbors, "neighbor_valid": neighbor_valid,
        "neighbor_count": neighbor_count,
    }, time.perf_counter() - started, {
        "feature_count": feature_count, "mean_training_examples": float(np.mean(counts)),
        "minimum_training_examples": int(counts.min()),
        "sensors_using_constant_fallback": int(np.count_nonzero(counts < max(60, feature_count * 2))),
        "max_flow_gain": max_flow_gain,
    }


def predict_graph_ar(flow: np.ndarray, origin: int, active_global: np.ndarray,
                     model: dict) -> np.ndarray:
    neighbor_index = model["neighbor_index"]
    neighbor_valid = model["neighbor_valid"]
    k = model["neighbor_count"]
    history = np.asarray(flow[origin - SELF_LAGS + 1:origin + 1, active_global], dtype=np.float32).copy()
    if history.shape != (SELF_LAGS, len(active_global)):
        raise ValueError(f"Missing causal history at origin {origin}")
    output = np.empty((len(active_global), len(HORIZONS)), dtype=np.float32)
    targets = set(HORIZONS)
    for step in range(1, max(HORIZONS) + 1):
        X = np.empty((len(active_global), model["coefficients"].shape[1]), dtype=np.float32)
        for lag in range(SELF_LAGS):
            X[:, lag] = history[-1 - lag]
        for lag_index, lag in enumerate(NEIGHBOR_LAGS):
            if k:
                start = SELF_LAGS + lag_index * k
                peer_values = history[-1 - lag][neighbor_index] * neighbor_valid
                X[:, start:start + k] = peer_values
        values = model["intercepts"] + np.sum(model["coefficients"] * X, axis=1)
        values = np.maximum(values, 0.0).astype(np.float32)
        if step in targets:
            output[:, HORIZONS.index(step)] = values
        history = np.vstack((history[1:], values))
    return output


def stid_training_data(flow: np.ndarray, observed: np.ndarray, active_global: np.ndarray,
                       origins: np.ndarray, means: np.ndarray, scales: np.ndarray):
    node_count = len(active_global)
    history = np.empty((len(origins), node_count, SELF_LAGS), dtype=np.float32)
    for column, lag in enumerate(range(SELF_LAGS - 1, -1, -1)):
        values = np.asarray(flow[origins - lag, :][:, active_global], dtype=np.float32)
        history[:, :, column] = (values - means[None, :]) / scales[None, :]
    targets = np.empty((len(origins), node_count, len(HORIZONS)), dtype=np.float32)
    masks = np.empty((len(origins), node_count, len(HORIZONS)), dtype=bool)
    target_times = np.empty((len(origins), len(HORIZONS)), dtype=np.int64)
    target_weekdays = np.empty_like(target_times)
    for hidx, horizon in enumerate(HORIZONS):
        ticks = origins + horizon
        values = np.asarray(flow[ticks, :][:, active_global], dtype=np.float32)
        targets[:, :, hidx] = (values - means[None, :]) / scales[None, :]
        masks[:, :, hidx] = np.asarray(observed[ticks, :][:, active_global], dtype=bool)
        target_times[:, hidx] = ticks % 288
        target_weekdays[:, hidx] = (ticks // 288) % 7
    feature_valid = np.isfinite(history).all(axis=2)
    return history, targets, masks & feature_valid[:, :, None], target_times, target_weekdays


def fit_stid(flow: np.ndarray, observed: np.ndarray, active_global: np.ndarray,
             origins: np.ndarray, means: np.ndarray, scales: np.ndarray,
             args: argparse.Namespace) -> tuple[STIDLite, float, dict]:
    started = time.perf_counter()
    history, targets, masks, target_times, target_weekdays = stid_training_data(
        flow, observed, active_global, origins, means, scales,
    )
    node_count = len(active_global)
    history_flat = torch.from_numpy(history.reshape(-1, SELF_LAGS))
    target_flat = [torch.from_numpy(targets[:, :, h].reshape(-1)) for h in range(len(HORIZONS))]
    masks_flat = [torch.from_numpy(np.flatnonzero(masks[:, :, h].reshape(-1)).astype(np.int64))
                  for h in range(len(HORIZONS))]
    sensor_ids = torch.arange(node_count, dtype=torch.long).repeat(len(origins))
    time_flat = [torch.from_numpy(np.repeat(target_times[:, h], node_count).astype(np.int64))
                 for h in range(len(HORIZONS))]
    weekday_flat = [torch.from_numpy(np.repeat(target_weekdays[:, h], node_count).astype(np.int64))
                    for h in range(len(HORIZONS))]

    torch.manual_seed(args.seed)
    model = STIDLite(node_count, args.stid_hidden_size)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(args.seed)
    losses = []
    examples_seen = 0
    for epoch in range(args.stid_epochs):
        sum_loss = 0.0
        sum_rows = 0
        for hidx in range(len(HORIZONS)):
            valid_indices = masks_flat[hidx]
            order = torch.randperm(len(valid_indices), generator=generator)
            for start in range(0, len(order), args.batch_size):
                selected = valid_indices[order[start:start + args.batch_size]]
                sensor_id = sensor_ids[selected]
                prediction = model(
                    history_flat[selected], sensor_id, time_flat[hidx][selected],
                    weekday_flat[hidx][selected],
                    torch.full_like(sensor_id, hidx),
                )
                loss = torch.nn.functional.mse_loss(prediction, target_flat[hidx][selected])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                n = len(selected)
                sum_loss += float(loss.detach()) * n
                sum_rows += n
                examples_seen += n
        losses.append(sum_loss / max(sum_rows, 1))
        print(f"CA STID-lite epoch {epoch + 1}/{args.stid_epochs}: normalized mse={losses[-1]:.5f}", flush=True)
    model.eval()
    fit_seconds = time.perf_counter() - started
    metadata = {
        "sampled_training_origins": int(len(origins)),
        "training_examples_per_epoch": int(sum(len(values) for values in masks_flat)),
        "examples_seen_all_epochs": int(examples_seen),
        "epochs": args.stid_epochs, "hidden_size": args.stid_hidden_size,
        "final_training_mse_normalized": losses[-1],
    }
    del history, targets, masks, history_flat, target_flat, masks_flat, sensor_ids, time_flat, weekday_flat
    gc.collect()
    return model, fit_seconds, metadata


def predict_stid(flow: np.ndarray, origin: int, active_global: np.ndarray,
                 means: np.ndarray, scales: np.ndarray, model: STIDLite) -> np.ndarray:
    node_count = len(active_global)
    history = np.empty((node_count, SELF_LAGS), dtype=np.float32)
    for column, lag in enumerate(range(SELF_LAGS - 1, -1, -1)):
        values = np.asarray(flow[origin - lag, active_global], dtype=np.float32)
        history[:, column] = (values - means) / scales
    histories, sensors, times, weekdays, horizons = [], [], [], [], []
    sensor_ids = np.arange(node_count, dtype=np.int64)
    for hidx, horizon in enumerate(HORIZONS):
        target_tick = origin + horizon
        histories.append(history)
        sensors.append(sensor_ids)
        times.append(np.full(node_count, target_tick % 288, dtype=np.int64))
        weekdays.append(np.full(node_count, (target_tick // 288) % 7, dtype=np.int64))
        horizons.append(np.full(node_count, hidx, dtype=np.int64))
    inputs = [torch.from_numpy(np.concatenate(values)) for values in
              (histories, sensors, times, weekdays, horizons)]
    with torch.inference_mode():
        normalized_prediction = model(*inputs).numpy().reshape(len(HORIZONS), node_count).T
    return np.maximum(normalized_prediction * scales[:, None] + means[:, None], 0.0).astype(np.float32)


def lightgbm_features(flow: np.ndarray, active_global: np.ndarray, origin_or_origins,
                      neighbors_padded: np.ndarray, neighbor_valid: np.ndarray,
                      means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    origins = np.atleast_1d(np.asarray(origin_or_origins, dtype=np.int64))
    sample_count, node_count = len(origins), len(active_global)
    feature_count = SELF_LAGS + len(SEASONAL_LAGS) + len(NEIGHBOR_LAGS) + 1 + 1 + 4
    X = np.empty((sample_count, node_count, feature_count), dtype=np.float32)
    current = np.asarray(flow[origins, :][:, active_global], dtype=np.float32)
    column = 0
    for lag in range(SELF_LAGS):
        values = np.asarray(flow[origins - lag, :][:, active_global], dtype=np.float32)
        values = np.where(np.isfinite(values), values, current)
        X[:, :, column] = (values - means[None, :]) / scales[None, :]
        column += 1
    for lag in SEASONAL_LAGS:
        values = np.asarray(flow[origins - lag, :][:, active_global], dtype=np.float32)
        values = np.where(np.isfinite(values), values, current)
        X[:, :, column] = (values - means[None, :]) / scales[None, :]
        column += 1
    for lag in NEIGHBOR_LAGS:
        values = np.asarray(flow[origins - lag, :][:, active_global], dtype=np.float32)
        values = np.where(np.isfinite(values), values, current)
        gathered = values[:, neighbors_padded]
        neighbor_current = current[:, neighbors_padded]
        gathered = np.where(np.isfinite(gathered), gathered, neighbor_current) * neighbor_valid[None, :, :]
        degrees = neighbor_valid.sum(axis=1).clip(min=1.0)
        X[:, :, column] = gathered.sum(axis=2) / degrees[None, :]
        column += 1
    X[:, :, column] = np.log1p(scales)[None, :]
    column += 1
    X[:, :, column] = np.broadcast_to(np.arange(node_count, dtype=np.float32)[None, :], (sample_count, node_count))
    column += 1
    tod = origins % 288
    weekday = (origins // 288) % 7
    for values, period in ((tod, 288), (weekday, 7)):
        angle = 2.0 * np.pi * values / period
        X[:, :, column] = np.sin(angle).astype(np.float32)[:, None]
        X[:, :, column + 1] = np.cos(angle).astype(np.float32)[:, None]
        column += 2
    return X.reshape(sample_count * node_count, feature_count)


def fit_lightgbm(flow: np.ndarray, observed: np.ndarray, active_global: np.ndarray,
                 neighbors_padded: np.ndarray, neighbor_valid: np.ndarray,
                 origins: np.ndarray, train_end: int, means: np.ndarray,
                 scales: np.ndarray, args: argparse.Namespace) -> tuple[dict, float, dict]:
    started = time.perf_counter()
    X = lightgbm_features(flow, active_global, origins, neighbors_padded,
                          neighbor_valid, means, scales)
    node_count = len(active_global)
    models = {}
    train_rows = {}
    categorical_id_column = SELF_LAGS + len(SEASONAL_LAGS) + len(NEIGHBOR_LAGS) + 1
    for horizon in HORIZONS:
        target_ticks = origins + horizon
        if target_ticks.max() >= train_end:
            raise AssertionError("LightGBM training target crossed the train/test boundary")
        target_values = np.asarray(flow[target_ticks, :][:, active_global], dtype=np.float32)
        y = ((target_values - means[None, :]) / scales[None, :]).reshape(-1)
        valid = (np.asarray(observed[target_ticks, :][:, active_global], dtype=bool).reshape(-1)
                 & np.isfinite(y) & np.isfinite(X).all(axis=1))
        training_X = X[valid]
        training_y = y[valid]
        dataset = lgb.Dataset(
            training_X, label=training_y,
            categorical_feature=[categorical_id_column], free_raw_data=True,
        )
        params = {
            "objective": "regression_l1", "metric": "l1", "learning_rate": 0.06,
            "num_leaves": args.lgbm_leaves, "max_depth": 6, "min_data_in_leaf": 80,
            "feature_fraction": 0.9, "lambda_l2": 2.0, "max_bin": 63,
            "num_threads": args.threads, "verbosity": -1, "seed": args.seed,
            "feature_fraction_seed": args.seed, "data_random_seed": args.seed,
            "force_col_wise": True,
        }
        models[horizon] = lgb.train(params, dataset, num_boost_round=args.lgbm_estimators)
        train_rows[str(horizon)] = int(valid.sum())
        print(f"CA LightGBM {horizon*5}m fitted on {int(valid.sum()):,} observed rows", flush=True)
        del dataset, training_X, training_y, target_values, y, valid
        gc.collect()
    del X
    gc.collect()
    return models, time.perf_counter() - started, {
        "sampled_training_origins": int(len(origins)), "observed_training_rows_by_horizon": train_rows,
        "estimators": args.lgbm_estimators, "num_leaves": args.lgbm_leaves, "max_depth": 6,
    }


def predict_lightgbm(flow: np.ndarray, origin: int, active_global: np.ndarray,
                     neighbors_padded: np.ndarray, neighbor_valid: np.ndarray,
                     means: np.ndarray, scales: np.ndarray, models: dict,
                     threads: int) -> np.ndarray:
    X = lightgbm_features(flow, active_global, np.asarray([origin]), neighbors_padded,
                          neighbor_valid, means, scales)
    node_count = len(active_global)
    output = np.empty((node_count, len(HORIZONS)), dtype=np.float32)
    for hidx, horizon in enumerate(HORIZONS):
        normalized = models[horizon].predict(X, num_threads=threads)
        output[:, hidx] = np.maximum(normalized * scales + means, 0.0)
    return output


def masked_metrics(actual: np.ndarray, prediction: np.ndarray, valid: np.ndarray) -> dict:
    y = np.asarray(actual, dtype=np.float64)[valid]
    yhat = np.asarray(prediction, dtype=np.float64)[valid]
    if not len(y):
        return {"samples": 0, "mae": None, "rmse": None, "wape_pct": None, "r2_pooled": None,
                "actual_mean": None, "observed_target_coverage_pct": 0.0}
    error = yhat - y
    total = float(np.sum(np.abs(y)))
    total_ss = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "samples": int(len(y)), "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape_pct": 100.0 * float(np.sum(np.abs(error))) / max(total, 1e-9),
        "r2_pooled": 1.0 - float(np.sum(error**2)) / total_ss if total_ss > 1e-12 else None,
        "actual_mean": float(np.mean(y)),
        "observed_target_coverage_pct": 100.0 * float(valid.mean()),
    }


def time_model(origins: np.ndarray, sensor_count: int, predict_fn) -> tuple[np.ndarray, float]:
    predict_fn(int(origins[0]))  # warm up kernels and file-backed pages
    output = np.empty((len(origins), sensor_count, len(HORIZONS)), dtype=np.float32)
    started = time.perf_counter()
    for index, origin in enumerate(origins):
        output[index] = predict_fn(int(origin))
    return output, time.perf_counter() - started


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(args: argparse.Namespace, flow: np.memmap, observed: np.memmap,
                  active_global: np.ndarray, sensor_ids: list[str], time_ns: np.ndarray,
                  train_end: int, means_full: np.ndarray, scales_full: np.ndarray,
                  train_data_meta: dict) -> dict:
    rng = np.random.default_rng(args.seed)
    active_means = means_full[active_global]
    active_scales = scales_full[active_global]
    sensor_count = len(active_global)
    time_steps = flow.shape[0]
    first_test_origin = train_end - 1
    last_test_origin = time_steps - max(HORIZONS) - 1
    if args.origin_strategy == "hour-stratified":
        origins, origin_sampling = sample_hour_stratified_origins(
            time_ns, first_test_origin, last_test_origin, args.origin_count, rng,
        )
    else:
        origins = np.unique(np.linspace(first_test_origin, last_test_origin,
                                        min(args.origin_count, last_test_origin - first_test_origin + 1), dtype=np.int64))
        origin_sampling = {
            "strategy": "evenly-spaced",
            "median_gap_minutes": float(np.median(np.diff(origins) * 5)) if len(origins) > 1 else None,
            "max_gap_minutes": int(np.max(np.diff(origins) * 5)) if len(origins) > 1 else None,
        }
    train_origins = sample_train_origins(train_end, args.train_sample_origins, rng)
    if len(origins) != args.origin_count:
        print(f"Using {len(origins)} valid test origins (requested {args.origin_count}).", flush=True)
    if np.any(train_origins + max(HORIZONS) >= train_end):
        raise AssertionError("A training target reached the test split")

    neighbors, correlations, graph_build_seconds = build_correlation_graph(
        flow, active_global, train_end, args.correlation_origins,
        args.correlation_neighbors, rng, means_full,
    )
    neighbor_index = np.zeros((sensor_count, args.correlation_neighbors), dtype=np.int32)
    neighbor_valid = np.zeros_like(neighbor_index, dtype=np.float32)
    neighbor_globals: list[list[int]] = []
    graph_edges = []
    for node, peers in enumerate(neighbors):
        valid_peers = peers[:args.correlation_neighbors]
        if valid_peers:
            neighbor_index[node, :len(valid_peers)] = valid_peers
            neighbor_valid[node, :len(valid_peers)] = 1.0
        peer_global = active_global[np.asarray(valid_peers, dtype=np.int64)] if valid_peers else np.asarray([], dtype=np.int64)
        neighbor_globals.append(list(map(int, peer_global)))
        for peer in valid_peers:
            graph_edges.append({
                "target_index": int(active_global[node]), "target_station_id": sensor_ids[int(active_global[node])],
                "neighbor_index": int(active_global[peer]), "neighbor_station_id": sensor_ids[int(active_global[peer])],
                "train_correlation": float(correlations[node, peer]),
            })
    del correlations
    gc.collect()
    neighbor_degree = neighbor_valid.sum(axis=1)
    print(f"Train-only correlation graph: {len(graph_edges):,} directed similarity edges; "
          f"mean degree={neighbor_degree.mean():.2f}; build={graph_build_seconds:.2f}s", flush=True)

    # Reference: the current recursive Graph AR, refit for the CA-HIS panel.
    graph_ar, graph_ar_fit, graph_ar_meta = fit_graph_ar(
        flow, observed, active_global, neighbors, train_origins, train_end,
    )
    graph_ar_predictions, graph_ar_inference = time_model(
        origins, sensor_count,
        lambda origin: predict_graph_ar(flow, origin, active_global, graph_ar),
    )
    print(f"CA Graph AR fit={graph_ar_fit:.2f}s inference/{len(origins)}={graph_ar_inference:.2f}s", flush=True)

    # Method 2: direct seasonal graph regression.
    direct_models, direct_fit, direct_meta = fit_direct_graph(
        flow, observed, active_global, neighbors, train_origins, train_end,
    )
    direct_predictions, direct_inference = time_model(
        origins, sensor_count,
        lambda origin: predict_direct_graph(flow, origin, direct_models, active_global,
                                            neighbor_index, neighbor_valid),
    )
    print(f"CA seasonal direct fit={direct_fit:.2f}s inference/{len(origins)}={direct_inference:.2f}s", flush=True)

    # Method 3: STID-lite with embeddings for all available CA-HIS sensors.
    torch.manual_seed(args.seed)
    stid_model, stid_fit, stid_meta = fit_stid(
        flow, observed, active_global, train_origins, active_means, active_scales, args,
    )
    stid_predictions, stid_inference = time_model(
        origins, sensor_count,
        lambda origin: predict_stid(flow, origin, active_global, active_means, active_scales, stid_model),
    )
    print(f"CA STID-lite fit={stid_fit:.2f}s inference/{len(origins)}={stid_inference:.2f}s", flush=True)

    # Method 4: shallow global boosted trees, using the same train-only graph peers.
    lgbm_models, lgbm_fit, lgbm_meta = fit_lightgbm(
        flow, observed, active_global, neighbor_index, neighbor_valid,
        train_origins, train_end, active_means, active_scales, args,
    )
    lgbm_predictions, lgbm_inference = time_model(
        origins, sensor_count,
        lambda origin: predict_lightgbm(flow, origin, active_global, neighbor_index,
                                        neighbor_valid, active_means, active_scales,
                                        lgbm_models, args.threads),
    )
    print(f"CA LightGBM fit={lgbm_fit:.2f}s inference/{len(origins)}={lgbm_inference:.2f}s", flush=True)

    persistence_predictions = np.empty((len(origins), sensor_count, len(HORIZONS)), dtype=np.float32)
    for index, origin in enumerate(origins):
        persistence_predictions[index] = np.asarray(flow[int(origin), active_global])[:, None]
    predictions = {
        "graph_ar_recursive_traincorr": graph_ar_predictions,
        "seasonal_graph_linear_direct": direct_predictions,
        "stid_lite": stid_predictions,
        "lightgbm_global_shallow": lgbm_predictions,
        "persistence": persistence_predictions,
    }
    performance = []
    for horizon_index, horizon in enumerate(HORIZONS):
        targets = origins + horizon
        actual = np.asarray(flow[targets, :][:, active_global], dtype=np.float32)
        valid = np.asarray(observed[targets, :][:, active_global], dtype=bool) & np.isfinite(actual)
        for method, pred in predictions.items():
            performance.append({
                "method": method, "horizon_steps": horizon, "horizon_minutes": horizon * 5,
                "forecast_origins": int(len(origins)), **masked_metrics(actual, pred[:, :, horizon_index], valid),
            })

    graph_build_plus_fit = graph_build_seconds + graph_ar_fit
    fit_times = {
        "graph_ar_recursive_traincorr": graph_build_plus_fit,
        "seasonal_graph_linear_direct": graph_build_seconds + direct_fit,
        "stid_lite": stid_fit,
        "lightgbm_global_shallow": graph_build_seconds + lgbm_fit,
    }
    infer_times = {
        "graph_ar_recursive_traincorr": graph_ar_inference,
        "seasonal_graph_linear_direct": direct_inference,
        "stid_lite": stid_inference,
        "lightgbm_global_shallow": lgbm_inference,
    }
    graph_ms = graph_ar_inference * 1000.0 / len(origins)
    latency = []
    for method, seconds in infer_times.items():
        ms_per_origin = seconds * 1000.0 / len(origins)
        latency.append({
            "method": method, "graph_build_plus_fit_seconds": fit_times[method],
            "inference_seconds_test_origins": seconds, "inference_ms_per_origin": ms_per_origin,
            "test_origin_count": int(len(origins)),
            "latency_vs_graph_ar": ms_per_origin / max(graph_ms, 1e-9),
            "projected_seconds_per_origin_10000_sensors": ms_per_origin / 1000.0 * (10_000 / sensor_count),
        })

    test_mask_total = 0
    test_cell_total = (time_steps - train_end) * sensor_count
    for start in range(train_end, time_steps, 4096):
        end = min(start + 4096, time_steps)
        test_mask_total += int(np.asarray(observed[start:end, :][:, active_global], dtype=np.uint8).sum())
    test_coverage_pct = 100.0 * test_mask_total / max(test_cell_total, 1)
    start_text = str(time_ns[train_end].astype("datetime64[ns]"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "performance.csv", performance,
               ["method", "horizon_steps", "horizon_minutes", "forecast_origins", "samples",
                "observed_target_coverage_pct", "mae", "rmse", "wape_pct", "r2_pooled", "actual_mean"])
    write_rows(args.output_dir / "latency.csv", latency,
               ["method", "graph_build_plus_fit_seconds", "inference_seconds_test_origins", "test_origin_count",
                "inference_ms_per_origin", "latency_vs_graph_ar", "projected_seconds_per_origin_10000_sensors"])
    write_rows(args.output_dir / "train_correlation_graph_edges.csv", graph_edges,
               ["target_index", "target_station_id", "neighbor_index", "neighbor_station_id", "train_correlation"])

    sensor_rows = []
    active_set = set(map(int, active_global))
    for sensor_index, station_id in enumerate(sensor_ids):
        sensor_rows.append({
            "hdf5_sensor_index": sensor_index, "station_id": station_id,
            "train_observed_count": int(train_data_meta["counts"][sensor_index]),
            "train_observed_coverage_pct": 100 * float(train_data_meta["counts"][sensor_index]) / train_end,
            "active_for_benchmark": sensor_index in active_set,
        })
    write_rows(args.output_dir / "sensor_train_coverage.csv", sensor_rows,
               ["hdf5_sensor_index", "station_id", "train_observed_count",
                "train_observed_coverage_pct", "active_for_benchmark"])

    np.savez_compressed(
        args.output_dir / "predictions.npz",
        origins=origins, sensor_indices=active_global,
        sensor_ids=np.asarray([sensor_ids[i] for i in active_global]),
        horizons=np.asarray(HORIZONS),
        actual=np.stack([np.asarray(flow[origins + h, :][:, active_global], dtype=np.float32) for h in HORIZONS], axis=2),
        observed=np.stack([np.asarray(observed[origins + h, :][:, active_global], dtype=np.uint8) for h in HORIZONS], axis=2),
        **{method: values for method, values in predictions.items()},
    )

    latency_limit_ratio = max(row["latency_vs_graph_ar"] for row in latency if row["method"] != "graph_ar_recursive_traincorr")
    metadata = {
        "dataset": str(args.input_h5), "year": 2017,
        "hdf5_time_steps": time_steps, "hdf5_sensor_count": len(sensor_ids),
        "active_sensor_count": sensor_count, "requested_scale": 10_000,
        "available_sensor_limit": len(sensor_ids),
        "sensor_ids_unique": True, "timestamps_contiguous_5min": True,
        "time_start": str(time_ns[0].astype("datetime64[ns]")),
        "time_end": str(time_ns[-1].astype("datetime64[ns]")),
        "train_ratio": args.train_ratio, "train_start_index": 0,
        "train_end_exclusive": train_end, "test_start_index": train_end,
        "test_end_exclusive": time_steps, "test_start_time": start_text,
        "test_steps": time_steps - train_end,
        "forecast_origin_count": int(len(origins)), "forecast_origin_indices": origins.tolist(),
        "forecast_origin_sampling": origin_sampling,
        "forecast_horizons_steps": list(HORIZONS), "forecast_horizons_minutes": [h * 5 for h in HORIZONS],
        "scored_pairs_by_horizon": {str(row["horizon_steps"]): row["samples"] for row in performance
                                     if row["method"] == "stid_lite"},
        "test_observed_cell_coverage_pct_active_sensors": test_coverage_pct,
        "train_sample_origin_count": int(len(train_origins)),
        "train_sample_origin_indices": train_origins.tolist(),
        "training_data": {k: v for k, v in train_data_meta.items() if k != "counts"},
        "causal_missing_value_policy": "Inputs use forward fill from the most recent observed value at or before the input tick; only originally observed targets are scored or used as labels.",
        "graph": {
            "kind": "directed top-k Pearson flow-correlation neighbors",
            "built_from_training_only": True,
            "sampled_training_ticks": args.correlation_origins,
            "neighbor_limit": args.correlation_neighbors,
            "edge_count": len(graph_edges),
            "mean_degree": float(neighbor_degree.mean()),
            "build_seconds": graph_build_seconds,
            "physical_map_available_for_all_sensors": False,
        },
        "models": {
            "graph_ar_recursive_traincorr": {**graph_ar_meta, "fit_seconds": graph_ar_fit},
            "seasonal_graph_linear_direct": {"fit_seconds": direct_fit, "features": 12 + 2 + 4,
                                               "training_examples": direct_meta},
            "stid_lite": {**stid_meta, "fit_seconds": stid_fit},
            "lightgbm_global_shallow": {**lgbm_meta, "fit_seconds": lgbm_fit},
        },
        "latency": latency,
        "max_candidate_latency_ratio_to_graph_ar": latency_limit_ratio,
        "leakage_checks": {
            "strict_chronological_70_30_split": True,
            "all_model_training_targets_before_test_start": True,
            "graph_correlations_fit_only_on_train_ticks": True,
            "scalers_fit_only_on_train_observations": True,
            "forecast_features_use_indices_at_or_before_each_origin": True,
            "multi_step_graph_ar_uses_own_predictions_after_origin": True,
            "missing_test_targets_excluded_from_metrics": True,
            "zeros_preserved_as_observed_values": True,
        },
        "software_versions": {"numpy": np.__version__, "torch": torch.__version__,
                              "lightgbm": lgb.__version__},
        "performance": performance,
        "outputs": {"performance": "performance.csv", "latency": "latency.csv",
                    "predictions": "predictions.npz", "sensor_coverage": "sensor_train_coverage.csv",
                    "train_only_graph": "train_correlation_graph_edges.csv"},
    }
    (args.output_dir / "benchmark.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    report = [
        "# CA-HIS 2017 forecasting scale benchmark", "",
        f"The HDF5 contains **{len(sensor_ids):,} unique station IDs**, not 10,000; all usable IDs "
        f"({sensor_count:,}) are included. The 70/30 chronological split trains through index "
        f"{train_end-1:,} and tests from index {train_end:,} to {time_steps-1:,}.", "",
        f"The test set uses {len(origins)} forecast origins selected with the `{origin_sampling['strategy']}` strategy "
        f"and horizons 15/30/60 minutes. "
        f"Each model is scored on the same originally observed target cells (coverage {test_coverage_pct:.2f}% over active sensors).", "",
        "## Performance", "",
        "| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Observed samples |", "|---:|---|---:|---:|---:|---:|---:|",
    ]
    names = {"graph_ar_recursive_traincorr": "Graph AR recursive (train-correlation graph)",
             "seasonal_graph_linear_direct": "Seasonal graph linear (direct)",
             "stid_lite": "STID-lite", "lightgbm_global_shallow": "LightGBM global shallow",
             "persistence": "Persistence"}
    for horizon in HORIZONS:
        for row in performance:
            if row["horizon_steps"] == horizon:
                report.append(f"| {horizon*5} min | {names[row['method']]} | {row['mae']:.3f} | {row['rmse']:.3f} | "
                               f"{row['wape_pct']:.2f}% | {row['r2_pooled']:.4f} | {row['samples']:,} |")
    report.extend(["", "## Latency", "",
                   "Inference time includes feature preparation and model output for all active nodes at each origin; it excludes HDF5 loading and training. "
                   "The 10,000-node column is a linear throughput projection from the measured CA-HIS run, not a 10,000-node measurement.", "",
                   "| Method | Setup (s; graph build included for graph models) | Inference / test origins (s) | ms/origin | × Graph AR | Projected / 10k sensors (s/origin) |",
                   "|---|---:|---:|---:|---:|---:|"])
    for row in latency:
        report.append(f"| {names[row['method']]} | {row['graph_build_plus_fit_seconds']:.2f} | "
                      f"{row['inference_seconds_test_origins']:.3f} | {row['inference_ms_per_origin']:.2f} | "
                      f"{row['latency_vs_graph_ar']:.2f}× | {row['projected_seconds_per_origin_10000_sensors']:.2f} |")
    if "selected_test_dates" in origin_sampling:
        hour_counts = list(origin_sampling["hour_of_day_counts"].values())
        origin_detail = (
            f" The sample uses {', '.join(origin_sampling['selected_test_dates'])}, with "
            f"{min(origin_sampling['origins_per_selected_date'].values())}–"
            f"{max(origin_sampling['origins_per_selected_date'].values())} origins per date and "
            f"{min(hour_counts)}–{max(hour_counts)} origins in each hour-of-day bin."
        )
    else:
        origin_detail = ""
    report.extend(["", "## Data integrity and method notes", "",
                   f"- CA-HIS time axis spans 2017 at 5-minute spacing. Train is `[0, {train_end})`; test is `[{train_end}, {time_steps})`. "
                   "Train targets, normalization statistics, sampled fit origins, and graph correlations all end before the test split.",
                   "- Inputs replace missing flow with the latest earlier observation only. A missing target is not treated as truth: it is excluded from both fitting labels and test metrics. Zero flow remains a valid observed value.",
                   f"- {len(sensor_ids) - sensor_count:,} station IDs with no observed value anywhere in the training split are excluded; their flow cannot be learned without past labels.",
                   "- The full CA-HIS file does not provide road coordinates/topology for all sensor IDs. Graph methods therefore use a directed top-k similarity graph from training-period correlations; it must not be interpreted as physical road connectivity.",
                   f"- Origin selection: {origin_sampling['strategy']}; median gap {origin_sampling['median_gap_minutes']:.0f} minutes and maximum gap "
                   f"{origin_sampling['max_gap_minutes']:,} minutes (~{origin_sampling['max_gap_minutes'] / 1440:.1f} days). "
                   f"{origin_detail} This remains a sampled evaluation, not a full rolling replay. "
                   "Online inputs for each origin stop at that origin; graph AR rolls its own predictions forward.",
                   "- The table includes the current recursive Graph AR refit on the same CA data as the latency reference, plus the three requested alternatives. Chronos-2 was not re-run over 8,600 sensors.", ""])
    (args.output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote CA-HIS scale report: {args.output_dir / 'report.md'}", flush=True)
    for row in latency:
        print(f"LATENCY {row['method']}: {row['inference_seconds_test_origins']:.3f}s/{len(origins)} origins, "
              f"{row['latency_vs_graph_ar']:.2f}x Graph AR, projected "
              f"{row['projected_seconds_per_origin_10000_sensors']:.2f}s per 10k-node origin", flush=True)
    for row in performance:
        print(f"PERF {row['horizon_minutes']}m {row['method']}: MAE={row['mae']:.3f} "
              f"WAPE={row['wape_pct']:.2f}% R2={row['r2_pooled']:.4f} n={row['samples']:,}", flush=True)
    print(f"TEST ORIGINS: {origin_sampling}", flush=True)
    return metadata


def main() -> None:
    args = parse_args()
    if not args.input_h5.is_file():
        raise SystemExit(f"CA-HIS HDF5 not found: {args.input_h5}. Extract ca_his_raw_2017.h5 from the supplied zip first.")
    if not 0.5 < args.train_ratio < 0.9:
        raise SystemExit("train-ratio must be between 0.5 and 0.9")
    if min(args.origin_count, args.train_sample_origins, args.correlation_origins,
           args.correlation_neighbors, args.stid_epochs, args.batch_size, args.threads,
           args.chunk_rows) < 1:
        raise SystemExit("All scale, sampling, training, and threading values must be positive")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    time_steps, sensor_count, train_end, sensor_ids, time_ns = check_hdf5(args.input_h5, args.train_ratio)
    if sensor_count != 8600:
        print(f"Notice: HDF5 has {sensor_count:,} station IDs (the provided CA-HIS 2017 file has 8,600).", flush=True)
    print(f"CA-HIS 2017: {time_steps:,} ticks x {sensor_count:,} unique stations; "
          f"train_end={train_end:,}; held-out test={time_steps-train_end:,} ticks.", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ca_his_2017_scale_") as temp_name:
        temp_dir = Path(temp_name)
        flow, observed, active_global, means, scales, counts, panel_meta = materialize_causal_panel(
            args.input_h5, temp_dir, time_steps, sensor_count, train_end, args.chunk_rows,
        )
        panel_meta["counts"] = counts
        run_benchmark(args, flow, observed, active_global, sensor_ids, time_ns,
                      train_end, means, scales, panel_meta)
        flow.flush()
        observed.flush()
        del flow, observed
        gc.collect()


if __name__ == "__main__":
    main()
