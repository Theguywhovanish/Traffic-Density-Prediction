"""Optional shared STID-lite predictor for raw flow, occupancy, and speed."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from .data import TrafficData, load_pems04
from .features import FEATURE_NAMES, LOOKBACK, feature_matrix
from .pipeline import chronological_boundaries

HORIZONS = tuple(range(1, 13))
CHANNELS = ("flow", "occupancy", "speed")


def target_calendar(num_steps: int) -> np.ndarray:
    steps = np.arange(num_steps, dtype=np.float32)
    slots = np.mod(steps, 288)
    weekdays = np.mod(np.floor_divide(steps.astype(np.int64), 288), 7)
    return np.column_stack((np.sin(2*np.pi*slots/288), np.cos(2*np.pi*slots/288),
                            np.sin(2*np.pi*weekdays/7), np.cos(2*np.pi*weekdays/7))).astype(np.float32)


class STIDLite(nn.Module):
    """Shared sensor/horizon MLP; one direct prediction per sensor and horizon."""

    def __init__(self, feature_count: int, sensors: int, target_mean: np.ndarray,
                 target_scale: np.ndarray, embedding_dim: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.sensor_embedding = nn.Embedding(sensors, embedding_dim)
        self.horizon_embedding = nn.Embedding(len(HORIZONS), embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(feature_count + embedding_dim * 2 + 4, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 3),
        )
        self.register_buffer("target_mean", torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer("target_scale", torch.as_tensor(target_scale, dtype=torch.float32))

    def encode(self, features: torch.Tensor, sensor_ids: torch.Tensor,
               horizon_ids: torch.Tensor, calendar: torch.Tensor) -> torch.Tensor:
        x = torch.cat((features, self.sensor_embedding(sensor_ids),
                       self.horizon_embedding(horizon_ids), calendar), dim=1)
        for layer in list(self.network.children())[:-1]:
            x = layer(x)
        return x

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = self.network[-1](hidden)
        raw = normalized * self.target_scale + self.target_mean
        return torch.stack((torch.nn.functional.softplus(raw[:, 0]),
                            torch.sigmoid(raw[:, 1]),
                            torch.nn.functional.softplus(raw[:, 2]) + 1e-3), dim=1)

    def forward(self, features: torch.Tensor, sensor_ids: torch.Tensor,
                horizon_ids: torch.Tensor, calendar: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(features, sensor_ids, horizon_ids, calendar))


def _valid_origins(start: int, end: int) -> np.ndarray:
    return np.arange(max(LOOKBACK, start), end - max(HORIZONS), dtype=np.int32)


def _features_for_origins(data: TrafficData, origins: np.ndarray) -> np.ndarray:
    return np.stack([feature_matrix(data, int(step)) for step in origins]).astype(np.float32)


def _tensor_batch(model: STIDLite, feature: torch.Tensor, origin_steps: torch.Tensor,
                  sensor_ids: torch.Tensor, horizon_ids: torch.Tensor,
                  calendar: torch.Tensor) -> torch.Tensor:
    return model(feature, sensor_ids, horizon_ids,
                 calendar[origin_steps + horizon_ids + 1])


def _predict_origin(model: STIDLite, scaler_mean: torch.Tensor, scaler_scale: torch.Tensor,
                    data: TrafficData, step: int, calendar: torch.Tensor) -> tuple[np.ndarray, float]:
    features = torch.from_numpy(feature_matrix(data, step)).float()
    features = (features - scaler_mean) / scaler_scale
    # Order is sensor-major then horizon: reshape is [sensor, horizon, channel].
    features = features.repeat_interleave(len(HORIZONS), dim=0)
    sensors = torch.arange(data.sensors).repeat_interleave(len(HORIZONS))
    horizons = torch.arange(len(HORIZONS)).repeat(data.sensors)
    origins = torch.full((data.sensors * len(HORIZONS),), step, dtype=torch.long)
    start = time.perf_counter()
    with torch.inference_mode():
        prediction = _tensor_batch(model, features, origins, sensors, horizons, calendar)
    latency = (time.perf_counter() - start) * 1000
    return prediction.numpy().reshape(data.sensors, len(HORIZONS), 3), latency


def _aggregate_metrics(model: STIDLite, data: TrafficData, origins: np.ndarray,
                       scaler_mean: torch.Tensor, scaler_scale: torch.Tensor,
                       calendar: torch.Tensor) -> tuple[list[dict[str, Any]], list[float]]:
    # Stream across origins so all test ticks are scored without holding a huge
    # [time,sensor,horizon,channel] prediction array in memory.
    sums: dict[tuple[int, int], np.ndarray] = {}
    latencies: list[float] = []
    for step in origins:
        prediction, latency = _predict_origin(model, scaler_mean, scaler_scale, data, int(step), calendar)
        latencies.append(latency)
        truth = data.raw[int(step) + np.asarray(HORIZONS), :, :].transpose(1, 0, 2)
        persistence = np.broadcast_to(data.raw[int(step), :, None, :], truth.shape)
        for hix in range(len(HORIZONS)):
            for channel in range(3):
                key = (hix, channel)
                if key not in sums:
                    # abs error, squared error, abs truth, y, y^2, baseline abs/squared
                    sums[key] = np.zeros(7, dtype=np.float64)
                y = truth[:, hix, channel].astype(np.float64)
                p = prediction[:, hix, channel].astype(np.float64)
                b = persistence[:, hix, channel].astype(np.float64)
                error, base_error = p - y, b - y
                acc = sums[key]
                acc[0] += np.abs(error).sum()
                acc[1] += np.square(error).sum()
                acc[2] += np.abs(y).sum()
                acc[3] += y.sum()
                acc[4] += np.square(y).sum()
                acc[5] += np.abs(base_error).sum()
                acc[6] += np.square(base_error).sum()
    rows = []
    count = max(1, len(origins) * data.sensors)
    for (hix, channel), acc in sorted(sums.items()):
        mae, rmse = acc[0] / count, math.sqrt(acc[1] / count)
        variance = acc[4] - acc[3] ** 2 / count
        rows.append({
            "metric": CHANNELS[channel], "horizon_min": (hix + 1) * 5,
            "n": count, "mae": mae, "rmse": rmse,
            "wape": acc[0] / max(acc[2], 1e-12),
            "normalized_mae": mae / max(acc[2] / count, 1e-12),
            "r2": 1.0 - acc[1] / variance if variance > 0 else None,
            "persistence_mae": acc[5] / count,
            "persistence_rmse": math.sqrt(acc[6] / count),
        })
    return rows, latencies


def train_and_benchmark(data_path: str | Path, graph_path: str | Path,
                        output_dir: str | Path, *, max_train_origins: int = 1000,
                        validation_origins: int = 256, epochs: int = 12,
                        patience: int = 3, batch_size: int = 8192,
                        seed: int = 42, torch_threads: int = 4) -> dict[str, Any]:
    """Fit on train only; choose epoch on validation; score every valid test origin."""
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, torch_threads))
    data = load_pems04(data_path, graph_path)
    if data.sensors < 1:
        raise ValueError("STID checkpoint requires at least one sensor")
    train_end, val_end = chronological_boundaries(data.steps)
    train_candidates = _valid_origins(0, train_end)
    rng = np.random.default_rng(seed)
    if len(train_candidates) > max_train_origins:
        train_origins = np.sort(rng.choice(train_candidates, size=max_train_origins, replace=False))
    else:
        train_origins = train_candidates
    val_candidates = _valid_origins(train_end, val_end)
    if len(val_candidates) > validation_origins:
        ix = np.linspace(0, len(val_candidates) - 1, validation_origins, dtype=int)
        val_origins = val_candidates[ix]
    else:
        val_origins = val_candidates
    test_origins = _valid_origins(val_end, data.steps)
    if not len(train_origins) or not len(val_origins) or not len(test_origins):
        raise ValueError("Not enough causal train/validation/test origins for 12 horizons")

    train_features = _features_for_origins(data, train_origins)
    feature_mean = train_features.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    feature_scale = train_features.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    feature_scale[feature_scale < 1e-6] = 1.0
    train_features = (train_features - feature_mean) / feature_scale
    # Only rows before the train boundary are used to fit target scaling.
    target_mean = data.raw[:train_end].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    target_scale = data.raw[:train_end].std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    target_scale[target_scale < 1e-6] = 1.0

    model = STIDLite(train_features.shape[-1], data.sensors, target_mean, target_scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    feature_tensor = torch.from_numpy(train_features)
    raw_tensor = torch.from_numpy(data.raw)
    calendar = torch.from_numpy(target_calendar(data.steps))
    mean_t, scale_t = torch.from_numpy(feature_mean), torch.from_numpy(feature_scale)
    target_scale_t = torch.from_numpy(target_scale)
    records_per_origin = data.sensors * len(HORIZONS)
    total_records = len(train_origins) * records_per_origin
    train_steps = torch.from_numpy(train_origins.astype(np.int64))
    best_val, best_epoch, best_state, stale_epochs = float("inf"), 0, None, 0

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(total_records)
        losses = []
        for start in range(0, total_records, batch_size):
            ids = order[start:start + batch_size]
            origin_index = ids // records_per_origin
            within = ids % records_per_origin
            sensor_ids, horizon_ids = within // len(HORIZONS), within % len(HORIZONS)
            origin_steps = train_steps[origin_index]
            features = feature_tensor[origin_index, sensor_ids]
            labels = raw_tensor[origin_steps + horizon_ids + 1, sensor_ids]
            pred = _tensor_batch(model, features, origin_steps, sensor_ids, horizon_ids, calendar)
            loss = torch.nn.functional.smooth_l1_loss((pred - labels) / target_scale_t,
                                                       torch.zeros_like(labels))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))

        model.eval()
        val_losses = []
        with torch.inference_mode():
            for step in val_origins:
                x = torch.from_numpy(feature_matrix(data, int(step)))
                x = (x - mean_t) / scale_t
                x = x.repeat_interleave(len(HORIZONS), dim=0)
                sensors = torch.arange(data.sensors).repeat_interleave(len(HORIZONS))
                horizons = torch.arange(len(HORIZONS)).repeat(data.sensors)
                origins = torch.full((data.sensors * len(HORIZONS),), int(step), dtype=torch.long)
                pred = _tensor_batch(model, x, origins, sensors, horizons, calendar)
                truth = raw_tensor[int(step) + horizons + 1, sensors]
                val_losses.append(float(torch.mean(torch.square((pred - truth) / target_scale_t))))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_batch_mean_scaled_huber": float(np.mean(losses)),
                        "validation_scaled_mse": val_loss})
        print(f"epoch={epoch} train_loss={np.mean(losses):.6f} validation_loss={val_loss:.6f}", flush=True)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("STID training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    test_rows, latencies = _aggregate_metrics(model, data, test_origins, mean_t, scale_t, calendar)
    latency = {"scope": f"model forward for all {data.sensors} sensors x 12 horizons; excludes feature construction, load, DB, Kafka",
               "mean_ms": float(np.mean(latencies)), "p95_ms": float(np.percentile(latencies, 95)),
               "calls": len(latencies)}
    metadata = {
        "model": "STID-lite shared MLP",
        "dataset": "PEMS04" if data.sensors == 307 else f"PEMS04_D04_{data.sensors}",
        "dataset_shape": list(data.raw.shape),
        "feature_names": list(FEATURE_NAMES), "lookback_steps": LOOKBACK,
        "horizons_steps": list(HORIZONS), "horizons_minutes": [h * 5 for h in HORIZONS],
        "channel_order": list(CHANNELS), "output_layout": "[sensor_id, horizon_5_to_60_by_5, channel_flow_occupancy_speed]",
        "sensor_order": list(range(data.sensors)), "split": {"train": [0, train_end],
            "validation": [train_end, val_end], "test": [val_end, data.steps]},
        "train_origins_used": len(train_origins), "validation_origins_for_early_stopping": len(val_origins),
        "test_origins_scored": len(test_origins), "seed": seed, "best_epoch": best_epoch,
        "epochs_requested": epochs, "validation_loss_scaled_mse": best_val,
        "batch_size": batch_size, "patience": patience, "threads": torch.get_num_threads(),
        "device": str(feature_tensor.device), "torch_version": str(torch.__version__),
        "feature_mean": feature_mean.tolist(), "feature_scale": feature_scale.tolist(),
        "target_mean": target_mean.tolist(), "target_scale": target_scale.tolist(),
        "output_bounds": {"flow": ">=0", "occupancy": "[0,1]", "speed": ">0"},
        "distance_graph_use": "neighbor features only; not road/junction topology",
    }
    report: dict[str, Any] = {"metadata": metadata, "test_metrics": test_rows,
                              "latency": latency, "history": history}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, output / "stid_lite.pt")
    (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test_rows[0]))
        writer.writeheader()
        writer.writerows(test_rows)
    lines = ["# STID-lite PEMS04 benchmark", "", f"Selected epoch: {best_epoch}",
             f"Train origins: {len(train_origins)}; validation origins: {len(val_origins)}; "
             f"test origins scored: {len(test_origins)} (all valid test ticks).", "",
             f"Forward latency mean/p95: {latency['mean_ms']:.3f}/{latency['p95_ms']:.3f} ms "
             f"for {data.sensors} sensors × 12 horizons; excludes feature construction and serving overhead.", "",
             "| Metric | Horizon | MAE | RMSE | WAPE | nMAE | R² | Persistence MAE |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in test_rows:
        r2 = "NA" if row["r2"] is None else f"{row['r2']:.5f}"
        lines.append(f"| {row['metric']} | {row['horizon_min']} | {row['mae']:.5f} | {row['rmse']:.5f} | "
                     f"{row['wape']:.5f} | {row['normalized_mae']:.5f} | {r2} | {row['persistence_mae']:.5f} |")
    (output / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
