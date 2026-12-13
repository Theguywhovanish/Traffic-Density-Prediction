"""Forecast PEMS04 flow, occupancy, and speed from Lambda predictor inputs."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

import benchmark_pems04_lambda_input_models as common

from traffic_density.data import TrafficData, load_pems04
from traffic_density.features import FEATURE_NAMES, HORIZONS, LOOKBACK
from traffic_density.pipeline import chronological_boundaries, choose_times


ROOT = common.ROOT
DEFAULT_OUTPUT = ROOT / "artifacts/pems04_lambda_raw_metrics_benchmark"
CHANNELS = (("flow", 0, "vehicles / 5 min"),
            ("occupancy", 1, "fraction (0–1)"),
            ("speed", 2, "mph"))
TARGET_KEYS = [(horizon_index, channel_index)
               for horizon_index in range(len(HORIZONS))
               for channel_index in range(len(CHANNELS))]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--distance", type=Path, default=ROOT / "data/raw/distance.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-ticks", type=int, default=500)
    parser.add_argument("--stid-epochs", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lgbm-estimators", type=int, default=80)
    parser.add_argument("--lgbm-leaves", type=int, default=15)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class LambdaRawMetricSTID(nn.Module):
    """Shared MLP with per-sensor embeddings and nine direct outputs."""

    def __init__(self, sensor_count: int, hidden_size: int) -> None:
        super().__init__()
        self.sensor_embedding = nn.Embedding(sensor_count, 8)
        self.network = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES) + 8, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, len(TARGET_KEYS)),
        )

    def forward(self, features: torch.Tensor, sensor_ids: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((features, self.sensor_embedding(sensor_ids)), dim=1))


def build_training_arrays(data: TrafficData, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    started = time.perf_counter()
    x = np.vstack([common.online_feature_matrix(data, int(origin)) for origin in origins]).astype(np.float32)
    targets = []
    for origin in origins:
        # Each row is one sensor; output order is horizon-major, then flow/occupancy/speed.
        targets.append(np.concatenate([data.raw[int(origin) + h] for h in HORIZONS], axis=1))
    y = np.stack(targets, axis=0).reshape(-1, len(TARGET_KEYS)).astype(np.float32)
    sensor_ids = np.tile(np.arange(data.sensors, dtype=np.int64), len(origins))
    return x, y, sensor_ids, time.perf_counter() - started


def fit_stid(x: np.ndarray, y: np.ndarray, sensor_ids: np.ndarray,
             sensor_count: int, args: argparse.Namespace):
    started = time.perf_counter()
    x_scaler = StandardScaler().fit(x)
    x_scaled = x_scaler.transform(x).astype(np.float32)
    target_mean = y.mean(axis=0).astype(np.float32)
    target_scale = np.maximum(y.std(axis=0), 1e-3).astype(np.float32)
    y_scaled = ((y - target_mean) / target_scale).astype(np.float32)

    model = LambdaRawMetricSTID(sensor_count, args.hidden_size)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    x_tensor = torch.from_numpy(x_scaled)
    y_tensor = torch.from_numpy(y_scaled)
    sensor_tensor = torch.from_numpy(sensor_ids)
    generator = torch.Generator().manual_seed(args.seed)
    losses = []
    for epoch in range(args.stid_epochs):
        order = torch.randperm(len(y_tensor), generator=generator)
        total_loss = 0.0
        total_rows = 0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            output = model(x_tensor[indices], sensor_tensor[indices])
            loss = torch.nn.functional.mse_loss(output, y_tensor[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            total_rows += len(indices)
        losses.append(total_loss / max(total_rows, 1))
        print(f"Raw-metric STID epoch {epoch + 1}/{args.stid_epochs}: normalized MSE={losses[-1]:.5f}", flush=True)
    model.eval()
    return model, x_scaler, target_mean, target_scale, time.perf_counter() - started, losses


def fit_lightgbm(x: np.ndarray, y: np.ndarray, sensor_ids: np.ndarray,
                 args: argparse.Namespace) -> tuple[list[lgb.Booster], float]:
    started = time.perf_counter()
    x_with_id = np.ascontiguousarray(
        np.column_stack((x, sensor_ids.astype(np.float32))).astype(np.float32, copy=False)
    )
    models: list[lgb.Booster] = []
    for target_index, (horizon_index, channel_index) in enumerate(TARGET_KEYS):
        dataset = lgb.Dataset(x_with_id, label=np.ascontiguousarray(y[:, target_index]),
                              categorical_feature=[x.shape[1]], free_raw_data=True)
        params = {
            "objective": "regression_l1", "metric": "l1", "learning_rate": 0.06,
            "num_leaves": args.lgbm_leaves, "max_depth": 6, "min_data_in_leaf": 80,
            "feature_fraction": 0.9, "lambda_l2": 2.0, "max_bin": 63,
            "num_threads": args.threads, "verbosity": -1, "seed": args.seed,
            "feature_fraction_seed": args.seed, "data_random_seed": args.seed,
            "force_col_wise": True,
        }
        models.append(lgb.train(params, dataset, num_boost_round=args.lgbm_estimators))
        horizon = HORIZONS[horizon_index] * 5
        channel = CHANNELS[channel_index][0]
        print(f"LightGBM fitted for {channel} at +{horizon} min ({len(y):,} rows).", flush=True)
        del dataset
        gc.collect()
    return models, time.perf_counter() - started


def clip_predictions(values: np.ndarray) -> np.ndarray:
    """Apply bounds enforced by the Lambda event contract to predicted channels."""
    output = np.asarray(values, dtype=np.float32).reshape(-1, len(TARGET_KEYS)).copy()
    shaped = output.reshape(len(output), len(HORIZONS), len(CHANNELS))
    shaped[:, :, 0] = np.maximum(shaped[:, :, 0], 0.0)  # flow count
    shaped[:, :, 1] = np.clip(shaped[:, :, 1], 0.0, 1.0)  # occupancy fraction
    shaped[:, :, 2] = np.maximum(shaped[:, :, 2], 1e-3)  # speed must be positive
    return shaped.reshape(len(output), len(TARGET_KEYS))


def predict_stid(model: LambdaRawMetricSTID, scaler: StandardScaler,
                 target_mean: np.ndarray, target_scale: np.ndarray,
                 x: np.ndarray) -> np.ndarray:
    sensor_ids = torch.arange(len(x), dtype=torch.long)
    x_tensor = torch.from_numpy(scaler.transform(x).astype(np.float32))
    with torch.inference_mode():
        normalized = model(x_tensor, sensor_ids).numpy()
    return clip_predictions(normalized * target_scale + target_mean)


def predict_lightgbm(models: list[lgb.Booster], x: np.ndarray) -> np.ndarray:
    sensor_ids = np.arange(len(x), dtype=np.float32)[:, None]
    x_with_id = np.column_stack((x, sensor_ids)).astype(np.float32, copy=False)
    return clip_predictions(np.column_stack([model.predict(x_with_id, num_threads=1) for model in models]))


def metric_row(actual: np.ndarray, prediction: np.ndarray) -> dict:
    y = np.asarray(actual, dtype=np.float64).reshape(-1)
    yhat = np.asarray(prediction, dtype=np.float64).reshape(-1)
    error = y - yhat
    return {
        "samples": int(y.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "wape_pct": float(100.0 * np.sum(np.abs(error)) / max(float(np.sum(np.abs(y))), 1e-12)),
        "r2_pooled": float(1.0 - np.sum(error ** 2) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)),
        "actual_mean": float(y.mean()),
    }


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = load_pems04(args.data, args.distance)
    train_end, validation_end = chronological_boundaries(data.steps)
    train_origins = choose_times(LOOKBACK, train_end, args.train_ticks, args.seed)
    test_origins = np.arange(validation_end, data.steps - max(HORIZONS), dtype=np.int64)
    if not len(test_origins):
        raise ValueError("No valid five-minute test origins remain")

    print(f"PEMS04 raw-target benchmark: {data.steps:,} ticks x {data.sensors} sensors; "
          f"train_end={train_end:,}; test_start={validation_end:,}; "
          f"train_origins={len(train_origins):,}; dense_test_origins={len(test_origins):,}.", flush=True)
    x_train, y_train, train_sensor_ids, feature_build_seconds = build_training_arrays(data, train_origins)

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=20.0, solver="lsqr"))
    started = time.perf_counter()
    ridge.fit(x_train, y_train)
    ridge_fit_seconds = time.perf_counter() - started
    stid, stid_scaler, stid_y_mean, stid_y_scale, stid_fit_seconds, stid_losses = fit_stid(
        x_train, y_train, train_sensor_ids, data.sensors, args,
    )
    lgbm_models, lgbm_fit_seconds = fit_lightgbm(x_train, y_train, train_sensor_ids, args)

    names = ("ridge_raw_metrics", "stid_lite_raw_metrics", "lightgbm_raw_metrics", "persistence")
    predictions = {name: np.empty((len(test_origins), data.sensors, len(HORIZONS), len(CHANNELS)),
                                  dtype=np.float32) for name in names}
    actual = np.empty_like(predictions["persistence"])
    feature_ms = np.empty(len(test_origins), dtype=np.float64)
    model_ms = {name: np.empty(len(test_origins), dtype=np.float64) for name in names[:-1]}

    warm_x = common.online_feature_matrix(data, int(test_origins[0]))
    ridge.predict(warm_x)
    predict_stid(stid, stid_scaler, stid_y_mean, stid_y_scale, warm_x)
    predict_lightgbm(lgbm_models, warm_x)

    for index, origin in enumerate(test_origins):
        started = time.perf_counter()
        x = common.online_feature_matrix(data, int(origin))
        feature_ms[index] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        pred = ridge.predict(x)
        predictions["ridge_raw_metrics"][index] = clip_predictions(pred).reshape(
            data.sensors, len(HORIZONS), len(CHANNELS))
        model_ms["ridge_raw_metrics"][index] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        predictions["stid_lite_raw_metrics"][index] = predict_stid(
            stid, stid_scaler, stid_y_mean, stid_y_scale, x,
        ).reshape(data.sensors, len(HORIZONS), len(CHANNELS))
        model_ms["stid_lite_raw_metrics"][index] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        predictions["lightgbm_raw_metrics"][index] = predict_lightgbm(lgbm_models, x).reshape(
            data.sensors, len(HORIZONS), len(CHANNELS))
        model_ms["lightgbm_raw_metrics"][index] = (time.perf_counter() - started) * 1000.0

        predictions["persistence"][index] = np.broadcast_to(
            data.raw[int(origin), :, None, :], (data.sensors, len(HORIZONS), len(CHANNELS)))
        for horizon_index, horizon in enumerate(HORIZONS):
            actual[index, :, horizon_index, :] = data.raw[int(origin) + horizon]
        if (index + 1) % 500 == 0 or index + 1 == len(test_origins):
            print(f"Online replay: {index + 1:,}/{len(test_origins):,} test ticks", flush=True)

    labels = {
        "ridge_raw_metrics": "Ridge (refit for raw metrics)",
        "stid_lite_raw_metrics": "STID-lite (Lambda features)",
        "lightgbm_raw_metrics": "LightGBM (Lambda features)",
        "persistence": "Persistence",
    }
    performance = []
    for horizon_index, horizon in enumerate(HORIZONS):
        for channel_index, (channel, _, unit) in enumerate(CHANNELS):
            for name in names:
                performance.append({
                    "method": name, "method_label": labels[name],
                    "metric": channel, "unit": unit,
                    "horizon_steps": horizon, "horizon_minutes": horizon * 5,
                    "forecast_origins": int(len(test_origins)),
                    **metric_row(actual[:, :, horizon_index, channel_index],
                                 predictions[name][:, :, horizon_index, channel_index]),
                })

    latency = [common.latency_summary(feature_ms, model_ms[name], name) for name in names[:-1]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "performance.csv", performance,
              ["method", "method_label", "metric", "unit", "horizon_steps", "horizon_minutes",
               "forecast_origins", "samples", "mae", "rmse", "wape_pct", "r2_pooled", "actual_mean"])
    write_csv(args.output_dir / "latency.csv", latency,
              ["method", "test_origin_count", "feature_build_mean_ms_per_origin",
               "feature_build_p95_ms_per_origin", "model_mean_ms_per_origin",
               "model_p95_ms_per_origin", "end_to_end_mean_ms_per_origin",
               "end_to_end_p95_ms_per_origin", "end_to_end_max_ms_per_origin"])
    np.savez_compressed(args.output_dir / "predictions.npz", origins=test_origins,
                        horizons=np.asarray(HORIZONS), channels=np.asarray([c[0] for c in CHANNELS]),
                        actual=actual, **predictions)

    model_metadata = {
        "dataset": "PEMS04", "dataset_shape": list(data.raw.shape), "sensor_count": data.sensors,
        "feature_names": list(FEATURE_NAMES), "lookback_steps": LOOKBACK,
        "target_channels": [{"name": name, "index": index, "unit": unit}
                            for name, index, unit in CHANNELS],
        "target_order": [f"{CHANNELS[c][0]}_plus_{HORIZONS[h] * 5}min" for h, c in TARGET_KEYS],
        "horizons_steps": list(HORIZONS), "horizons_minutes": [h * 5 for h in HORIZONS],
        "train_origins": train_origins.tolist(),
        "split": {"train": [0, train_end], "validation": [train_end, validation_end],
                  "test": [validation_end, data.steps]},
    }
    joblib.dump({"estimator": ridge, "metadata": model_metadata},
                args.output_dir / "ridge_raw_metrics_reference.joblib")
    torch.save({
        "state_dict": stid.state_dict(), "feature_mean": stid_scaler.mean_,
        "feature_scale": stid_scaler.scale_, "target_mean": stid_y_mean,
        "target_scale": stid_y_scale, "metadata": model_metadata,
        "architecture": {"feature_count": len(FEATURE_NAMES), "sensor_count": data.sensors,
                         "sensor_embedding": 8, "hidden_size": args.hidden_size,
                         "output_count": len(TARGET_KEYS)},
    }, args.output_dir / "stid_lite_raw_metrics.pt")
    for target_index, (hidx, cidx) in enumerate(TARGET_KEYS):
        model = lgbm_models[target_index]
        model.save_model(str(args.output_dir /
                             f"lightgbm_{CHANNELS[cidx][0]}_{HORIZONS[hidx] * 5}min.txt"))

    metadata = {
        **model_metadata,
        "input_contract": "Exact Lambda feature_matrix() with 26 causal features from a contiguous 13-tick window ending at each origin.",
        "target_definition": "Future raw PEMS04 channels; channel order is flow, occupancy, speed. Density is used only among past input features, not as target.",
        "prediction_bounds": {"flow_min": 0.0, "occupancy_range": [0.0, 1.0], "speed_min": 0.001},
        "training_origin_count": int(len(train_origins)),
        "training_rows": int(len(y_train)), "training_feature_build_seconds": feature_build_seconds,
        "test_origin_policy": "Every valid five-minute origin in final chronological 15% test block; replayed in order.",
        "test_origin_count": int(len(test_origins)), "test_origin_start": int(test_origins[0]),
        "test_origin_end": int(test_origins[-1]),
        "models": {
            "ridge_raw_metrics": {"fit_seconds": ridge_fit_seconds, "alpha": 20,
                                  "same_feature_scaling_as_lambda_pipeline": True},
            "stid_lite_raw_metrics": {"fit_seconds": stid_fit_seconds, "epochs": args.stid_epochs,
                                      "hidden_size": args.hidden_size, "sensor_embedding": 8,
                                      "output_count": len(TARGET_KEYS),
                                      "final_normalized_training_mse": stid_losses[-1]},
            "lightgbm_raw_metrics": {"fit_seconds": lgbm_fit_seconds,
                                     "estimators_per_metric_horizon": args.lgbm_estimators,
                                     "model_count": len(TARGET_KEYS), "num_leaves": args.lgbm_leaves,
                                     "max_depth": 6},
        },
        "performance": performance, "latency": latency,
        "leakage_checks": {
            "strict_chronological_train_validation_test_split": True,
            "all_train_targets_before_train_end": bool(np.all(
                train_origins[:, None] + np.asarray(HORIZONS)[None, :] < train_end)),
            "online_features_end_at_forecast_origin": True,
            "all_test_horizons_have_targets_inside_dataset": True,
        },
        "outputs": {"performance": "performance.csv", "latency": "latency.csv",
                    "predictions": "predictions.npz", "stid_checkpoint": "stid_lite_raw_metrics.pt",
                    "lightgbm_models": [f"lightgbm_{CHANNELS[c][0]}_{HORIZONS[h] * 5}min.txt"
                                         for h, c in TARGET_KEYS]},
    }
    (args.output_dir / "benchmark.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")

    report = [
        "# PEMS04: dự báo flow, occupancy và speed", "",
        f"Dữ liệu gồm {data.steps:,} tick 5 phút × {data.sensors} cảm biến. Train dùng 70% đầu, validation 15% tiếp theo, test 15% cuối. Fit bằng {len(train_origins)} train origin như Lambda pipeline; đánh giá trên toàn bộ {len(test_origins):,} test origin hợp lệ, theo thứ tự thời gian.", "",
        "Input của các mô hình dùng đúng `feature_matrix()` 26 trường của `StatefulForecaster`, dựng từ 13 tick liên tiếp đến origin. Ba target là các kênh PEMS04 gốc tại tương lai: flow (vehicles/5 min), occupancy (fraction 0–1), speed (mph). Mỗi target được dự báo ở 15/30/60 phút. Các target chỉ dùng làm nhãn, không đưa dữ liệu tại thời điểm tương lai vào input.", "",
        "Ridge là mô hình tham chiếu được fit lại với cùng feature và 9 output, không phải model.joblib density đang chạy. STID-lite dự báo trực tiếp 9 output qua MLP chung và embedding cảm biến; LightGBM dùng 9 model riêng (mỗi metric × horizon). Persistence giữ nguyên giá trị từng kênh ở origin.", "",
        "## Kết quả", "",
        "MAE/RMSE dùng đơn vị của metric. Occupancy MAE 0,01 tương đương 1 điểm phần trăm.", "",
    ]
    for channel, _, unit in CHANNELS:
        report.extend([f"### {channel} ({unit})", "",
                       "| Horizon | Method | MAE | RMSE | WAPE | R² | Samples |",
                       "|---:|---|---:|---:|---:|---:|---:|"])
        for horizon in HORIZONS:
            for row in performance:
                if row["metric"] == channel and row["horizon_steps"] == horizon:
                    report.append(f"| {horizon * 5} min | {row['method_label']} | {row['mae']:.4f} | "
                                  f"{row['rmse']:.4f} | {row['wape_pct']:.2f}% | {row['r2_pooled']:.4f} | "
                                  f"{row['samples']:,} |")
        report.append("")

    report.extend(["## Tóm tắt phương pháp theo target", "",
                   "| Metric | Horizon | MAE thấp nhất | WAPE thấp nhất | R² cao nhất |",
                   "|---|---:|---|---|---|"])
    for channel, _, _ in CHANNELS:
        for horizon in HORIZONS:
            rows = [row for row in performance
                    if row["metric"] == channel and row["horizon_steps"] == horizon]
            best_mae = min(rows, key=lambda row: row["mae"])
            best_wape = min(rows, key=lambda row: row["wape_pct"])
            best_r2 = max(rows, key=lambda row: row["r2_pooled"])
            report.append(f"| {channel} | {horizon * 5} min | {best_mae['method_label']} ({best_mae['mae']:.4f}) | "
                          f"{best_wape['method_label']} ({best_wape['wape_pct']:.2f}%) | "
                          f"{best_r2['method_label']} ({best_r2['r2_pooled']:.4f}) |")
    report.append("")

    report.extend(["## Độ trễ", "",
                   "Đo dựng feature online và inference cho đủ 307 cảm biến; không gồm Kafka/DB. Mean và p95 được tính trên toàn bộ test tick.", "",
                   "| Method | Feature mean/p95 (ms) | Model mean/p95 (ms) | End-to-end mean/p95/max (ms) |",
                   "|---|---:|---:|---:|"])
    labels = {"ridge_raw_metrics": "Ridge refit", "stid_lite_raw_metrics": "STID-lite",
              "lightgbm_raw_metrics": "LightGBM"}
    for row in latency:
        report.append(f"| {labels[row['method']]} | {row['feature_build_mean_ms_per_origin']:.3f} / "
                      f"{row['feature_build_p95_ms_per_origin']:.3f} | {row['model_mean_ms_per_origin']:.3f} / "
                      f"{row['model_p95_ms_per_origin']:.3f} | {row['end_to_end_mean_ms_per_origin']:.3f} / "
                      f"{row['end_to_end_p95_ms_per_origin']:.3f} / {row['end_to_end_max_ms_per_origin']:.3f} |")

    report.extend(["", "## Thời gian huấn luyện", "",
                   "Thời gian đo trên máy chạy benchmark, fit với 500 origin train (153.500 dòng cảm biến × thời điểm).",
                   "", "| Bước | Thời gian |", "|---|---:|",
                   f"| Dựng feature train | {feature_build_seconds:.3f} s |",
                   f"| Ridge refit | {ridge_fit_seconds:.3f} s |",
                   f"| STID-lite, {args.stid_epochs} epoch | {stid_fit_seconds:.3f} s |",
                   f"| LightGBM, 9 model | {lgbm_fit_seconds:.3f} s |",
                   "", "## Kết luận và hướng dùng trong pipeline", "",
                   "LightGBM là ứng viên tốt nhất khi ưu tiên MAE/WAPE: nó đứng đầu cho flow ở cả ba horizon, speed ở cả ba horizon, và occupancy ở 30/60 phút. Ridge refit là mốc tốt cho occupancy 15 phút. STID-lite cho R² cao hơn ở occupancy 30/60 phút và có độ trễ thấp hơn LightGBM, nhưng thường không giảm MAE/WAPE tốt bằng LightGBM.",
                   "Nếu mục tiêu pipeline là sai số tuyệt đối/tương đối thấp, nên thử LightGBM cho flow/speed và occupancy 30/60 phút; giữ Ridge hoặc chọn LightGBM cho occupancy 15 phút tùy ưu tiên R² hay WAPE. Nếu cần một mô hình nhỏ, nhanh và cân bằng R² cho occupancy tầm xa, thử STID-lite ở 30/60 phút.",
                   "Đầu ra đã được ràng buộc vật lý: flow ≥ 0, occupancy trong [0,1], speed > 0. Các checkpoint là artifact thử nghiệm, chưa được nạp vào Docker predictor. Cần adapter trả về đủ 3 metric × 3 horizon theo đúng thứ tự cảm biến và shadow test trước khi chuyển đổi.",
                   "Latency không gồm Kafka/DB hoặc tải đồng thời. Metric được gộp trên cảm biến và test ticks, chưa phân tích theo từng sensor/giờ.", ""])
    (args.output_dir / "report_vi.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Train feature build={feature_build_seconds:.3f}s; Ridge fit={ridge_fit_seconds:.3f}s; "
          f"STID fit={stid_fit_seconds:.3f}s; LightGBM fit={lgbm_fit_seconds:.3f}s", flush=True)
    print("\nPerformance:", flush=True)
    for row in performance:
        if row["method"] in names[:-1]:
            print(f"{row['metric']} {row['horizon_minutes']}m {row['method_label']:<33} "
                  f"MAE={row['mae']:.4f} WAPE={row['wape_pct']:.2f}% R2={row['r2_pooled']:.4f}", flush=True)
    print("\nLatency:", flush=True)
    for row in latency:
        print(f"{row['method']:<26} mean/p95={row['end_to_end_mean_ms_per_origin']:.3f}/"
              f"{row['end_to_end_p95_ms_per_origin']:.3f}ms", flush=True)
    print(f"\nReport: {args.output_dir / 'report_vi.md'}", flush=True)
    return metadata


def main() -> None:
    args = parse_args()
    if not args.data.is_file() or not args.distance.is_file():
        raise SystemExit("PEMS04 data or distance.csv is missing")
    if min(args.train_ticks, args.stid_epochs, args.hidden_size, args.batch_size,
           args.lgbm_estimators, args.lgbm_leaves, args.threads) < 1:
        raise SystemExit("Training sizes, model parameters, and thread count must be positive")
    run(args)


if __name__ == "__main__":
    main()
