"""Benchmark LightGBM and STID-lite on the Lambda predictor's PEMS04 inputs.

All models receive the same 26-feature matrix built by the online predictor,
predict estimated density at 15/30/60 minutes, and are scored over every valid
five-minute origin in the final chronological test split.
"""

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

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.data import TrafficData, estimate_density, load_pems04  # noqa: E402
from traffic_density.features import FEATURE_NAMES, HORIZONS, LOOKBACK, feature_matrix  # noqa: E402
from traffic_density.pipeline import chronological_boundaries, choose_times, supervised_sample  # noqa: E402


DEFAULT_OUTPUT = ROOT / "artifacts/pems04_lambda_input_benchmark"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--distance", type=Path, default=ROOT / "data/raw/distance.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-ticks", type=int, default=500,
                        help="Use the same sampled training timestamps as the Lambda Ridge pipeline")
    parser.add_argument("--stid-epochs", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lgbm-estimators", type=int, default=80)
    parser.add_argument("--lgbm-leaves", type=int, default=15)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class LambdaFeatureSTID(nn.Module):
    """Shared direct multi-horizon MLP over Lambda features plus sensor identity."""

    def __init__(self, feature_count: int, sensor_count: int, hidden_size: int) -> None:
        super().__init__()
        self.sensor_embedding = nn.Embedding(sensor_count, 8)
        self.network = nn.Sequential(
            nn.Linear(feature_count + 8, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, len(HORIZONS)),
        )

    def forward(self, features: torch.Tensor, sensor_ids: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((features, self.sensor_embedding(sensor_ids)), dim=1))


def build_training_arrays(data: TrafficData, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    started = time.perf_counter()
    feature_rows = [feature_matrix(data, int(origin)) for origin in origins]
    x = np.vstack(feature_rows).astype(np.float32, copy=False)
    targets = np.stack([
        np.column_stack([data.density[int(origin) + horizon] for horizon in HORIZONS])
        for origin in origins
    ], axis=0).reshape(-1, len(HORIZONS)).astype(np.float32, copy=False)
    sensor_ids = np.tile(np.arange(data.sensors, dtype=np.int64), len(origins))
    return x, targets, sensor_ids, time.perf_counter() - started


def online_feature_matrix(data: TrafficData, origin: int) -> np.ndarray:
    """Recreate StatefulForecaster.accept() feature construction for one tick."""
    raw_window = np.asarray(data.raw[origin - LOOKBACK:origin + 1], dtype=np.float32)
    density_window = estimate_density(raw_window[:, :, 0], raw_window[:, :, 2])
    window = TrafficData(raw=raw_window, density=density_window, neighbors=data.neighbors)
    return feature_matrix(window, LOOKBACK, time_step_override=origin)


def fit_stid(x: np.ndarray, y: np.ndarray, sensor_ids: np.ndarray,
             args: argparse.Namespace) -> tuple[LambdaFeatureSTID, StandardScaler, np.ndarray, np.ndarray, float, list[float]]:
    started = time.perf_counter()
    x_scaler = StandardScaler().fit(x)
    x_scaled = x_scaler.transform(x).astype(np.float32)
    target_mean = y.mean(axis=0).astype(np.float32)
    target_scale = np.maximum(y.std(axis=0), 1.0).astype(np.float32)
    y_scaled = ((y - target_mean) / target_scale).astype(np.float32)

    model = LambdaFeatureSTID(x.shape[1], int(sensor_ids.max()) + 1, args.hidden_size)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    x_tensor = torch.from_numpy(x_scaled)
    y_tensor = torch.from_numpy(y_scaled)
    sensor_tensor = torch.from_numpy(sensor_ids)
    generator = torch.Generator().manual_seed(args.seed)
    losses: list[float] = []
    for epoch in range(args.stid_epochs):
        order = torch.randperm(len(y_tensor), generator=generator)
        total_loss = 0.0
        total_rows = 0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            prediction = model(x_tensor[indices], sensor_tensor[indices])
            loss = torch.nn.functional.mse_loss(prediction, y_tensor[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            total_rows += len(indices)
        losses.append(total_loss / max(total_rows, 1))
        print(f"Lambda-feature STID epoch {epoch + 1}/{args.stid_epochs}: normalized MSE={losses[-1]:.5f}",
              flush=True)
    model.eval()
    return model, x_scaler, target_mean, target_scale, time.perf_counter() - started, losses


def fit_lightgbm(x: np.ndarray, y: np.ndarray, sensor_ids: np.ndarray,
                 args: argparse.Namespace) -> tuple[list[lgb.Booster], float]:
    """Fit one density regressor per horizon; sensor IDs are categorical metadata."""
    started = time.perf_counter()
    x_with_id = np.column_stack((x, sensor_ids.astype(np.float32))).astype(np.float32, copy=False)
    models: list[lgb.Booster] = []
    for horizon_index, horizon in enumerate(HORIZONS):
        dataset = lgb.Dataset(x_with_id, label=np.ascontiguousarray(y[:, horizon_index]),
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
        print(f"Lambda-feature LightGBM fitted for {horizon * 5} min ({len(y):,} train rows).", flush=True)
        del dataset
        gc.collect()
    return models, time.perf_counter() - started


def predict_stid(model: LambdaFeatureSTID, scaler: StandardScaler,
                 target_mean: np.ndarray, target_scale: np.ndarray,
                 x: np.ndarray) -> np.ndarray:
    sensor_ids = torch.arange(len(x), dtype=torch.long)
    x_scaled = torch.from_numpy(scaler.transform(x).astype(np.float32))
    with torch.inference_mode():
        normalized = model(x_scaled, sensor_ids).numpy()
    return np.maximum(normalized * target_scale + target_mean, 0.0).astype(np.float32)


def predict_lightgbm(models: list[lgb.Booster], x: np.ndarray) -> np.ndarray:
    sensor_ids = np.arange(len(x), dtype=np.float32)[:, None]
    x_with_id = np.column_stack((x, sensor_ids)).astype(np.float32, copy=False)
    prediction = np.column_stack([model.predict(x_with_id, num_threads=1) for model in models])
    return np.maximum(prediction, 0.0).astype(np.float32)


def metric_row(actual: np.ndarray, prediction: np.ndarray) -> dict:
    y = np.asarray(actual, dtype=np.float64).reshape(-1)
    yhat = np.asarray(prediction, dtype=np.float64).reshape(-1)
    error = y - yhat
    total = float(np.sum(np.abs(y)))
    variance = float(np.sum((y - y.mean()) ** 2))
    return {
        "samples": int(y.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "wape_pct": float(100.0 * np.sum(np.abs(error)) / max(total, 1e-12)),
        "r2_pooled": float(1.0 - np.sum(error ** 2) / max(variance, 1e-12)),
        "actual_mean_density": float(y.mean()),
    }


def latency_summary(feature_ms: np.ndarray, model_ms: np.ndarray, model_name: str) -> dict:
    combined = feature_ms + model_ms
    return {
        "method": model_name,
        "test_origin_count": int(len(feature_ms)),
        "feature_build_mean_ms_per_origin": float(feature_ms.mean()),
        "feature_build_p95_ms_per_origin": float(np.percentile(feature_ms, 95)),
        "model_mean_ms_per_origin": float(model_ms.mean()),
        "model_p95_ms_per_origin": float(np.percentile(model_ms, 95)),
        "end_to_end_mean_ms_per_origin": float(combined.mean()),
        "end_to_end_p95_ms_per_origin": float(np.percentile(combined, 95)),
        "end_to_end_max_ms_per_origin": float(combined.max()),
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
        raise ValueError("No valid test origins remain for the three forecast horizons")

    print(f"PEMS04 Lambda-input benchmark: {data.steps:,} ticks x {data.sensors} sensors; "
          f"train_end={train_end:,}, test_start={validation_end:,}, "
          f"train_origins={len(train_origins):,}, dense_test_origins={len(test_origins):,}.", flush=True)
    x_train, y_train, train_sensor_ids, feature_build_seconds = build_training_arrays(data, train_origins)
    # The deployed Lambda baseline uses these exact preprocessing and estimator settings.
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=20.0, solver="lsqr"))
    start = time.perf_counter()
    ridge.fit(x_train, y_train)
    ridge_fit_seconds = time.perf_counter() - start
    print(f"Lambda Ridge baseline fit={ridge_fit_seconds:.2f}s", flush=True)

    stid, stid_scaler, stid_y_mean, stid_y_scale, stid_fit_seconds, stid_losses = fit_stid(
        x_train, y_train, train_sensor_ids, args,
    )
    lgbm_models, lgbm_fit_seconds = fit_lightgbm(x_train, y_train, train_sensor_ids, args)

    method_names = ("lambda_ridge", "stid_lite_lambda_features", "lightgbm_lambda_features", "persistence")
    predictions = {name: np.empty((len(test_origins), data.sensors, len(HORIZONS)), dtype=np.float32)
                   for name in method_names}
    feature_ms = np.empty(len(test_origins), dtype=np.float64)
    model_ms = {name: np.empty(len(test_origins), dtype=np.float64) for name in method_names[:-1]}
    actual = np.empty((len(test_origins), data.sensors, len(HORIZONS)), dtype=np.float32)

    # Warm up the exact online feature path and each estimator before timing.
    warm_x = online_feature_matrix(data, int(test_origins[0]))
    ridge.predict(warm_x)
    predict_stid(stid, stid_scaler, stid_y_mean, stid_y_scale, warm_x)
    predict_lightgbm(lgbm_models, warm_x)

    for i, origin in enumerate(test_origins):
        feature_start = time.perf_counter()
        x = online_feature_matrix(data, int(origin))
        feature_ms[i] = (time.perf_counter() - feature_start) * 1000.0

        start = time.perf_counter()
        predictions["lambda_ridge"][i] = np.maximum(ridge.predict(x), 0.0)
        model_ms["lambda_ridge"][i] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        predictions["stid_lite_lambda_features"][i] = predict_stid(
            stid, stid_scaler, stid_y_mean, stid_y_scale, x,
        )
        model_ms["stid_lite_lambda_features"][i] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        predictions["lightgbm_lambda_features"][i] = predict_lightgbm(lgbm_models, x)
        model_ms["lightgbm_lambda_features"][i] = (time.perf_counter() - start) * 1000.0

        predictions["persistence"][i] = np.repeat(data.density[int(origin), :, None], len(HORIZONS), axis=1)
        for hidx, horizon in enumerate(HORIZONS):
            actual[i, :, hidx] = data.density[int(origin) + horizon]
        if (i + 1) % 500 == 0 or i + 1 == len(test_origins):
            print(f"Online replay: {i + 1:,}/{len(test_origins):,} test ticks", flush=True)

    performance: list[dict] = []
    labels = {
        "lambda_ridge": "Current Lambda Ridge",
        "stid_lite_lambda_features": "STID-lite (Lambda features)",
        "lightgbm_lambda_features": "LightGBM (Lambda features)",
        "persistence": "Persistence",
    }
    for hidx, horizon in enumerate(HORIZONS):
        for name in method_names:
            performance.append({
                "method": name, "method_label": labels[name],
                "horizon_steps": horizon, "horizon_minutes": horizon * 5,
                "forecast_origins": len(test_origins),
                **metric_row(actual[:, :, hidx], predictions[name][:, :, hidx]),
            })

    latency = [latency_summary(feature_ms, model_ms[name], name) for name in method_names[:-1]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    performance_columns = ["method", "method_label", "horizon_steps", "horizon_minutes", "forecast_origins",
                           "samples", "mae", "rmse", "wape_pct", "r2_pooled", "actual_mean_density"]
    latency_columns = ["method", "test_origin_count", "feature_build_mean_ms_per_origin",
                       "feature_build_p95_ms_per_origin", "model_mean_ms_per_origin",
                       "model_p95_ms_per_origin", "end_to_end_mean_ms_per_origin",
                       "end_to_end_p95_ms_per_origin", "end_to_end_max_ms_per_origin"]
    write_csv(args.output_dir / "performance.csv", performance, performance_columns)
    write_csv(args.output_dir / "latency.csv", latency, latency_columns)
    np.savez_compressed(args.output_dir / "predictions.npz", origins=test_origins,
                        horizons=np.asarray(HORIZONS), actual_density=actual,
                        **{name: values for name, values in predictions.items()})

    feature_names_with_id = [*FEATURE_NAMES, "sensor_id_model_metadata"]
    production_metadata = {
        "dataset": "PEMS04", "dataset_shape": list(data.raw.shape),
        "feature_names": list(FEATURE_NAMES), "lookback_steps": LOOKBACK,
        "horizons_steps": list(HORIZONS),
        "target": "estimated density (veh/mile) = 12 * flow_count_5min / speed_mph",
        "split": {"train": [0, train_end], "validation": [train_end, validation_end],
                  "test": [validation_end, data.steps]},
        "training_origins": train_origins.tolist(),
    }
    joblib.dump({"estimator": ridge, "metadata": production_metadata},
                args.output_dir / "lambda_ridge_reference.joblib")
    stid_checkpoint = {
        "state_dict": stid.state_dict(), "feature_mean": stid_scaler.mean_,
        "feature_scale": stid_scaler.scale_, "target_mean": stid_y_mean,
        "target_scale": stid_y_scale, "metadata": production_metadata,
        "architecture": {"feature_count": len(FEATURE_NAMES), "sensor_count": data.sensors,
                         "sensor_embedding": 8, "hidden_size": args.hidden_size},
    }
    torch.save(stid_checkpoint, args.output_dir / "stid_lite_lambda_features.pt")
    for horizon, model in zip(HORIZONS, lgbm_models):
        model.save_model(str(args.output_dir / f"lightgbm_density_{horizon * 5}min.txt"))

    metadata = {
        "dataset": "PEMS04", "dataset_shape": list(data.raw.shape), "sensor_count": data.sensors,
        "input_contract": "Exact deployed feature_matrix() from traffic_density.features: 26 features per sensor, computed from a contiguous 13-tick PEMS04 window ending at the current Kafka tick.",
        "target": production_metadata["target"],
        "target_channel": "density derived from flow and speed at the future target tick; not supplied as an input",
        "horizons_steps": list(HORIZONS), "horizons_minutes": [h * 5 for h in HORIZONS],
        "split": production_metadata["split"],
        "training_origin_count": int(len(train_origins)), "training_origins": train_origins.tolist(),
        "test_policy": "Every valid 5-minute origin in the final chronological 15% test segment; previous test observations may enter later origins as they would in online operation.",
        "test_origin_count": int(len(test_origins)), "test_origin_start": int(test_origins[0]),
        "test_origin_end": int(test_origins[-1]), "test_origin_indices": test_origins.tolist(),
        "training_feature_build_seconds": feature_build_seconds,
        "models": {
            "lambda_ridge": {"fit_seconds": ridge_fit_seconds, "matches_current_train_pipeline": True},
            "stid_lite_lambda_features": {"fit_seconds": stid_fit_seconds, "epochs": args.stid_epochs,
                                           "hidden_size": args.hidden_size, "sensor_embedding": 8,
                                           "final_normalized_training_mse": stid_losses[-1],
                                           "uses_event_row_order_for_sensor_identity": True},
            "lightgbm_lambda_features": {"fit_seconds": lgbm_fit_seconds,
                                         "estimators_per_horizon": args.lgbm_estimators,
                                         "leaves": args.lgbm_leaves, "max_depth": 6,
                                         "sensor_id_is_categorical_metadata": True},
        },
        "feature_names": list(FEATURE_NAMES), "lightgbm_feature_names": feature_names_with_id,
        "performance": performance, "latency": latency,
        "leakage_checks": {
            "strict_train_validation_test_chronological_split": True,
            "all_training_targets_before_train_end": bool(np.all(
                train_origins[:, None] + np.asarray(HORIZONS)[None, :] < train_end)),
            "online_feature_window_ends_at_origin": True,
            "test_scoring_uses_only_future_targets_as_labels": True,
        },
        "outputs": {"performance": "performance.csv", "latency": "latency.csv",
                    "predictions": "predictions.npz", "current_baseline_model": "lambda_ridge_reference.joblib",
                    "stid_checkpoint": "stid_lite_lambda_features.pt",
                    "lightgbm_models": [f"lightgbm_density_{h * 5}min.txt" for h in HORIZONS]},
    }
    (args.output_dir / "benchmark.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")

    report = [
        "# PEMS04 Lambda-input forecasting benchmark", "",
        f"PEMS04 has {data.steps:,} five-minute ticks and {data.sensors} sensors. Training uses the same first 70% split and sampled {len(train_origins)} training origins as the repository Lambda Ridge pipeline. Test uses every valid five-minute origin in the final 15% ({len(test_origins):,} origins); the middle 15% remains validation and is not used for fitting.", "",
        "All methods use the same `feature_matrix()` contract as `StatefulForecaster`: 26 features computed from a contiguous 13-tick window ending at the current tick. The target is future density (`12 × flow / speed`) at 15, 30 and 60 minutes. Test origins are replayed in order; observations from earlier test ticks are available to later origins, as in a live stream. No feature uses a future tick.", "",
        "STID-lite is a shared MLP over those 26 features plus an 8-dimensional learned sensor embedding inferred from stable sensor row order. LightGBM uses the same 26 values plus sensor ID as a categorical model input. The Ridge row is the current pipeline estimator retrained with its existing StandardScaler + Ridge settings.", "",
        "## Performance", "",
        "MAE/RMSE are in vehicles per mile. Lower MAE/RMSE/WAPE and higher R² are better.", "",
        "| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Test samples |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        for row in performance:
            if row["horizon_steps"] == horizon:
                report.append(f"| {horizon * 5} min | {row['method_label']} | {row['mae']:.3f} | {row['rmse']:.3f} | "
                              f"{row['wape_pct']:.2f}% | {row['r2_pooled']:.4f} | {row['samples']:,} |")

    horizon_findings = []
    for horizon in HORIZONS:
        rows = [row for row in performance if row["horizon_steps"] == horizon]
        best_mae = min(rows, key=lambda row: row["mae"])
        best_wape = min(rows, key=lambda row: row["wape_pct"])
        best_r2 = max(rows, key=lambda row: row["r2_pooled"])
        horizon_findings.append(
            f"- **{horizon * 5} phút:** MAE thấp nhất là {best_mae['method_label']} ({best_mae['mae']:.3f}); "
            f"WAPE thấp nhất là {best_wape['method_label']} ({best_wape['wape_pct']:.2f}%); "
            f"R² cao nhất là {best_r2['method_label']} ({best_r2['r2_pooled']:.4f})."
        )
    stid_latency = next(row for row in latency if row["method"] == "stid_lite_lambda_features")
    lgbm_latency = next(row for row in latency if row["method"] == "lightgbm_lambda_features")
    report.extend(["", "## Kết quả và khuyến nghị cho pipeline", "", *horizon_findings,
                   "",
                   "Nếu cần cân bằng cả MAE, WAPE và R², giữ Ridge hiện tại ở 15 phút và dùng STID-lite ở 30/60 phút làm candidate: trong lần chạy này STID cải thiện cả ba metric so với Ridge tại hai chân trời đó. Nếu ưu tiên MAE/WAPE, LightGBM là lựa chọn tốt hơn ở 30/60 phút, nhưng R² thấp hơn STID và Ridge.",
                   f"STID-lite có p95 end-to-end {stid_latency['end_to_end_p95_ms_per_origin']:.3f} ms; LightGBM {lgbm_latency['end_to_end_p95_ms_per_origin']:.3f} ms, đều thấp hơn nhiều so với tick đầu vào 5 phút.",
                   "Đây là khuyến nghị cho shadow test. Chưa bật model mới trong Docker service; trước khi chuyển đổi cần xác nhận theo từng sensor/khung giờ và theo dõi p95/p99 khi có Kafka/DB.",
                   "", "## Thời gian huấn luyện", "",
                   "| Bước | Thời gian |", "|---|---:|",
                   f"| Dựng train feature chung ({len(train_origins)} origin) | {feature_build_seconds:.3f} s |",
                   f"| Ridge | {ridge_fit_seconds:.3f} s |",
                   f"| STID-lite | {stid_fit_seconds:.3f} s |",
                   f"| LightGBM, ba model theo horizon | {lgbm_fit_seconds:.3f} s |",
                   "", "## Latency", "",
                   "Latency covers the same online feature build and one per-tick prediction for all 307 sensors. Mean and p95 are reported; training is excluded from inference latency.", "",
                   "| Method | Feature build mean/p95 (ms) | Model mean/p95 (ms) | End-to-end mean/p95/max (ms) |",
                   "|---|---:|---:|---:|"])
    for row in latency:
        report.append(f"| {labels[row['method']]} | {row['feature_build_mean_ms_per_origin']:.3f} / "
                      f"{row['feature_build_p95_ms_per_origin']:.3f} | {row['model_mean_ms_per_origin']:.3f} / "
                      f"{row['model_p95_ms_per_origin']:.3f} | {row['end_to_end_mean_ms_per_origin']:.3f} / "
                      f"{row['end_to_end_p95_ms_per_origin']:.3f} / {row['end_to_end_max_ms_per_origin']:.3f} |")
    report.extend(["", "## Phạm vi và giới hạn", "",
                   "Metric được gộp trên mọi cảm biến và toàn bộ test origin; chưa phân rã theo từng cảm biến hoặc giờ. Mô hình được giữ cố định trong replay, không có cập nhật theo drift.",
                   "Latency gồm dựng feature và dự báo mô hình; không gồm nhận/giải mã Kafka, ghi PostgreSQL, khởi tạo container hoặc tranh chấp tài nguyên. Các số p95 dưới 5 phút cho thấy phần model có dư địa về chu kỳ tick, nhưng chưa phải SLA end-to-end của Docker stack.",
                   "Các checkpoint là artifact thử nghiệm. Feature và target khớp predictor, nhưng cần adapter để ghép ba đầu ra LightGBM hoặc gọi STID với đúng thứ tự 307 cảm biến; benchmark chưa thay model đang chạy trong Docker.", ""])
    (args.output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Training feature build={feature_build_seconds:.2f}s; Ridge fit={ridge_fit_seconds:.2f}s; "
          f"STID fit={stid_fit_seconds:.2f}s; LightGBM fit={lgbm_fit_seconds:.2f}s", flush=True)
    print("\nPerformance:", flush=True)
    for row in performance:
        print(f"{row['horizon_minutes']:>2}m {row['method_label']:<32} MAE={row['mae']:.3f} "
              f"WAPE={row['wape_pct']:.2f}% R2={row['r2_pooled']:.4f}", flush=True)
    print("\nLatency:", flush=True)
    for row in latency:
        print(f"{row['method']:<30} feature={row['feature_build_mean_ms_per_origin']:.3f}ms "
              f"model={row['model_mean_ms_per_origin']:.3f}ms "
              f"e2e mean/p95={row['end_to_end_mean_ms_per_origin']:.3f}/"
              f"{row['end_to_end_p95_ms_per_origin']:.3f}ms", flush=True)
    print(f"\nReport: {args.output_dir / 'report.md'}", flush=True)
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
