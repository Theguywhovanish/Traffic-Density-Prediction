"""Replay PEMS04 test data online with drift-adaptive graph autoregression.

Run ``benchmark_pems04_ar_forecasting.py`` first. This script reuses that
benchmark's exact sampled origins and Chronos predictions, so Chronos does not
need to be loaded a second time.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import benchmark_pems04_ar_forecasting as base


DEFAULT_OUTPUT = base.DEFAULT_OUTPUT
STEPS_PER_DAY = 24 * 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--distance", type=Path, default=base.DEFAULT_DISTANCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--drift-multiplier", type=float, default=1.20,
                        help="Trigger threshold as a multiple of training baseline WAPE")
    parser.add_argument("--bin-steps", type=int, default=72,
                        help="Steps per drift-monitor bin (72 = six hours)")
    parser.add_argument("--required-bins", type=int, default=2)
    parser.add_argument("--cooldown-steps", type=int, default=288,
                        help="Minimum steps between adaptation attempts (288 = one day)")
    parser.add_argument("--validation-steps", type=int, default=576,
                        help="Past-only candidate validation window (576 = two days)")
    parser.add_argument("--candidate-windows", type=int, nargs="+", default=[2016, 4032],
                        help="Candidate training windows in steps (7d and 14d by default)")
    parser.add_argument("--validation-origins", type=int, default=8)
    parser.add_argument("--anchor-strength", type=float, default=0.10,
                        help="Regularization toward the long-term/current champion")
    parser.add_argument("--adaptation-blend", type=float, default=0.10,
                        help="Accepted candidate weight in the conservative champion update")
    parser.add_argument("--min-improvement-pct", type=float, default=2.0)
    parser.add_argument("--max-horizon-regression-pct", type=float, default=5.0)
    return parser.parse_args()


def blend_models(left: list[dict], right: list[dict], alpha: float) -> list[dict]:
    """Convexly mix two same-topology graph models."""
    mixed = []
    for old, new in zip(left, right):
        if old["parents"] != new["parents"]:
            raise ValueError("Cannot blend graph models with different parents")
        coefficients = (1.0 - alpha) * old["coefficients"] + alpha * new["coefficients"]
        intercept = (1.0 - alpha) * old["intercept"] + alpha * new["intercept"]
        mixed.append({
            "coefficients": coefficients,
            "intercept": float(intercept),
            "parents": old["parents"],
            "feature_count": int(len(coefficients)),
            "coefficient_sum": float(coefficients.sum()),
        })
    return mixed


def score_rollouts(flow: np.ndarray, origins: np.ndarray, models: list[dict],
                   self_lags: int, neighbor_lags: int) -> dict[int, dict]:
    by_horizon = {horizon: {"actual": [], "predicted": []} for horizon in base.HORIZONS}
    for origin in origins:
        rollout = base.predict_graph_ar(
            flow, int(origin), models, self_lags, neighbor_lags, max(base.HORIZONS),
        )
        for horizon in base.HORIZONS:
            by_horizon[horizon]["actual"].append(flow[int(origin) + horizon])
            by_horizon[horizon]["predicted"].append(rollout[horizon - 1])
    return {
        horizon: base.metrics(np.stack(values["actual"]), np.stack(values["predicted"]))
        for horizon, values in by_horizon.items()
    }


def validation_origins(val_start: int, current_tick: int, history_length: int,
                       count: int) -> np.ndarray:
    # Origin is the last observed sample before a validation target.
    first = max(val_start - 1, history_length - 1)
    last = current_tick - max(base.HORIZONS)
    if last < first:
        return np.asarray([], dtype=np.int64)
    return np.unique(np.linspace(first, last, min(count, last - first + 1), dtype=np.int64))


def candidate_metrics(flow: np.ndarray, parents: list[list[int]], current: list[dict],
                      initial: list[dict], val_start: int, current_tick: int,
                      window: int, args: argparse.Namespace,
                      self_lags: int, neighbor_lags: int, max_gain: float) -> dict:
    fit_start = max(0, val_start - window)
    if fit_start >= val_start - max(self_lags, neighbor_lags):
        return {"window_steps": window, "status": "insufficient_training_history"}
    # Keep an 80/20 long-term/champion anchor. The actual update to the champion
    # is separately limited to adaptation_blend after this candidate wins.
    anchor = blend_models(initial, current, 0.80)
    fit_started = time.time()
    candidate, fit_metadata = base.fit_graph_ar(
        flow, parents, val_start, self_lags, neighbor_lags, max_gain,
        fit_start=fit_start, anchor_models=anchor,
        anchor_strength=args.anchor_strength,
    )
    fit_seconds = time.time() - fit_started
    history_length = max(self_lags, neighbor_lags)
    origins = validation_origins(val_start, current_tick, history_length, args.validation_origins)
    if not len(origins):
        return {"window_steps": window, "status": "insufficient_validation_history",
                "fit_seconds": fit_seconds, "fit_metadata": fit_metadata}
    candidate_scores = score_rollouts(flow, origins, candidate, self_lags, neighbor_lags)
    champion_scores = score_rollouts(flow, origins, current, self_lags, neighbor_lags)
    return {
        "window_steps": window,
        "status": "scored",
        "fit_start_index": int(fit_start),
        "fit_end_index_exclusive": int(val_start),
        "validation_start_index": int(val_start),
        "validation_end_index_inclusive": int(current_tick),
        "validation_origins": int(len(origins)),
        "fit_seconds": fit_seconds,
        "fit_metadata": fit_metadata,
        "candidate": candidate,
        "candidate_scores": candidate_scores,
        "champion_scores": champion_scores,
    }


def read_previous_predictions(flow: np.ndarray, output_dir: Path) -> tuple[dict, list[dict], np.ndarray, dict[str, np.ndarray]]:
    metadata_path = output_dir / "benchmark.json"
    prediction_path = output_dir / "forecast_predictions.csv"
    if not metadata_path.is_file() or not prediction_path.is_file():
        raise SystemExit(
            f"Missing {prediction_path}. Run scripts/benchmark_pems04_ar_forecasting.py first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("sensor_count") != flow.shape[1] or metadata.get("time_steps") != flow.shape[0]:
        raise ValueError("Existing benchmark artifacts do not match the selected PEMS04 data")
    origins = np.asarray(metadata["forecast_origin_indices"], dtype=np.int64)
    methods = ("graph_ar_flow_balance", "chronos2_zero_shot", "last_value_persistence")
    predictions = {
        method: np.full((len(origins), flow.shape[1], max(base.HORIZONS)), np.nan, dtype=np.float32)
        for method in methods
    }
    origin_positions = {int(value): i for i, value in enumerate(origins)}
    rows: list[dict] = []
    seen = set()
    with prediction_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"origin_index", "target_index", "sensor_index", "horizon_steps", "actual_flow", *methods}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("The existing prediction CSV is missing required forecast columns")
        for row in reader:
            origin = int(row["origin_index"])
            sensor = int(row["sensor_index"])
            horizon = int(row["horizon_steps"])
            target = int(row["target_index"])
            if origin not in origin_positions or not 0 <= sensor < flow.shape[1] or horizon not in base.HORIZONS:
                raise ValueError(f"Unexpected prediction row: {row}")
            if target != origin + horizon:
                raise ValueError(f"Target index inconsistent with forecast origin: {row}")
            expected = float(flow[target, sensor])
            actual = float(row["actual_flow"])
            if not np.isclose(actual, expected, rtol=1e-6, atol=1e-5):
                raise ValueError(f"Existing benchmark actual does not match PEMS04 at {target}/{sensor}")
            key = (origin, sensor, horizon)
            if key in seen:
                raise ValueError(f"Duplicate prediction row: {key}")
            seen.add(key)
            oi = origin_positions[origin]
            for method in methods:
                predictions[method][oi, sensor, horizon - 1] = float(row[method])
            rows.append(row)
    expected_count = len(origins) * flow.shape[1] * len(base.HORIZONS)
    selected_horizons_finite = all(
        np.isfinite(values[:, :, horizon - 1]).all()
        for values in predictions.values()
        for horizon in base.HORIZONS
    )
    if len(seen) != expected_count or not selected_horizons_finite:
        raise ValueError(f"Expected {expected_count} complete forecast rows, found {len(seen)}")
    return metadata, rows, origins, predictions


def build_rows(flow: np.ndarray, origins: np.ndarray, predictions: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for horizon in base.HORIZONS:
        actual = flow[origins + horizon]
        for method, predicted in predictions.items():
            rows.append({
                "method": method,
                "horizon_steps": horizon,
                "horizon_minutes": horizon * 5,
                "forecast_origins": int(len(origins)),
                **base.metrics(actual, predicted[:, :, horizon - 1]),
            })
    return rows


def write_predictions(path: Path, rows: list[dict], adaptive: dict[tuple[int, int, int], float]) -> None:
    columns = ["origin_index", "target_index", "sensor_index", "horizon_steps", "horizon_minutes",
               "actual_flow", "graph_ar_flow_balance", "graph_ar_flow_balance_drift_adaptive",
               "chronos2_zero_shot", "last_value_persistence"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            key = (int(row["origin_index"]), int(row["sensor_index"]), int(row["horizon_steps"]))
            writer.writerow({**row, "graph_ar_flow_balance_drift_adaptive": adaptive[key]})


def write_events(path: Path, events: list[dict]) -> None:
    fields = ["attempt", "trigger_tick", "trigger_time_from_test_steps", "baseline_wape_pct",
              "recent_bin_wape_pct", "validation_start_tick", "validation_end_tick",
              "candidate_window_steps", "candidate_window_days", "champion_mean_wape_pct",
              "candidate_mean_wape_pct", "mean_improvement_pct", "champion_horizon_wape_pct",
              "candidate_horizon_wape_pct", "accepted", "update_blend", "reason", "fit_seconds"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(events)


def write_report(path: Path, metadata: dict, rows: list[dict], drift: dict) -> None:
    methods = [
        ("chronos2_zero_shot", "Chronos-2 zero-shot"),
        ("graph_ar_flow_balance", "Graph AR (fixed)"),
        ("graph_ar_flow_balance_drift_adaptive", "Graph AR (drift-adaptive)"),
        ("last_value_persistence", "Persistence"),
    ]
    lines = [
        "# PEMS04 forecasting: Chronos-2 and graph AR", "",
        f"Flow forecast over {metadata['sensor_count']} PEMS04 sensors, with a chronological "
        f"{metadata['train_ratio']:.0%}/{1 - metadata['train_ratio']:.0%} split "
        f"({metadata['train_end']:,} train ticks, {metadata['test_steps']:,} test ticks).", "",
        f"All four methods are evaluated on the same {metadata['forecast_origins']} sampled test origins, "
        f"covering {metadata['sensor_count']} sensors at 15, 30, and 60 minutes. "
        f"That is {metadata['forecast_origins'] * metadata['sensor_count']:,} sensor-origin pairs per horizon.", "",
        "## Methods", "",
        "- **Chronos-2 zero-shot:** pretrained `amazon/chronos-2`; receives a 24-hour observed context and forecasts 12 steps directly.",
        "- **Graph AR (fixed):** one-step nonnegative per-node regression on the node's own and directed parents' recent flow; "
        "trained once on the 70% training split, then recursively forecasts using its own predictions.",
        "- **Graph AR (drift-adaptive):** starts from the same fixed model and replays the test period one step at a time. "
        "It scores the next-step forecast before revealing that reading to the model. Drift is flagged after two consecutive "
        f"{drift['bin_steps'] // 12}-hour WAPE bins exceed {drift['drift_multiplier']:.2f}x the training baseline. "
        f"Candidates use {', '.join(f'{n // STEPS_PER_DAY}-day' for n in drift['candidate_windows'])} past training windows, "
        f"are anchored toward a long-term/current model, and are validated on the latest "
        f"{drift['validation_steps'] // STEPS_PER_DAY}-day observed window. A candidate is accepted only if mean WAPE improves "
        f"at least {drift['min_improvement_pct']:.1f}% and no horizon regresses more than "
        f"{drift['max_horizon_regression_pct']:.1f}%; accepted fits change the champion by only "
        f"{drift['adaptation_blend']:.0%}. A one-day cooldown limits repeated fitting.",
        "- **Persistence:** repeats the last observed flow at the origin.", "",
        "The directed `distance.csv` graph contains sensor adjacency and distance, not lane counts, turn ratios, or complete road link flows. "
        "Graph AR is a data-fitted, graph-constrained model rather than exact physical conservation at junctions.", "",
        "## Results", "",
        "Flow is vehicles per five-minute interval. R² is pooled across sensors and origins at each horizon.", "",
        "| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Samples |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for horizon in base.HORIZONS:
        for method, label in methods:
            row = next(item for item in rows if item["horizon_steps"] == horizon and item["method"] == method)
            lines.append(
                f"| {horizon * 5} min | {label} | {row['mae']:.3f} | {row['rmse']:.3f} | "
                f"{row['wape_pct']:.2f}% | {row['r2_pooled']:.4f} | {row['samples']:,} |"
            )
    lines.extend(["", "## Drift replay", "",
                  f"Training-period one-step baseline WAPE: **{drift['baseline_wape_pct']:.2f}%**. "
                  f"The replay generated {drift['drift_attempts']} drift-triggered adaptation attempts; "
                  f"{drift['accepted_updates']} candidates were accepted and {drift['rejected_updates']} rejected."])
    if drift.get("best_candidate_validation_improvement_pct") is not None:
        lines.append(
            f"The best validated candidate improved mean WAPE by "
            f"{drift['best_candidate_validation_improvement_pct']:.2f}%, below the "
            f"{drift['min_improvement_pct']:.1f}% acceptance threshold; the champion was therefore kept."
        )
    if drift["drift_attempts"]:
        lines.append("Detailed triggers, candidate windows, validation scores, and decisions are in `drift_events.csv`.")
    else:
        lines.append("No trigger met the configured threshold, so the adaptive model remained equal to the fixed model on this test replay.")
    lines.extend(["", "## Online and leakage controls", "",
                  "- Every one-step monitoring prediction is made from data through the preceding tick; the score is recorded before the target is revealed.",
                  "- Drift bins and validation targets use only observations already revealed by the adaptation time.",
                  "- Each candidate's fitting interval ends before its validation interval. After model selection, all multi-step test forecasts roll forward model predictions only.",
                  "- Candidate coefficients are nonnegative and capped by the same 0.98 recursive gain bound; the conservative convex update preserves that cap.",
                  "- Chronos and fixed Graph AR forecasts are reused from the original benchmark; their origins, actual values, and predictions are unchanged.",
                  "- This is a sampled rolling-origin comparison, not an evaluation of every five-minute forecast origin. Chronos is zero-shot; it is not fine-tuned on this split.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.data.is_file() or not args.distance.is_file():
        raise SystemExit("PEMS04 data or distance.csv is missing")
    if args.drift_multiplier <= 0 or args.bin_steps < 1 or args.required_bins < 1:
        raise SystemExit("Drift multiplier, bin-steps, and required-bins must be positive")
    if args.cooldown_steps < 0 or args.validation_steps < max(base.HORIZONS) or args.validation_origins < 1:
        raise SystemExit("Invalid cooldown or validation settings")
    if not 0 < args.adaptation_blend <= 1 or args.anchor_strength < 0:
        raise SystemExit("Adaptation blend must be in (0,1], anchor strength nonnegative")
    if not 0 <= args.min_improvement_pct or not 0 <= args.max_horizon_regression_pct:
        raise SystemExit("Acceptance thresholds must be nonnegative")

    started = time.time()
    flow = base.load_flow(args.data)
    previous_meta, prediction_rows, origins, existing_predictions = read_previous_predictions(flow, args.output_dir)
    train_ratio = float(previous_meta["train_ratio"])
    train_end = int(previous_meta["train_end"])
    if train_end != int(flow.shape[0] * train_ratio):
        raise ValueError("Benchmark split metadata does not match data length and train ratio")
    self_lags = int(previous_meta["graph_ar"]["self_lags"])
    neighbor_lags = int(previous_meta["graph_ar"]["neighbor_lags"])
    max_gain = float(previous_meta["graph_ar"]["max_flow_gain"])
    parents, edges = base.read_directed_parents(args.distance, flow.shape[1])

    # Establish the monitor's baseline from a held-out tail of the training split.
    baseline_window = min(7 * STEPS_PER_DAY, train_end // 3)
    baseline_start = train_end - baseline_window
    initial_models, initial_fit_meta = base.fit_graph_ar(
        flow, parents, baseline_start, self_lags, neighbor_lags, max_gain,
    )
    baseline_origins = np.arange(baseline_start - 1, train_end - 1, dtype=np.int64)
    if not len(baseline_origins):
        raise ValueError("Not enough training history to establish a drift baseline")
    baseline_predictions = np.asarray([
        base.predict_graph_ar(flow, int(origin), initial_models, self_lags, neighbor_lags, 1)[0]
        for origin in baseline_origins
    ])
    baseline_actual = flow[baseline_origins + 1]
    baseline_wape_pct = base.metrics(baseline_actual, baseline_predictions)["wape_pct"]
    champion, initial_meta = base.fit_graph_ar(
        flow, parents, train_end, self_lags, neighbor_lags, max_gain,
    )
    print(
        f"Loaded {len(origins)} existing origins; replaying {flow.shape[0] - train_end:,} test ticks "
        f"over {flow.shape[1]} sensors. Training baseline WAPE={baseline_wape_pct:.2f}%.",
        flush=True,
    )

    adaptive = np.full((len(origins), flow.shape[1], max(base.HORIZONS)), np.nan, dtype=np.float32)
    origin_positions = {int(origin): i for i, origin in enumerate(origins)}
    history_length = max(self_lags, neighbor_lags)

    def save_origin_forecast(origin: int) -> None:
        idx = origin_positions[origin]
        adaptive[idx] = base.predict_graph_ar(
            flow, origin, champion, self_lags, neighbor_lags, max(base.HORIZONS),
        ).T

    if train_end - 1 in origin_positions:
        save_origin_forecast(train_end - 1)

    error_sum = actual_sum = 0.0
    bin_wape: list[float] = []
    current_bin_error = current_bin_actual = 0.0
    consecutive_exceed = 0
    last_attempt_tick = -10**12
    events: list[dict] = []
    drift_attempts = accepted_updates = rejected_updates = 0
    adaptation_fit_seconds = 0.0

    for target_tick in range(train_end, flow.shape[0]):
        origin = target_tick - 1
        one_step = base.predict_graph_ar(
            flow, origin, champion, self_lags, neighbor_lags, 1,
        )[0]
        actual = flow[target_tick]
        abs_error = np.abs(one_step.astype(np.float64) - actual.astype(np.float64))
        error_sum += float(abs_error.sum())
        actual_sum += float(np.abs(actual).sum())
        current_bin_error += float(abs_error.sum())
        current_bin_actual += float(np.abs(actual).sum())

        elapsed = target_tick - train_end + 1
        if elapsed % args.bin_steps == 0:
            current_wape = 100.0 * current_bin_error / max(current_bin_actual, 1e-9)
            bin_wape.append(current_wape)
            current_bin_error = current_bin_actual = 0.0
            consecutive_exceed = consecutive_exceed + 1 if current_wape > baseline_wape_pct * args.drift_multiplier else 0
            can_attempt = target_tick - last_attempt_tick >= args.cooldown_steps
            if consecutive_exceed >= args.required_bins and can_attempt:
                drift_attempts += 1
                attempt = drift_attempts
                last_attempt_tick = target_tick
                recent_bins = bin_wape[-args.required_bins:]
                val_start = max(history_length, target_tick - args.validation_steps + 1)
                candidates = []
                for window in args.candidate_windows:
                    result = candidate_metrics(
                        flow, parents, champion, initial_models, val_start, target_tick,
                        window, args, self_lags, neighbor_lags, max_gain,
                    )
                    adaptation_fit_seconds += result.get("fit_seconds", 0.0)
                    if result.get("status") == "scored":
                        candidates.append(result)
                chosen = None
                chosen_improvement = None
                reason = "No candidate had sufficient past-only training and validation history."
                if candidates:
                    chosen = min(candidates, key=lambda item: np.mean([
                        item["candidate_scores"][h]["wape_pct"] for h in base.HORIZONS
                    ]))
                    candidate_mean = float(np.mean([
                        chosen["candidate_scores"][h]["wape_pct"] for h in base.HORIZONS
                    ]))
                    champion_mean = float(np.mean([
                        chosen["champion_scores"][h]["wape_pct"] for h in base.HORIZONS
                    ]))
                    chosen_improvement = 100.0 * (champion_mean - candidate_mean) / max(champion_mean, 1e-9)
                    horizon_regressions = [
                        100.0 * (chosen["candidate_scores"][h]["wape_pct"] - chosen["champion_scores"][h]["wape_pct"])
                        / max(chosen["champion_scores"][h]["wape_pct"], 1e-9)
                        for h in base.HORIZONS
                    ]
                    passed_regression = max(horizon_regressions) <= args.max_horizon_regression_pct
                    accepted = chosen_improvement >= args.min_improvement_pct and passed_regression
                    reason = ("Accepted: improvement and per-horizon regression limits passed."
                              if accepted else "Rejected: candidate did not pass both validation gates.")
                    if accepted:
                        champion = blend_models(champion, chosen["candidate"], args.adaptation_blend)
                        accepted_updates += 1
                    else:
                        rejected_updates += 1
                else:
                    accepted = False
                    rejected_updates += 1

                if chosen is None:
                    events.append({
                        "attempt": attempt, "trigger_tick": target_tick,
                        "trigger_time_from_test_steps": elapsed,
                        "baseline_wape_pct": baseline_wape_pct,
                        "recent_bin_wape_pct": json.dumps([round(value, 5) for value in recent_bins]),
                        "validation_start_tick": val_start, "validation_end_tick": target_tick,
                        "candidate_window_steps": "", "candidate_window_days": "",
                        "champion_mean_wape_pct": "", "candidate_mean_wape_pct": "",
                        "mean_improvement_pct": "", "champion_horizon_wape_pct": "",
                        "candidate_horizon_wape_pct": "", "accepted": False,
                        "update_blend": 0.0, "reason": reason, "fit_seconds": 0.0,
                    })
                else:
                    cand_h = {str(h * 5): round(chosen["candidate_scores"][h]["wape_pct"], 5)
                              for h in base.HORIZONS}
                    champ_h = {str(h * 5): round(chosen["champion_scores"][h]["wape_pct"], 5)
                               for h in base.HORIZONS}
                    events.append({
                        "attempt": attempt, "trigger_tick": target_tick,
                        "trigger_time_from_test_steps": elapsed,
                        "baseline_wape_pct": round(baseline_wape_pct, 6),
                        "recent_bin_wape_pct": json.dumps([round(value, 5) for value in recent_bins]),
                        "validation_start_tick": chosen["validation_start_index"],
                        "validation_end_tick": chosen["validation_end_index_inclusive"],
                        "candidate_window_steps": chosen["window_steps"],
                        "candidate_window_days": round(chosen["window_steps"] / STEPS_PER_DAY, 2),
                        "champion_mean_wape_pct": round(champion_mean, 6),
                        "candidate_mean_wape_pct": round(candidate_mean, 6),
                        "mean_improvement_pct": round(chosen_improvement, 6),
                        "champion_horizon_wape_pct": json.dumps(champ_h),
                        "candidate_horizon_wape_pct": json.dumps(cand_h),
                        "accepted": accepted,
                        "update_blend": args.adaptation_blend if accepted else 0.0,
                        "reason": reason,
                        "fit_seconds": round(sum(item.get("fit_seconds", 0.0) for item in candidates), 3),
                    })
                print(f"Drift attempt {attempt} at tick {target_tick}: "
                      f"{'accepted' if accepted else 'rejected'}; {reason}", flush=True)
                consecutive_exceed = 0

        if target_tick in origin_positions:
            save_origin_forecast(target_tick)
        if elapsed % (30 * 12) == 0:
            print(f"Online replay: {elapsed:,}/{flow.shape[0] - train_end:,} ticks; "
                  f"prequential WAPE={100 * error_sum / max(actual_sum, 1e-9):.2f}%", flush=True)

    if not np.isfinite(adaptive).all():
        missing_origins = origins[~np.isfinite(adaptive).all(axis=(1, 2))]
        raise ValueError(f"Adaptive forecasts missing at origins: {missing_origins[:10]}")

    all_predictions = {
        **existing_predictions,
        "graph_ar_flow_balance_drift_adaptive": adaptive,
    }
    rows = build_rows(flow, origins, all_predictions)
    adaptive_map: dict[tuple[int, int, int], float] = {}
    for oi, origin in enumerate(origins):
        for horizon in base.HORIZONS:
            for sensor in range(flow.shape[1]):
                adaptive_map[(int(origin), sensor, horizon)] = float(adaptive[oi, sensor, horizon - 1])
    write_predictions(args.output_dir / "forecast_predictions.csv", prediction_rows, adaptive_map)
    write_events(args.output_dir / "drift_events.csv", events)

    drift = {
        "baseline_wape_pct": float(baseline_wape_pct),
        "baseline_window_steps": int(baseline_window),
        "baseline_fit_start_index": 0,
        "baseline_fit_end_index_exclusive": int(baseline_start),
        "baseline_validation_start_index": int(baseline_start),
        "baseline_validation_end_index_inclusive": int(train_end - 1),
        "bin_steps": args.bin_steps,
        "required_bins": args.required_bins,
        "drift_multiplier": args.drift_multiplier,
        "cooldown_steps": args.cooldown_steps,
        "validation_steps": args.validation_steps,
        "candidate_windows": args.candidate_windows,
        "validation_origins": args.validation_origins,
        "anchor_strength": args.anchor_strength,
        "long_term_anchor_weight": 0.20,
        "adaptation_blend": args.adaptation_blend,
        "min_improvement_pct": args.min_improvement_pct,
        "max_horizon_regression_pct": args.max_horizon_regression_pct,
        "drift_attempts": drift_attempts,
        "accepted_updates": accepted_updates,
        "rejected_updates": rejected_updates,
        "best_candidate_validation_improvement_pct": max(
            (float(event["mean_improvement_pct"]) for event in events
             if event["mean_improvement_pct"] not in ("", None)),
            default=None,
        ),
        "prequential_test_wape_pct": 100.0 * error_sum / max(actual_sum, 1e-9),
        "monitor_bins_completed": len(bin_wape),
        "last_partial_bin_steps": (flow.shape[0] - train_end) % args.bin_steps,
        "initial_fit_metadata": initial_meta,
        "baseline_fit_metadata": initial_fit_meta,
        "adaptation_candidate_fit_seconds": round(adaptation_fit_seconds, 2),
        "leakage_checks": {
            "prequential_prediction_before_target_reveal": True,
            "candidate_fit_ends_before_validation_window": True,
            "candidate_validation_targets_observed_by_update_tick": True,
            "forecast_rollout_after_origin_uses_predictions_only": True,
            "chronos_and_fixed_graph_predictions_reused_unchanged": True,
        },
    }
    metadata = previous_meta
    metadata["summary"] = rows
    metadata["drift_adaptive"] = drift
    metadata["elapsed_drift_replay_seconds"] = round(time.time() - started, 2)
    metadata["outputs"].update({"drift_events": "drift_events.csv", "report": "report.md"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8",
    )
    columns = ["method", "horizon_steps", "horizon_minutes", "forecast_origins", "samples",
               "mae", "rmse", "wape_pct", "r2_pooled", "actual_mean"]
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    write_report(args.output_dir / "report.md", metadata, rows, drift)

    print(f"Completed: {drift_attempts} drift attempts, {accepted_updates} accepted, "
          f"{rejected_updates} rejected.", flush=True)
    print(f"Updated summary: {args.output_dir / 'summary.csv'}", flush=True)
    print(f"Updated report: {args.output_dir / 'report.md'}", flush=True)
    print(f"Updated predictions: {args.output_dir / 'forecast_predictions.csv'}", flush=True)
    print(f"Drift events: {args.output_dir / 'drift_events.csv'}", flush=True)
    for row in rows:
        print(f"{row['horizon_minutes']:>2} min | {row['method']:<42} "
              f"MAE={row['mae']:.3f} WAPE={row['wape_pct']:.2f}% R2={row['r2_pooled']:.4f}", flush=True)


if __name__ == "__main__":
    main()
