"""Compare traffic forecasting after separate and combined data corruptions."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.data import build_neighbor_index
from traffic_density.pipeline import train_pipeline

CHANNELS = ("flow", "occupancy", "speed")


def contaminate(source: np.ndarray, scenario: str, seed: int = 42) -> tuple[np.ndarray, int]:
    """Apply one reproducible corruption scenario to a copy of the source."""
    rng = np.random.default_rng(seed)
    x = source.copy()
    n, sensors, channels = x.shape
    changed = 0

    def set_mask(mask: np.ndarray, values: np.ndarray | float) -> None:
        nonlocal changed
        x[mask] = values
        changed += int(mask.sum())

    if scenario in ("missing", "combined"):
        mask = rng.random(x.shape) < (0.01 if scenario == "missing" else 0.005)
        set_mask(mask, np.nan)
    if scenario in ("outage", "combined"):
        count = 5 if scenario == "outage" else 2
        for sensor in rng.choice(sensors, count, replace=False):
            start = int(rng.integers(100, n - 120))
            length = int(rng.integers(30, 61))
            x[start:start + length, sensor, :] = np.nan
            changed += length * channels
    if scenario in ("spikes", "combined"):
        count = 600 if scenario == "spikes" else 250
        for _ in range(count):
            t, s, c = int(rng.integers(12, n - 12)), int(rng.integers(sensors)), int(rng.integers(channels))
            scale = (180.0, 0.08, 22.0)[c]
            x[t, s, c] += rng.choice((-1, 1)) * scale
        changed += count
    if scenario in ("noise", "combined"):
        strength = 0.05 if scenario == "noise" else 0.025
        for c in range(channels):
            x[:, :, c] += rng.normal(0, float(np.std(source[:, :, c])) * strength, (n, sensors))
        changed += n * sensors * channels
    if scenario in ("stuck", "combined"):
        count = 5 if scenario == "stuck" else 2
        for sensor in rng.choice(sensors, count, replace=False):
            start = int(rng.integers(100, n - 120))
            length = 60
            x[start:start + length, sensor, :] = x[start, sensor, :]
            changed += length * channels
    if scenario in ("drift", "combined"):
        count = 5 if scenario == "drift" else 2
        for sensor in rng.choice(sensors, count, replace=False):
            start = int(rng.integers(200, n - 1000))
            length = 720
            ramp = np.linspace(0, 1, length, dtype=np.float32)[:, None]
            scale = np.array([120, 0.05, 12], dtype=np.float32)[None, :]
            x[start:start + length, sensor, :] += ramp * scale
            changed += length * channels
    if scenario not in {"none", "missing", "outage", "spikes", "noise", "stuck", "drift", "combined"}:
        raise ValueError(f"Unknown scenario: {scenario}")
    return x, changed


def clean(raw: np.ndarray, neighbors: np.ndarray) -> tuple[np.ndarray, dict]:
    """Causal temporal and graph cleaning using observations through t only."""
    source = np.asarray(raw, dtype=np.float32)
    cleaned = np.empty_like(source)
    repaired = np.zeros(source.shape, dtype=bool)
    lookback, smooth_window = 12, 5
    floors = (45.0, 0.025, 5.0)
    startup = (0.0, 0.0, 1.0)  # fallback only if a channel starts with invalid readings
    spatial_spikes = np.zeros(source.shape, dtype=bool)
    spatial_imputations = np.zeros(source.shape, dtype=bool)
    stuck_repairs = np.zeros(source.shape, dtype=bool)

    def valid_value(value: float, channel: int) -> bool:
        if not np.isfinite(value):
            return False
        if channel == 0:
            return value >= 0
        if channel == 1:
            return 0 <= value <= 1
        return 0 < value <= 100

    def neighbor_delta(t: int, sensor: int, channel: int) -> float | None:
        """Robust same-tick neighbor change, based only on t and t-1 readings."""
        if t == 0:
            return None
        adjacent = np.unique(neighbors[sensor])
        adjacent = adjacent[adjacent != sensor]
        deltas = [float(source[t, other, channel] - source[t - 1, other, channel])
                  for other in adjacent
                  if valid_value(float(source[t - 1, other, channel]), channel)
                  and valid_value(float(source[t, other, channel]), channel)]
        return float(np.median(deltas)) if len(deltas) >= 3 else None

    for sensor in range(source.shape[1]):
        for channel in range(source.shape[2]):
            values = source[:, sensor, channel]
            output = cleaned[:, sensor, channel]
            last_raw = None
            repeated = 0
            run_start = 0
            for t, value in enumerate(values):
                value = float(value)
                invalid = not np.isfinite(value)
                if channel == 0:
                    invalid |= value < 0
                elif channel == 1:
                    invalid |= value < 0 or value > 1
                else:
                    invalid |= value <= 0 or value > 100

                if last_raw is not None and value == last_raw:
                    repeated += 1
                else:
                    repeated = 1
                    run_start = t
                last_raw = value

                history_start = max(0, t - lookback)
                history = output[history_start:t]
                if len(history):
                    local_median = float(np.median(history))
                    mad = float(np.median(np.abs(history - local_median)))
                else:
                    local_median = startup[channel]
                    mad = 0.0

                # Use local graph motion for gaps when enough synchronized neighbors
                # are present; otherwise carry forward the last clean observation.
                if invalid:
                    repaired[t, sensor, channel] = True
                    value = float(output[t - 1]) if t else startup[channel]
                    change = neighbor_delta(t, sensor, channel)
                    if t > 0 and change is not None:
                        value += change
                        spatial_imputations[t, sensor, channel] = True
                elif repeated >= 24:
                    # Once a flatline is observable, rebuild the current point from
                    # the last clean value before the run plus graph changes so far.
                    anchor_t = run_start - 1
                    anchor = float(output[anchor_t]) if anchor_t >= 0 else startup[channel]
                    changes = [neighbor_delta(step, sensor, channel)
                               for step in range(max(1, run_start), t + 1)]
                    observed_changes = [change for change in changes if change is not None]
                    repaired[t, sensor, channel] = True
                    stuck_repairs[t, sensor, channel] = True
                    if observed_changes:
                        value = anchor + float(sum(observed_changes))
                    else:
                        value = local_median
                elif len(history) >= 5 and abs(value - local_median) > max(
                    7.0 * 1.4826 * mad, floors[channel]
                ):
                    # Check whether the jump is isolated among graph neighbors.
                    own_previous = float(output[t - 1]) if t else startup[channel]
                    own_delta = value - own_previous
                    expected_change = neighbor_delta(t, sensor, channel)
                    if expected_change is not None:
                        if abs(own_delta - expected_change) > floors[channel]:
                            repaired[t, sensor, channel] = True
                            spatial_spikes[t, sensor, channel] = True
                            value = own_previous + expected_change
                        else:
                            repaired[t, sensor, channel] = True
                            value = local_median
                    else:
                        # Sparse graphs fall back to causal temporal Hampel repair.
                        repaired[t, sensor, channel] = True
                        value = local_median
                # Trailing median: current and earlier values only, never centered.
                trailing = np.append(history[-(smooth_window - 1):], value)
                output[t] = np.median(trailing)

    return cleaned, {
        "repaired_by_channel": dict(zip(CHANNELS, repaired.sum(axis=(0, 1)).astype(int).tolist())),
        "repaired_total": int(repaired.sum()),
        "spatial_spikes": int(spatial_spikes.sum()),
        "spatial_imputations": int(spatial_imputations.sum()),
        "stuck_repairs": int(stuck_repairs.sum()),
        "causal": True,
        "missing_strategy": "past value plus median neighbor change; forward fill fallback",
        "smoothing": "trailing median, 5 samples",
    }


def print_scenario(name: str, result: dict) -> None:
    print(f"\n=== {name.upper()} ===", flush=True)
    print(f"Injected changes: {result['contamination_assignments']:,} | "
          f"Cleaned points: {result['repaired_total']:,} "
          f"(flow {result['repaired_by_channel']['flow']:,}, "
          f"occupancy {result['repaired_by_channel']['occupancy']:,}, "
          f"speed {result['repaired_by_channel']['speed']:,}) | "
          f"Spatial imputations: {result['spatial_imputations']:,} | "
          f"Stuck repairs: {result['stuck_repairs']:,} | "
          f"Spatial spikes: {result['spatial_spikes']:,}", flush=True)
    print("Cleaning: causal (past-only); forward fill + trailing median/Hampel", flush=True)
    print(f"{'Horizon':<10}{'MAE':>12}{'RMSE':>12}{'Baseline MAE':>16}{'Gain':>10}", flush=True)
    for horizon, values in result["test"].items():
        gain = values["mae_improvement_pct"]
        gain_text = f"{gain:+.2f}%" if gain is not None else "n/a"
        print(f"{horizon:<10}{values['mae_veh_per_mile']:>12.4f}"
              f"{values['rmse_veh_per_mile']:>12.4f}"
              f"{values['persistence_mae']:>16.4f}{gain_text:>10}", flush=True)


def print_summary(report: dict) -> None:
    print("\n=== TEST MAE COMPARISON (veh/mile) ===", flush=True)
    print(f"{'Scenario':<12}{'15 min':>12}{'30 min':>12}{'60 min':>12}{'Cleaned':>12}", flush=True)
    for name, result in report.items():
        if name.startswith("_"):
            continue
        mae = result["test"]
        print(f"{name:<12}{mae['15min']['mae_veh_per_mile']:>12.4f}"
              f"{mae['30min']['mae_veh_per_mile']:>12.4f}"
              f"{mae['60min']['mae_veh_per_mile']:>12.4f}"
              f"{result['repaired_total']:>12,}", flush=True)


def main() -> None:
    source_path = ROOT / "data/raw/pems04.npz"
    distance = ROOT / "data/raw/distance.csv"
    out = ROOT / "data/processed/noise_experiments"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(source_path, allow_pickle=False) as archive:
        pristine = np.asarray(archive["data"], dtype=np.float32)
    neighbors = build_neighbor_index(ROOT / "data/raw/distance.csv", pristine.shape[1])
    scenarios = ("none", "missing", "outage", "spikes", "noise", "stuck", "drift", "combined")
    report: dict[str, object] = {
        "_metadata": {
        "cleaning_mode": "causal; each timestep uses current and past values only",
        "seed": 42,
        "train_ticks": 500,
        "eval_ticks": 200,
        },
    }
    for scenario in scenarios:
        print(f"Running {scenario}: contaminate -> clean -> train", flush=True)
        dirty, changed = contaminate(pristine, scenario)
        cleaned, clean_stats = clean(dirty, neighbors)
        scenario_dir = out / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        dirty_path, clean_path = scenario_dir / "dirty.npz", scenario_dir / "cleaned.npz"
        np.savez_compressed(dirty_path, data=dirty)
        np.savez_compressed(clean_path, data=cleaned)
        metrics = train_pipeline(clean_path, distance, scenario_dir / "artifacts",
                                 train_ticks=500, eval_ticks=200, seed=42)
        report[scenario] = {
            "contamination_assignments": changed,
            **clean_stats,
            "validation": metrics["validation"]["metrics"],
            "test": metrics["test"]["metrics"],
        }
        print_scenario(scenario, report[scenario])
    report_path = out / "summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary(report)
    print(f"\nFull JSON report: {report_path}")

if __name__ == "__main__":
    main()
