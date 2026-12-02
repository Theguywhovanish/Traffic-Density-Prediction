"""Compare traffic forecasting after separate and combined data corruptions."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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


def _interpolate_bad(series: np.ndarray, bad: np.ndarray) -> None:
    good = ~bad
    if not good.any():
        raise ValueError("Cannot clean a series with no valid observations")
    indices = np.arange(len(series))
    series[bad] = np.interp(indices[bad], indices[good], series[good])


def clean(raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Repair invalid values, local spikes, and flatline sensors; smooth mild noise."""
    x = np.asarray(raw, dtype=np.float32).copy()
    invalid = ~np.isfinite(x)
    invalid[:, :, 0] |= x[:, :, 0] < 0
    invalid[:, :, 1] |= (x[:, :, 1] < 0) | (x[:, :, 1] > 1)
    invalid[:, :, 2] |= (x[:, :, 2] <= 0) | (x[:, :, 2] > 100)
    repaired = invalid.copy()

    # Local Hampel-style detector: compare each sample with the median/MAD nearby.
    # Also smooth with a 5-point median, which reduces the injected measurement noise.
    half_window = 6
    for s in range(x.shape[1]):
        for c in range(x.shape[2]):
            series = x[:, s, c]
            bad = invalid[:, s, c]
            valid_values = series[~bad]
            fill = float(np.median(valid_values)) if len(valid_values) else 0.0
            work = np.where(bad, fill, series)
            n = len(work)
            padded_work = np.pad(work, (half_window, half_window), mode="edge")
            windows = sliding_window_view(padded_work, 2 * half_window + 1)
            medians = np.median(windows, axis=1)
            mads = np.median(np.abs(windows - medians[:, None]), axis=1)
            floor = (45.0, 0.025, 5.0)[c]
            threshold = np.maximum(7.0 * 1.4826 * mads, floor)
            repaired[:, s, c] |= (~bad) & (np.abs(work - medians) > threshold)

            # Interpolate missing/outlier points first.
            _interpolate_bad(series, repaired[:, s, c])

            # Replace long exact flatlines (stuck detector) with interpolation from
            # surrounding samples. The original values are retained elsewhere.
            flat = np.zeros(n, dtype=bool)
            run_start = 0
            for t in range(1, n + 1):
                if t == n or series[t] != series[run_start]:
                    if t - run_start >= 24:
                        flat[run_start:t] = True
                    run_start = t
            if flat.any():
                repaired[:, s, c] |= flat
                _interpolate_bad(series, flat)

            # Five-sample median reduces mild random noise without requiring SciPy.
            padded = np.pad(series, (2, 2), mode="edge")
            series[:] = np.median(np.stack([padded[i:i + n] for i in range(5)]), axis=0)

    return x, {
        "repaired_by_channel": dict(zip(CHANNELS, repaired.sum(axis=(0, 1)).astype(int).tolist())),
        "repaired_total": int(repaired.sum()),
    }


def print_scenario(name: str, result: dict) -> None:
    print(f"\n=== {name.upper()} ===", flush=True)
    print(f"Injected changes: {result['contamination_assignments']:,} | "
          f"Cleaned points: {result['repaired_total']:,} "
          f"(flow {result['repaired_by_channel']['flow']:,}, "
          f"occupancy {result['repaired_by_channel']['occupancy']:,}, "
          f"speed {result['repaired_by_channel']['speed']:,})", flush=True)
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
    scenarios = ("none", "missing", "outage", "spikes", "noise", "stuck", "drift", "combined")
    report: dict[str, object] = {}
    for scenario in scenarios:
        print(f"Running {scenario}: contaminate -> clean -> train", flush=True)
        dirty, changed = contaminate(pristine, scenario)
        cleaned, clean_stats = clean(dirty)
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
