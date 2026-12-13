"""Compare causal cleaning strategies against the known pristine PEMS04 slice.

Run with: python scripts/evaluate_cleaners.py --ticks 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dirty_clean_demo import CHANNELS, clean, contaminate  # noqa: E402
from traffic_density.data import build_neighbor_index  # noqa: E402


def run_method(name: str, dirty: np.ndarray, neighbors: np.ndarray) -> tuple[np.ndarray, dict]:
    if name == "no_cleaning":
        return dirty.copy(), {}
    if name == "current_median5":
        return clean(dirty)
    if name == "causal_hampel_no_smoothing":
        return clean(dirty, smoothing="none")
    if name == "short_forward_fill":
        return clean(dirty, fill_method="forward_fill", smoothing="none", max_forward_gap=2)
    if name == "previous_day_same_sensor":
        return clean(dirty, fill_method="previous_day", smoothing="none")
    if name == "graph_neighbor":
        return clean(dirty, fill_method="graph_neighbor", neighbors=neighbors, smoothing="none")
    if name == "graph_plus_previous_day":
        return clean(dirty, fill_method="graph_seasonal", neighbors=neighbors, smoothing="none")
    if name == "graph_residual_cusum":
        return clean(dirty, fill_method="graph_cusum", neighbors=neighbors, smoothing="none")
    if name == "causal_ewma_alpha_025":
        return clean(dirty, smoothing="ewma", ewma_alpha=0.25)
    raise ValueError(name)


def score_output(cleaned: np.ndarray, source: np.ndarray, dirty: np.ndarray,
                 channel_scales: np.ndarray) -> dict:
    changed = dirty != source
    if not changed.any():
        changed = np.ones_like(changed)  # clean-data case measures distortion
    untouched = (dirty == source) & np.isfinite(dirty)

    repair_mae = {}
    repair_nmae = []
    channel_coverage = {}
    untouched_mae = {}
    untouched_nmae = []
    changed_counts = {}
    unresolved = 0
    evaluated = 0
    for channel, label in enumerate(CHANNELS):
        mask = changed[:, :, channel]
        finite = np.isfinite(cleaned[:, :, channel])
        valid_mask = mask & finite
        count = int(mask.sum())
        resolved = int(valid_mask.sum())
        changed_counts[label] = count
        channel_coverage[label] = (resolved / count) if count else None
        evaluated += count
        unresolved += count - resolved
        if resolved:
            error = np.abs(cleaned[:, :, channel][valid_mask] - source[:, :, channel][valid_mask])
            mae = float(error.mean())
            repair_mae[label] = mae
            repair_nmae.append(mae / float(channel_scales[channel]))
        else:
            repair_mae[label] = None

        clear_mask = untouched[:, :, channel]
        clear_finite = clear_mask & finite
        if clear_finite.any():
            error = np.abs(cleaned[:, :, channel][clear_finite] - source[:, :, channel][clear_finite])
            mae = float(error.mean())
            untouched_mae[label] = mae
            untouched_nmae.append(mae / float(channel_scales[channel]))
        else:
            untouched_mae[label] = None

    repair_norm = float(np.mean(repair_nmae)) if repair_nmae else 0.0
    untouched_norm = float(np.mean(untouched_nmae)) if untouched_nmae else 0.0
    unresolved_rate = unresolved / evaluated if evaluated else 0.0
    # Equal channel weighting after normalization. Unresolved cells cost 5
    # channel standard deviations; untouched-data distortion has a 0.5 weight.
    score = repair_norm + 0.5 * untouched_norm + 5.0 * unresolved_rate
    return {
        "score": score,
        "repair_nmae": repair_norm,
        "untouched_nmae": untouched_norm if untouched_nmae else None,
        "unresolved_rate": unresolved_rate,
        "repair_mae_by_channel": repair_mae,
        "untouched_mae_by_channel": untouched_mae,
        "coverage_by_channel": channel_coverage,
        "changed_cells_by_channel": changed_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=2000,
                        help="Number of initial ticks to evaluate (must exceed 1200 for drift scenario)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/processed/noise_experiments/cleaner_method_evaluation.json")
    args = parser.parse_args()
    if args.ticks <= 1200:
        parser.error("--ticks must be greater than 1200 for the drift injection")

    data_path = ROOT / "data/raw/pems04.npz"
    distance_path = ROOT / "data/raw/distance.csv"
    with np.load(data_path, allow_pickle=False) as archive:
        source = np.asarray(archive["data"][:args.ticks], dtype=np.float32)
    if source.shape[0] < args.ticks:
        print(f"Requested {args.ticks} ticks; dataset contains {source.shape[0]}, using available ticks.")
    neighbors = build_neighbor_index(distance_path, source.shape[1])
    channel_scales = np.std(source, axis=(0, 1)).astype(np.float64)
    channel_scales[channel_scales == 0] = 1.0

    methods = (
        "no_cleaning",
        "current_median5",
        "causal_hampel_no_smoothing",
        "short_forward_fill",
        "previous_day_same_sensor",
        "graph_neighbor",
        "graph_plus_previous_day",
        "graph_residual_cusum",
        "causal_ewma_alpha_025",
    )
    scenarios = ("none", "missing", "outage", "spikes", "noise", "stuck", "drift", "combined")
    report = {
        "dataset": {"ticks": int(source.shape[0]), "sensors": int(source.shape[1]),
                    "channels": list(CHANNELS), "seed": args.seed},
        "scoring": {
            "repair_nmae": "mean of per-channel MAE normalized by pristine channel standard deviation",
            "score": "repair_nmae + 0.5 * untouched_nmae + 5 * unresolved_rate",
            "note": "For none, all cells are scored as untouched-data preservation; for injected scenarios, changed cells are repair targets.",
        },
        "scenarios": {},
    }

    print(f"Benchmark: {source.shape[0]} ticks x {source.shape[1]} sensors; seed={args.seed}")
    print(f"{'Scenario':<10} {'Best method':<30} {'Score':>9} {'Repair NMAE':>12} {'Untouched NMAE':>16} {'Unresolved':>12}")
    for scenario in scenarios:
        dirty, assignments = contaminate(source, scenario, seed=args.seed)
        results = {}
        for method in methods:
            output, details = run_method(method, dirty, neighbors)
            metrics = score_output(output, source, dirty, channel_scales)
            metrics["cleaner_stats"] = details
            results[method] = metrics
        winner = min(methods, key=lambda method: results[method]["score"])
        ranked = sorted(methods, key=lambda method: results[method]["score"])
        report["scenarios"][scenario] = {
            "contamination_assignments": int(assignments),
            "distinct_changed_cells": int(np.count_nonzero(dirty != source)),
            "winner": winner,
            "ranking": ranked,
            "methods": results,
        }
        best = results[winner]
        untouched = best["untouched_nmae"]
        untouched_text = "—" if untouched is None else f"{untouched:.4f}"
        print(f"{scenario:<10} {winner:<30} {best['score']:>9.4f} {best['repair_nmae']:>12.4f} "
              f"{untouched_text:>16} {best['unresolved_rate']:>11.2%}")

    # Prefix invariance verifies the evaluated cleaners do not let changed
    # future readings affect already emitted values.
    probe, _ = contaminate(source, "combined", seed=args.seed)
    cut = min(800, source.shape[0] // 2)
    future_variant = probe.copy()
    future_variant[cut:, :, 0] = np.maximum(0, future_variant[cut:, :, 0] * 1.7 + 123)
    future_variant[cut:, :, 1] = np.clip(future_variant[cut:, :, 1] + 0.2, 0, 1)
    future_variant[cut:, :, 2] = np.clip(future_variant[cut:, :, 2] * 0.6 + 15, 0.1, 100)
    causality = {}
    for method in methods:
        first, _ = run_method(method, probe[:cut], neighbors)
        second, _ = run_method(method, future_variant, neighbors)
        delta = np.abs(first - second[:cut])
        causality[method] = float(np.nanmax(delta)) if np.isfinite(delta).any() else 0.0
    report["causality_prefix_max_abs_delta"] = causality

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Causality max prefix delta: {max(causality.values()):.8g}")
    print(f"Full per-method metrics: {args.output}")


if __name__ == "__main__":
    main()
