"""Score the Option 4 bundle on the chronological PEMS04 holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic_density.data import estimate_density, load_pems04
from traffic_density.deploy.hybrid import HybridDensity
from traffic_density.features import feature_matrix
from traffic_density.option4.contracts import HORIZONS, METRICS
from traffic_density.stid import STIDLite, _predict_origin, _valid_origins, target_calendar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "graph", "model", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load_pems04(args.data, args.graph)
    model = HybridDensity(args.model)
    if model.horizons != HORIZONS:
        raise ValueError("Option 4 requires a v2 serving bundle")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    network = STIDLite(len(meta["feature_names"]), data.sensors, meta["target_mean"], meta["target_scale"])
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()
    start, end = meta["split"]["test"]
    origins = _valid_origins(start, end)
    offsets = np.array(HORIZONS)
    latencies = []
    groups = np.array([row["mapping_evidence"] != "forced_provisional_assignment"
                       for row in model.metadata["sensor_mapping"]])
    partitions = [("all", np.ones(data.sensors, dtype=bool)), ("candidate", groups), ("provisional", ~groups)]
    accumulators = {key: np.zeros((7, len(HORIZONS), len(METRICS)), dtype=np.float64) for key, _ in partitions}
    first = int(origins[0])
    calendar = torch.from_numpy(target_calendar(data.steps))
    with torch.inference_mode():
        raw, _ = _predict_origin(network, torch.tensor(meta["feature_mean"]), torch.tensor(meta["feature_scale"]),
                                 data, first, calendar)
    parity = model.predict_metrics(feature_matrix(data, first), first)[..., :3]
    if not np.allclose(parity, raw, rtol=2e-4, atol=2e-4):
        raise ValueError("NumPy raw head disagrees with the PyTorch checkpoint")
    for origin in origins:
        before = perf_counter()
        predictions = model.predict_metrics(feature_matrix(data, int(origin)), int(origin))
        latencies.append((perf_counter() - before) * 1000)
        actuals = data.raw[origin + offsets].transpose(1, 0, 2)
        truth = np.concatenate((actuals, estimate_density(actuals[..., 0], actuals[..., 2])[..., None]), axis=2)
        current = np.column_stack((data.raw[origin], data.density[origin]))[:, None, :]
        for key, mask in partitions:
            expected, predicted = truth[mask].astype(np.float64), predictions[mask]
            errors = expected - predicted
            naive = expected - current[mask]
            acc = accumulators[key]
            acc[0] += len(expected)
            acc[1] += np.abs(errors).sum(axis=0)
            acc[2] += (errors ** 2).sum(axis=0)
            acc[3] += np.abs(expected).sum(axis=0)
            acc[4] += expected.sum(axis=0)
            acc[5] += (expected ** 2).sum(axis=0)
            acc[6] += np.abs(naive).sum(axis=0)
    scores = []
    for key, _ in partitions:
        for i, offset in enumerate(HORIZONS):
            for j, metric in enumerate(METRICS):
                count, absolute, square, denominator, sums, squares, naive = map(float, accumulators[key][:, i, j])
                variance = squares - sums * sums / count if count else 0
                scores.append({"group": key, "metric": metric, "minutes": offset * 5, "n": int(count),
                               "mae": absolute / count if count else None,
                               "rmse": (square / count) ** 0.5 if count else None,
                               "wape": absolute / denominator if denominator else None,
                               "r2": 1.0 - square / variance if variance > 1e-10 else None,
                               "persistence_mae": naive / count if count else None})
    result = {"dataset": "PEMS04 D04 subset", "test_origins": len(origins), "split": meta["split"],
              "coverage": 1.0, "p50_ms": float(np.percentile(latencies, 50)),
              "p95_ms": float(np.percentile(latencies, 95)), "scores": scores}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
