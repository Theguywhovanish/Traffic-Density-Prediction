"""Compare checkpoint-derived density with a fresh Ridge fit on matching origins."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.data import estimate_density, load_pems04
from traffic_density.features import FEATURE_NAMES, HORIZONS
from traffic_density.pipeline import chronological_boundaries, metric_report, train_pipeline
from traffic_density.stid import STIDLite, _predict_origin, _valid_origins, target_calendar


def main():
    folder = ROOT / "artifacts/stid_lite"
    checkpoint = torch.load(folder / "stid_lite.pt", map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    torch.set_num_threads(meta["threads"])
    raw, graph = ROOT / "data/raw/pems04.npz", ROOT / "data/raw/distance.csv"
    data = load_pems04(raw, graph)
    train_end, val_end = chronological_boundaries(data.steps)
    if (list(data.raw.shape) != meta["dataset_shape"] or list(FEATURE_NAMES) != meta["feature_names"]
            or meta["split"]["train"] != [0, train_end] or meta["split"]["test"] != [val_end, data.steps]):
        raise ValueError("Checkpoint incompatible with input data or feature contract")
    model = STIDLite(len(FEATURE_NAMES), data.sensors, meta["target_mean"], meta["target_scale"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    calendar = torch.from_numpy(target_calendar(data.steps))
    mean, scale = torch.tensor(meta["feature_mean"]), torch.tensor(meta["feature_scale"])
    origins = _valid_origins(val_end, data.steps)
    predicted = []
    speeds = []
    horizons = np.asarray(HORIZONS)
    for step in origins:
        p, _ = _predict_origin(model, mean, scale, data, int(step), calendar)
        selected = p[:, horizons - 1]
        speeds.append(selected[:, :, 2].copy())
        predicted.append(estimate_density(selected[:, :, 0], selected[:, :, 2]))
    density = np.vstack(predicted)
    if not np.isfinite(density).all():
        raise ValueError("Invalid forecast density")
    truth = data.density[origins[:, None] + horizons].transpose(0, 2, 1).reshape(density.shape)
    scores = metric_report(truth, density, data.density[origins].ravel())
    # Diagnose sensitivity to division by small speeds without clipping forecasts.
    speed = np.vstack(speeds)
    min_train_speed = float(data.raw[:train_end, :, 2].min())
    diagnostics = {}
    for col, h in enumerate(horizons):
        low = speed[:, col] < min_train_speed
        sq = np.square(density[:, col].astype(np.float64) - truth[:, col])
        diagnostics[f"{h * 5}min"] = {
            "min_predicted_mph": float(speed[:, col].min()),
            "below_training_min_count": int(low.sum()),
            "below_training_min_squared_error_share": float(sq[low].sum() / max(sq.sum(), 1e-12)),
        }
    # Both training routines sample with the same RNG, boundaries and 12-step maximum.
    ridge = train_pipeline(raw, graph, folder / "ridge_reference",
                           train_ticks=meta["train_origins_used"], eval_ticks=0, seed=meta["seed"])
    if ridge["test"]["origin_ticks"] != len(origins):
        raise ValueError("Test origins do not match")
    for h, row in scores.items():
        if row["persistence_mae"] != ridge["test"]["metrics"][h]["persistence_mae"]:
            raise ValueError("Persistence scores do not match")
    results = {"target": ridge["metadata"]["target"], "test_origins": len(origins),
               "train_origins": meta["train_origins_used"], "seed": meta["seed"],
               "stid_derived": scores, "ridge": ridge["test"]["metrics"],
               "training_min_mph": min_train_speed, "speed_diagnostics": diagnostics}
    report = json.dumps(results, indent=2, allow_nan=False)
    (folder / "density_comparison.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
