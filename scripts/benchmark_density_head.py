"""Fit a separate density head on frozen STID-lite features at 15/30/60 min."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.data import estimate_density, load_pems04
from traffic_density.features import FEATURE_NAMES, HORIZONS
from traffic_density.pipeline import chronological_boundaries, metric_report
from traffic_density.stid import STIDLite, _features_for_origins, _valid_origins, target_calendar


def batches(data, model, meta, origins, horizons=HORIZONS):
    calendar = torch.from_numpy(target_calendar(data.steps))
    mu, std = torch.tensor(meta["feature_mean"]), torch.tensor(meta["feature_scale"])
    offsets = torch.tensor(horizons)
    for start in range(0, len(origins), 16):
        steps = origins[start:start + 16]
        with torch.no_grad():
            features = (torch.from_numpy(_features_for_origins(data, steps)) - mu) / std
            x = features.flatten(0, 1).repeat_interleave(len(offsets), dim=0)
            ids = torch.arange(data.sensors).repeat(len(steps)).repeat_interleave(len(offsets))
            h = offsets.repeat(len(steps) * data.sensors)
            t = torch.from_numpy(steps).long().repeat_interleave(data.sensors * len(offsets))
            hidden = model.encode(x, ids, h - 1, calendar[t + h])
            truth = torch.from_numpy(data.density)[t + h, ids]
        yield hidden, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/raw/distance.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/stid_lite")
    parser.add_argument('--all-horizons', action='store_true')
    args = parser.parse_args()
    horizons = tuple(range(1, 13)) if args.all_horizons else HORIZONS
    folder = args.output_dir
    base = folder / "stid_lite.pt"
    ckpt = torch.load(base, weights_only=True, map_location="cpu")
    meta = ckpt["metadata"]
    torch.set_num_threads(meta["threads"])
    torch.manual_seed(meta["seed"])
    data = load_pems04(args.data, args.graph)
    a, b = chronological_boundaries(data.steps)
    if meta["split"] != {"train": [0, a], "validation": [a, b], "test": [b, data.steps]} or (
            list(FEATURE_NAMES) != meta["feature_names"] or list(data.raw.shape) != meta["dataset_shape"]):
        raise ValueError("Incompatible checkpoint")
    model = STIDLite(len(FEATURE_NAMES), data.sensors, meta["target_mean"], meta["target_scale"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().requires_grad_(False)
    rng = np.random.default_rng(meta["seed"])
    train = np.sort(rng.choice(_valid_origins(0, a), meta["train_origins_used"], replace=False))
    val = _valid_origins(a, b)
    val = val[np.linspace(0, len(val)-1, meta["validation_origins_for_early_stopping"], dtype=int)]
    test = _valid_origins(b, data.steps)
    scale = float(data.density[:a].std(dtype=np.float64))
    head = nn.Sequential(nn.Linear(model.network[-1].in_features, 64), nn.ReLU(),
                         nn.Linear(64, 1), nn.Softplus())
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    validation = list(batches(data, model, meta, val, horizons))
    history, best, state = [], float("inf"), None
    for epoch in range(1, 13):
        head.train()
        shuffled = rng.permutation(train)
        for hidden, truth in batches(data, model, meta, shuffled, horizons):
            for x, y in zip(hidden.split(8192), truth.split(8192)):
                loss = nn.functional.smooth_l1_loss(head(x).flatten(), y / scale, beta=0.25)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        head.eval()
        with torch.no_grad():
            errors = torch.cat([head(v).flatten() * scale - w for v, w in validation])
            score = errors.square().mean().sqrt().item()
        print(f"epoch {epoch} validation RMSE {score:.4f}", flush=True)
        history.append(score)
        if score < best:
            best, best_epoch = score, epoch
            state = {key: value.clone() for key, value in head.state_dict().items()}
    del validation
    head.load_state_dict(state)
    info = {"base_sha256": hashlib.sha256(base.read_bytes()).hexdigest(), "scale": scale,
            "dataset_shape": list(data.raw.shape), "feature_names": list(FEATURE_NAMES),
            "split": {"train": [0, a], "validation": [a, b], "test": [b, data.steps]},
            "seed": meta["seed"], "horizons_steps": list(horizons), "best_epoch": best_epoch,
            "validation_rmse": history, "train_origins": len(train), "test_origins": len(test)}
    outputs = {k: [] for k in ("direct", "ratio", "ratio_train_speed_floor")}
    floor = float(data.raw[:a, :, 2].min())
    with torch.no_grad():
        for hidden, _ in batches(data, model, meta, test, horizons):
            raw = model.decode(hidden).numpy()
            outputs["direct"].append(head(hidden).flatten().numpy() * scale)
            outputs["ratio"].append(estimate_density(raw[:, 0], raw[:, 2]))
            outputs["ratio_train_speed_floor"].append(estimate_density(raw[:, 0], np.maximum(raw[:, 2], floor)))
    truth = data.density[test[:, None] + np.array(horizons)].transpose(0, 2, 1).reshape(-1, len(horizons))
    results = {name: metric_report(truth, np.concatenate(arrays).reshape(truth.shape), data.density[test].ravel(), horizons=horizons)
               for name, arrays in outputs.items()}
    report = json.dumps({"metadata": info, "speed_floor_mph": floor, "scores": results}, indent=2, allow_nan=False)
    torch.save({"metadata": info, "state_dict": state}, folder / "density_head.pt")
    (folder / "density_head.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
