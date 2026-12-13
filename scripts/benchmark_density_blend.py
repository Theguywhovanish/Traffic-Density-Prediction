"""Calibrate the density blend on validation, then score it on the test period."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark_density_head import batches
from traffic_density.data import estimate_density, load_pems04
from traffic_density.density_blend import combine, select_rule
from traffic_density.features import FEATURE_NAMES, HORIZONS
from traffic_density.pipeline import chronological_boundaries, metric_report
from traffic_density.stid import STIDLite, _valid_origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/raw/distance.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/stid_lite")
    args = parser.parse_args()
    folder = args.output_dir
    base = folder / "stid_lite.pt"
    extra = folder / "density_head.pt"
    ckpt = torch.load(base, weights_only=True, map_location="cpu")
    direct = torch.load(extra, weights_only=True, map_location="cpu")
    meta, details = ckpt["metadata"], direct["metadata"]
    horizons = tuple(details["horizons_steps"])
    if (hashlib.sha256(base.read_bytes()).hexdigest() != details["base_sha256"]
            or horizons not in (HORIZONS, tuple(range(1, 13)))):
        raise ValueError("Density head and STID checkpoint do not match")
    data = load_pems04(args.data, args.graph)
    a, b = chronological_boundaries(data.steps)
    if (meta["split"] != {"train": [0, a], "validation": [a, b], "test": [b, data.steps]}
            or list(FEATURE_NAMES) != meta["feature_names"] or list(data.raw.shape) != meta["dataset_shape"]):
        raise ValueError("Incompatible training split or feature contract")
    torch.set_num_threads(meta["threads"])
    model = STIDLite(len(FEATURE_NAMES), data.sensors, meta["target_mean"], meta["target_scale"])
    model.load_state_dict(ckpt["state_dict"])
    head = nn.Sequential(nn.Linear(model.network[-1].in_features, 64), nn.ReLU(), nn.Linear(64, 1), nn.Softplus())
    head.load_state_dict(direct["state_dict"])
    model.eval()
    head.eval()
    floor = float(data.raw[:a, :, 2].min())
    report = {"base_sha256": details["base_sha256"], "density_head_sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
              "floor_mph": floor, "horizons_steps": list(horizons)}
    for name, origins in (("validation", _valid_origins(a, b)), ("test", _valid_origins(b, data.steps))):
        blocks = []
        with torch.inference_mode():
            for hidden, labels in batches(data, model, meta, origins, horizons):
                raw = model.decode(hidden).numpy()
                speed = raw[:, 2]
                ratio = estimate_density(raw[:, 0], np.maximum(speed, floor))
                pred = head(hidden).flatten().numpy() * details["scale"]
                blocks.append(np.stack([ratio, pred, speed, labels.numpy()]))
        ratio, pred, speed, truth = np.concatenate(blocks, axis=1).reshape(4, -1, len(horizons))
        if name == "validation":
            report["rules"] = [select_rule(*column) for column in zip(ratio.T, pred.T, speed.T, truth.T)]
            print(report["rules"], flush=True)
        blended = np.column_stack([combine(ratio[:, i], pred[:, i], speed[:, i], rule)
                                   for i, rule in enumerate(report["rules"])])
        predictions = {"floored_ratio": ratio, "direct": pred, "blend": blended}
        report[name] = {"origins": len(origins), "metrics": {
            key: metric_report(truth, value, data.density[origins].ravel(), horizons=horizons) for key, value in predictions.items()}}
        print(name, report[name]["metrics"]["blend"], flush=True)
    (folder / "density_blend.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
