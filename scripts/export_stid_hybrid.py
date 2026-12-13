"""Export the paired STID checkpoints into a NumPy-only serving bundle."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.features import FEATURE_NAMES, HORIZONS
from traffic_density.stid import target_calendar


def main():
    folder = ROOT / "artifacts/stid_lite"
    base, head = folder / "stid_lite.pt", folder / "density_head.pt"
    cfg = json.loads((folder / "density_blend.json").read_text(encoding="utf-8"))
    for path, field in ((base, "base_sha256"), (head, "density_head_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg[field]:
            raise ValueError(f"Blend calibration does not match {path.name}")
    model, extra = [torch.load(p, map_location="cpu", weights_only=True) for p in (base, head)]
    m, e = model["metadata"], extra["metadata"]
    if (m["feature_names"] != list(FEATURE_NAMES) or e["base_sha256"] != cfg["base_sha256"]
            or cfg["horizons_steps"] != list(HORIZONS) or e["horizons_steps"] != list(HORIZONS)
            or m["sensor_order"] != list(range(307)) or len(cfg["rules"]) != len(HORIZONS)):
        raise ValueError("Incompatible feature or horizon contract")
    weights = {k: t.numpy() for k, t in model["state_dict"].items()}
    weights.update({"head."+k: t.numpy() for k, t in extra["state_dict"].items()})
    metadata = {k: cfg[k] for k in ("base_sha256","density_head_sha256","horizons_steps","floor_mph","rules")}
    metadata.update(format="stid-hybrid-1", density_scale=e["scale"], feature_names=m["feature_names"],
                    dataset_shape=m["dataset_shape"])
    target = ROOT / "artifacts/stid_hybrid.npz"
    np.savez_compressed(target, metadata=json.dumps(metadata), mean=np.float32(m["feature_mean"]),
                        scale=np.float32(m["feature_scale"]), calendar=target_calendar(7*288), **weights)
    print("Exported", target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
