"""Export the paired STID checkpoints into a NumPy-only serving bundle."""
import argparse
import csv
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
from traffic_density.option4.contracts import mapping_digest
from traffic_density.pems_ingest import load_sensor_mapping


def read_sensor_mapping(path: Path | None, sensors: int) -> list[dict]:
    if path is None:
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"model_sensor_id", "source_sensor_id", "station_id", "mapping_evidence"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Mapping CSV requires columns {sorted(required)}")
        rows = list(reader)
    result = [{"model_sensor_id": int(row["model_sensor_id"]),
               "source_sensor_id": int(row["source_sensor_id"]),
               "station_id": int(row["station_id"]),
               "mapping_evidence": row["mapping_evidence"]}
              for row in rows]
    if (len(result) != sensors
            or [row["model_sensor_id"] for row in result] != list(range(sensors))
            or len({row["source_sensor_id"] for row in result}) != sensors
            or len({row["station_id"] for row in result}) != sensors):
        raise ValueError(f"Mapping CSV must contain {sensors} unique, ordered sensor identities")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/stid_lite")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/stid_hybrid.npz")
    parser.add_argument("--mapping", type=Path, default=None)
    parser.add_argument('--graph', type=Path, help='Model graph CSV, required for 12 horizons')
    args = parser.parse_args()
    folder = args.output_dir
    base, head = folder / "stid_lite.pt", folder / "density_head.pt"
    cfg = json.loads((folder / "density_blend.json").read_text(encoding="utf-8"))
    for path, field in ((base, "base_sha256"), (head, "density_head_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg[field]:
            raise ValueError(f"Blend calibration does not match {path.name}")
    model, extra = [torch.load(p, map_location="cpu", weights_only=True) for p in (base, head)]
    m, e = model["metadata"], extra["metadata"]
    sensors = int(m["dataset_shape"][1])
    horizons = tuple(cfg["horizons_steps"])
    full = horizons == tuple(range(1, 13))
    if horizons not in (HORIZONS, tuple(range(1, 13))) or (full and not (args.mapping and args.graph)):
        raise ValueError("12 horizons require the ordered station mapping and model graph")
    if (m["feature_names"] != list(FEATURE_NAMES) or e["base_sha256"] != cfg["base_sha256"]
            or e["horizons_steps"] != list(horizons)
            or m["sensor_order"] != list(range(sensors))
            or int(e["dataset_shape"][1]) != sensors or len(cfg["rules"]) != len(horizons)):
        raise ValueError("Incompatible feature or horizon contract")
    weights = {k: t.numpy() for k, t in model["state_dict"].items()}
    weights.update({"head."+k: t.numpy() for k, t in extra["state_dict"].items()})
    metadata = {k: cfg[k] for k in ("base_sha256","density_head_sha256","horizons_steps","floor_mph","rules")}
    metadata.update(format="stid-hybrid-2" if full else "stid-hybrid-1", density_scale=e["scale"], feature_names=m["feature_names"],
                    dataset_shape=m["dataset_shape"],
                    sensor_mapping=read_sensor_mapping(args.mapping, sensors))
    if full:
        metadata["mapping_hash"] = mapping_digest(load_sensor_mapping(args.mapping, sensors))
        metadata["graph_sha256"] = hashlib.sha256(args.graph.read_bytes()).hexdigest()
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, metadata=json.dumps(metadata), mean=np.float32(m["feature_mean"]),
                        scale=np.float32(m["feature_scale"]), calendar=target_calendar(7*288), **weights)
    print("Exported", target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
