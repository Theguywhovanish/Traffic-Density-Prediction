"""Validate the local PEMS04 tensor, distance graph, and optional geo crosswalk."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check(data_path: Path, graph_path: Path, coordinates_path: Path | None) -> int:
    errors: list[str] = []
    print(f"PEMS04: {data_path.resolve()}")
    print(f"Graph:   {graph_path.resolve()}")
    if not data_path.is_file():
        print("ERROR: PEMS04 NPZ is missing")
        return 1
    try:
        with np.load(data_path, allow_pickle=False) as archive:
            if "data" not in archive.files:
                raise ValueError(f"expected NPZ key 'data'; found {archive.files}")
            raw = np.asarray(archive["data"], dtype=np.float64)
    except Exception as exc:
        print(f"ERROR: cannot read PEMS04 tensor: {exc}")
        return 1
    print(f"key=data shape={raw.shape} channels=[flow, occupancy, speed]")
    if raw.ndim != 3 or raw.shape[2] != 3:
        print("ERROR: expected shape [time, sensor, 3]")
        return 1
    time_steps, sensors, _ = raw.shape
    if sensors != 307:
        errors.append(f"expected 307 sensors; got {sensors}")
    finite = np.isfinite(raw)
    if not finite.all():
        errors.append(f"found {int((~finite).sum())} NaN/Inf values")
    for index, name in enumerate(("flow", "occupancy", "speed")):
        values = raw[:, :, index]
        valid = values[np.isfinite(values)]
        if valid.size:
            print(f"{name}: min={valid.min():.6g} max={valid.max():.6g}")
    if np.isfinite(raw[:, :, 0]).any() and (raw[:, :, 0][np.isfinite(raw[:, :, 0])] < 0).any():
        errors.append("flow contains negative values")
    occupancy = raw[:, :, 1]
    occ = occupancy[np.isfinite(occupancy)]
    if occ.size and ((occ < 0).any() or (occ > 1).any()):
        errors.append("occupancy is outside [0,1]")
    speed = raw[:, :, 2]
    bad_speed = int((np.isfinite(speed) & (speed <= 0)).sum())
    print(f"speed<=0 (density-invalid)={bad_speed}")
    if bad_speed:
        errors.append(f"speed has {bad_speed} nonpositive values, invalid for density calculation")
    print(f"timestamps: tensor has implicit row order; assuming 5-minute steps from 2018-01-01 (no explicit timestamps to verify)")

    print(f"Graph: {graph_path.resolve()}")
    if not graph_path.is_file():
        errors.append("distance graph is missing")
    else:
        try:
            with graph_path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if not {"from", "to", "cost"}.issubset(reader.fieldnames or []):
                    raise ValueError("required columns are from,to,cost")
                rows = list(reader)
            invalid = []
            for line, row in enumerate(rows, start=2):
                try:
                    source, target = int(row["from"]), int(row["to"])
                    cost = float(row["cost"])
                    if not (0 <= source < sensors and 0 <= target < sensors and np.isfinite(cost)):
                        invalid.append(line)
                except (TypeError, ValueError):
                    invalid.append(line)
            print(f"Graph: {len(rows)} edges, invalid/out-of-range rows={len(invalid)}")
            if invalid:
                errors.append(f"graph has invalid sensor IDs or costs on rows {invalid[:10]}")
            print("Graph meaning: distance.csv is the supplied sensor-neighbor graph, not verified junction/road topology")
        except Exception as exc:
            errors.append(f"cannot read graph: {exc}")

    if coordinates_path is not None:
        print(f"Coordinates: {coordinates_path.resolve()}")
        if not coordinates_path.is_file():
            errors.append("coordinate crosswalk is missing")
        else:
            try:
                with coordinates_path.open(newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    if not {"sensor_id", "latitude", "longitude"}.issubset(reader.fieldnames or []):
                        raise ValueError("required columns are sensor_id,latitude,longitude")
                    rows = list(reader)
                ids = [int(row["sensor_id"]) for row in rows]
                pairs = [(float(row["latitude"]), float(row["longitude"])) for row in rows]
                if len(ids) != len(set(ids)):
                    errors.append("coordinate crosswalk has duplicate sensor IDs")
                if any(sid < 0 or sid >= sensors for sid in ids):
                    errors.append("coordinate crosswalk references sensor IDs outside this tensor")
                if any(not (-90 <= lat <= 90 and -180 <= lon <= 180) for lat, lon in pairs):
                    errors.append("coordinate crosswalk has invalid latitude/longitude")
                print(f"Coordinates: {len(set(ids))} unique IDs mapped")
            except Exception as exc:
                errors.append(f"cannot read coordinate crosswalk: {exc}")
    else:
        print("Coordinates: not supplied; geographic map cannot be populated without a verified sensor-ID crosswalk")

    if errors:
        for message in errors:
            print(f"ERROR: {message}")
        return 1
    print("Input checks passed for the files supplied.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/raw/distance.csv")
    parser.add_argument("--coordinates", type=Path, default=None,
                        help="optional CSV with sensor_id,latitude,longitude")
    args = parser.parse_args()
    return check(args.data, args.graph, args.coordinates)


if __name__ == "__main__":
    sys.exit(main())
