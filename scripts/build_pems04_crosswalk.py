"""Match PEMS04 tensor nodes to LargeST D4 station IDs by aligned flow series.

This reads a large HDF5 slice and is intentionally a separate command. It
does not use sensor row order or geographic nearest-neighbor guesses. Only
high-confidence, unique top matches are written as coordinate candidates.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
START_NS = 1514764800000000000  # 2018-01-01 00:00:00 UTC
STEP_NS = 300_000_000_000


def match(data_path: Path, sensors_zip: Path, hdf_path: Path, output_dir: Path,
          min_correlation: float, min_margin: float) -> dict:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("h5py is required; install `requirements-map.txt` in an isolated environment") from exc

    with np.load(data_path, allow_pickle=False) as archive:
        if "data" not in archive.files:
            raise ValueError(f"Expected NPZ key 'data', found {archive.files}")
        pems = np.asarray(archive["data"], dtype=np.float32)
    if pems.ndim != 3 or pems.shape[1:] != (307, 3):
        raise ValueError(f"Expected PEMS04 [time,307,3], got {pems.shape}")
    if not np.isfinite(pems[:, :, 0]).all():
        raise ValueError("PEMS04 flow has missing/non-finite values; clean data before ID matching")

    with zipfile.ZipFile(sensors_zip) as archive:
        with archive.open("metadata.csv") as raw:
            metadata = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8")))
    metadata_by_id = {int(row["id"]): row for row in metadata}
    if len(metadata_by_id) != len(metadata):
        raise ValueError("LargeST metadata contains duplicate station IDs")

    with h5py.File(hdf_path, "r") as hdf:
        if "readings" not in hdf or not {"axis0", "axis1", "block0_values"}.issubset(hdf["readings"]):
            raise ValueError("Expected pandas HDF5 group readings with axis0/axis1/block0_values")
        readings = hdf["readings"]
        station_ids = np.asarray(readings["axis0"][:], dtype=np.int64)
        times = np.asarray(readings["axis1"][:pems.shape[0]], dtype=np.int64)
        expected = START_NS + np.arange(pems.shape[0], dtype=np.int64) * STEP_NS
        if not np.array_equal(times, expected):
            raise ValueError("LargeST timestamps do not align exactly to PEMS04 Jan-Feb 2018 five-minute ticks")
        candidates = [ix for ix, station in enumerate(station_ids)
                      if int(station) in metadata_by_id and metadata_by_id[int(station)]["district"] == "4"]
        if not candidates:
            raise ValueError("No District 4 station IDs are shared by HDF axis and sensors.zip")
        candidate_ids = station_ids[candidates]
        # HDF5 fancy indices must be increasing; candidates preserve axis order.
        large_flow = np.asarray(readings["block0_values"][:pems.shape[0], candidates], dtype=np.float32)

    complete = np.isfinite(large_flow).all(axis=0)
    incomplete_candidate_count = int((~complete).sum())
    candidate_ids = candidate_ids[complete]
    large_flow = large_flow[:, complete]
    if len(candidate_ids) < 307:
        raise ValueError(f"Only {len(candidate_ids)} D4 candidates have complete overlapping series; cannot match 307 nodes")
    left = pems[:, :, 0].astype(np.float64)
    right = large_flow.astype(np.float64)
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)
    left_norm = np.linalg.norm(left, axis=0)
    right_norm = np.linalg.norm(right, axis=0)
    if np.any(left_norm == 0) or np.any(right_norm == 0):
        raise ValueError("Constant flow series prevent a reliable correlation match")
    correlations = (left.T @ right) / left_norm[:, None] / right_norm[None, :]

    best_ix = np.argmax(correlations, axis=1)
    best_corr = correlations[np.arange(307), best_ix]
    second_corr = np.partition(correlations, -2, axis=1)[:, -2]
    winner_counts = np.bincount(best_ix, minlength=len(candidate_ids))
    rows = []
    mapped = []
    for sensor_id in range(307):
        ci = int(best_ix[sensor_id])
        station_id = int(candidate_ids[ci])
        row = metadata_by_id[station_id]
        margin = float(best_corr[sensor_id] - second_corr[sensor_id])
        unique = winner_counts[ci] == 1
        accepted = (best_corr[sensor_id] >= min_correlation and margin >= min_margin and unique)
        status = "matched_candidate" if accepted else "ambiguous_or_low_confidence"
        entry = {"sensor_id": sensor_id, "best_station_id": station_id,
                 "latitude": float(row["lat"]), "longitude": float(row["lng"]),
                 "district": int(row["district"]), "best_correlation": float(best_corr[sensor_id]),
                 "runner_up_correlation": float(second_corr[sensor_id]), "margin": margin,
                 "winner_is_unique": bool(unique), "status": status}
        rows.append(entry)
        if accepted:
            mapped.append(entry)

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["sensor_id", "best_station_id", "latitude", "longitude", "district",
               "best_correlation", "runner_up_correlation", "margin", "winner_is_unique", "status"]
    with (output_dir / "pems04_large_st_match_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    geo_columns = ["sensor_id", "station_id", "latitude", "longitude", "match_correlation", "runner_up_correlation", "margin"]
    with (output_dir / "sensor_coordinates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=geo_columns)
        writer.writeheader()
        for row in mapped:
            writer.writerow({"sensor_id": row["sensor_id"], "station_id": row["best_station_id"],
                             "latitude": row["latitude"], "longitude": row["longitude"],
                             "match_correlation": row["best_correlation"],
                             "runner_up_correlation": row["runner_up_correlation"], "margin": row["margin"]})
    report = {"method": "aligned 2018 flow-series Pearson correlation; not row order or nearest coordinate",
              "pems04_shape": list(pems.shape), "large_st_d4_candidate_count": len(candidates),
              "large_st_candidates_excluded_for_missing_values": incomplete_candidate_count,
              "complete_series_candidate_count": len(candidate_ids),
              "min_correlation": min_correlation, "min_margin": min_margin,
              "mapped_unique_candidates": len(mapped), "unmatched_or_ambiguous": 307 - len(mapped),
              "note": "Automated matches are candidates; inspect confidence and validate before operational use."}
    (output_dir / "crosswalk_match_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--sensors-zip", type=Path, default=ROOT / "data/geo/large_st/sensors.zip")
    parser.add_argument("--hdf", type=Path, default=ROOT / "data/geo/large_st/2018/data.h5")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/geo")
    parser.add_argument("--min-correlation", type=float, default=0.995)
    parser.add_argument("--min-margin", type=float, default=0.005)
    args = parser.parse_args()
    report = match(args.data, args.sensors_zip, args.hdf, args.output_dir,
                   args.min_correlation, args.min_margin)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
