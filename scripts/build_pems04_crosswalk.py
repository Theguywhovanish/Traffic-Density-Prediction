"""Match PEMS04 tensor nodes to LargeST D4 station IDs by aligned flow series.

This reads a large HDF5 slice and is intentionally a separate command. It
does not use sensor row order or geographic nearest-neighbor guesses. By
default only high-confidence, unique top matches are written. ``--fill-unmatched``
preserves an existing coordinate crosswalk and assigns its remaining sensors
one-to-one to the highest-correlation unused stations, regardless of score.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
START_NS = 1514764800000000000  # 2018-01-01 00:00:00 UTC
STEP_NS = 300_000_000_000


def _maximum_weight_assignment(weights: np.ndarray) -> list[int]:
    """Return one unique column per row, maximizing total weight (Hungarian)."""
    row_count, column_count = weights.shape
    if row_count > column_count:
        raise ValueError("There are fewer unused station IDs than unmatched sensors")
    if row_count == 0:
        return []

    # Rectangular Hungarian algorithm, minimizing -weight. This avoids adding
    # a SciPy dependency to the optional mapping environment.
    u = [0.0] * (row_count + 1)
    v = [0.0] * (column_count + 1)
    p = [0] * (column_count + 1)
    way = [0] * (column_count + 1)
    for i in range(1, row_count + 1):
        p[0] = i
        j0 = 0
        min_value = [float("inf")] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, column_count + 1):
                if used[j]:
                    continue
                current = -float(weights[i0 - 1, j - 1]) - u[i0] - v[j]
                if current < min_value[j]:
                    min_value[j] = current
                    way[j] = j0
                if min_value[j] < delta:
                    delta = min_value[j]
                    j1 = j
            for j in range(column_count + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    min_value[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * row_count
    for j in range(1, column_count + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    if any(column < 0 for column in assignment):
        raise RuntimeError("Could not assign a unique station ID to every unmatched sensor")
    return assignment


def _atomic_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def match(data_path: Path, sensors_zip: Path, hdf_path: Path, output_dir: Path,
          min_correlation: float, min_margin: float, fill_unmatched: bool = False) -> dict:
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

    geo_columns = ["sensor_id", "station_id", "latitude", "longitude",
                   "match_correlation", "runner_up_correlation", "margin"]
    forced_rows = []
    preserved_geo: dict[int, dict] = {}
    if fill_unmatched:
        existing_path = output_dir / "sensor_coordinates.csv"
        if not existing_path.is_file():
            raise FileNotFoundError(
                f"Cannot preserve existing matches: {existing_path} is missing"
            )
        preserved_sensor_ids = None
        candidate_path = output_dir / "pems04_large_st_match_candidates.csv"
        if candidate_path.is_file():
            with candidate_path.open(newline="", encoding="utf-8") as stream:
                prior_candidates = list(csv.DictReader(stream))
            if any(row.get("mapping_mode") == "preserved_existing" for row in prior_candidates):
                preserved_sensor_ids = {
                    int(row["sensor_id"]) for row in prior_candidates
                    if row.get("mapping_mode") == "preserved_existing"
                }
        with existing_path.open(newline="", encoding="utf-8") as stream:
            for old in csv.DictReader(stream):
                sensor_id = int(old["sensor_id"])
                if preserved_sensor_ids is not None and sensor_id not in preserved_sensor_ids:
                    continue
                if sensor_id in preserved_geo:
                    raise ValueError(f"Existing crosswalk repeats sensor_id {sensor_id}")
                if not 0 <= sensor_id < 307:
                    raise ValueError(f"Existing crosswalk has out-of-range sensor_id {sensor_id}")
                preserved_geo[sensor_id] = old

        fixed_station_by_sensor = {sid: int(row["station_id"]) for sid, row in preserved_geo.items()}
        if len(set(fixed_station_by_sensor.values())) != len(fixed_station_by_sensor):
            raise ValueError("Existing crosswalk repeats a station_id; refusing to preserve an ambiguous map")
        unmatched_sensor_ids = sorted(set(range(307)) - set(fixed_station_by_sensor))
        if len(unmatched_sensor_ids) != 59:
            raise ValueError(
                f"Expected exactly 59 unmatched sensors, found {len(unmatched_sensor_ids)}; "
                "review the existing crosswalk before filling it"
            )

        station_column_by_id = {int(station_id): ix for ix, station_id in enumerate(candidate_ids)}
        missing_fixed_stations = sorted(set(fixed_station_by_sensor.values()) - set(station_column_by_id))
        if missing_fixed_stations:
            raise ValueError(
                "Existing mapped station IDs no longer have complete aligned flow series: "
                f"{missing_fixed_stations[:8]}"
            )
        unavailable_columns = {station_column_by_id[station_id]
                               for station_id in fixed_station_by_sensor.values()}
        available_columns = np.asarray(
            [ix for ix in range(len(candidate_ids)) if ix not in unavailable_columns], dtype=np.int64
        )
        unmatched_array = np.asarray(unmatched_sensor_ids, dtype=np.int64)
        available_weights = correlations[np.ix_(unmatched_array, available_columns)]
        assignment = _maximum_weight_assignment(available_weights)
        individual_best = np.argmax(available_weights, axis=1)
        best_counts = np.bincount(individual_best, minlength=len(available_columns))

        for local_row, (sensor_id, assigned_local_column) in enumerate(
                zip(unmatched_sensor_ids, assignment)):
            candidate_column = int(available_columns[assigned_local_column])
            station_id = int(candidate_ids[candidate_column])
            metadata = metadata_by_id[station_id]
            score = float(available_weights[local_row, assigned_local_column])
            alternatives = np.delete(available_weights[local_row], assigned_local_column)
            runner_up = float(np.max(alternatives)) if alternatives.size else float("nan")
            is_individual_best = assigned_local_column == int(individual_best[local_row])
            unique_best = is_individual_best and best_counts[assigned_local_column] == 1
            entry = {
                "sensor_id": sensor_id,
                "best_station_id": station_id,
                "latitude": float(metadata["lat"]),
                "longitude": float(metadata["lng"]),
                "district": 4,
                "best_correlation": score,
                "runner_up_correlation": runner_up,
                "margin": score - runner_up,
                "winner_is_unique": bool(unique_best),
                "status": "matched_forced_best_available",
                "mapping_mode": "forced_best_available",
            }
            rows[sensor_id] = entry
            forced_rows.append(entry)
            mapped.append(entry)

        # Restore the previous 248 sensor->station pairs exactly. Their
        # previously saved coordinates and scores remain untouched in the map.
        for sensor_id, old in preserved_geo.items():
            old_station_id = int(old["station_id"])
            row = rows[sensor_id]
            row["best_station_id"] = old_station_id
            row["latitude"] = float(old["latitude"])
            row["longitude"] = float(old["longitude"])
            row["best_correlation"] = float(old["match_correlation"])
            row["runner_up_correlation"] = float(old["runner_up_correlation"])
            row["margin"] = float(old["margin"])
            row["status"] = "matched_candidate"
            row["mapping_mode"] = "preserved_existing"
        mapped = rows
        if len({row["best_station_id"] for row in mapped}) != 307:
            raise ValueError("Completed crosswalk would reuse a station_id; no output files were changed")

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["sensor_id", "best_station_id", "latitude", "longitude", "district",
               "best_correlation", "runner_up_correlation", "margin", "winner_is_unique", "status",
               "mapping_mode"]
    for row in rows:
        row.setdefault("mapping_mode", "thresholded_candidate" if row["status"] == "matched_candidate"
                       else "unmatched_top_candidate")
    _atomic_csv(output_dir / "pems04_large_st_match_candidates.csv", columns, rows)
    if fill_unmatched:
        coordinate_rows = [preserved_geo[sensor_id] for sensor_id in sorted(preserved_geo)]
        coordinate_rows.extend({
            "sensor_id": row["sensor_id"],
            "station_id": row["best_station_id"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "match_correlation": row["best_correlation"],
            "runner_up_correlation": row["runner_up_correlation"],
            "margin": row["margin"],
        } for row in forced_rows)
        coordinate_rows.sort(key=lambda row: int(row["sensor_id"]))
    else:
        coordinate_rows = [{
            "sensor_id": row["sensor_id"],
            "station_id": row["best_station_id"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "match_correlation": row["best_correlation"],
            "runner_up_correlation": row["runner_up_correlation"],
            "margin": row["margin"],
        } for row in mapped]
    _atomic_csv(output_dir / "sensor_coordinates.csv", geo_columns, coordinate_rows)
    report = {"method": "aligned 2018 flow-series Pearson correlation; not row order or nearest coordinate",
              "pems04_shape": list(pems.shape), "large_st_d4_candidate_count": len(candidates),
              "large_st_candidates_excluded_for_missing_values": incomplete_candidate_count,
              "complete_series_candidate_count": len(candidate_ids),
              "min_correlation": min_correlation, "min_margin": min_margin,
              "mapped_unique_candidates": len(mapped), "unmatched_or_ambiguous": 307 - len(mapped),
              "note": "Automated matches are candidates; inspect confidence and validate before operational use."}
    if fill_unmatched:
        forced_scores = [row["best_correlation"] for row in forced_rows]
        report.update({
            "mapping_mode": "preserve_existing_and_force_unmatched",
            "preserved_existing_matches": len(preserved_geo),
            "forced_best_available_matches": len(forced_rows),
            "forced_match_correlation_min": float(np.min(forced_scores)),
            "forced_match_correlation_median": float(np.median(forced_scores)),
            "forced_match_correlation_max": float(np.max(forced_scores)),
            "forced_matches_below_min_correlation": sum(score < min_correlation for score in forced_scores),
            "forced_matches_without_unique_individual_best": sum(
                not row["winner_is_unique"] for row in forced_rows
            ),
            "note": ("The existing sensor-to-station pairs were preserved. The remaining sensors were "
                     "assigned one-to-one to unused D4 stations by maximum total Pearson correlation, "
                     "without confidence thresholds; forced assignments are provisional."),
        })
    _atomic_json(output_dir / "crosswalk_match_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pems04.npz")
    parser.add_argument("--sensors-zip", type=Path, default=ROOT / "data/geo/large_st/sensors.zip")
    parser.add_argument("--hdf", type=Path, default=ROOT / "data/geo/large_st/2018/data.h5")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/geo")
    parser.add_argument("--min-correlation", type=float, default=0.995)
    parser.add_argument("--min-margin", type=float, default=0.005)
    parser.add_argument("--fill-unmatched", action="store_true",
                        help="preserve the existing map and force-map its 59 missing sensors one-to-one")
    args = parser.parse_args()
    report = match(args.data, args.sensors_zip, args.hdf, args.output_dir,
                   args.min_correlation, args.min_margin, args.fill_unmatched)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
