"""Replay archived D04 measurements with and without the junction cleaner."""

import argparse
from collections import Counter, deque
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from traffic_density.cleaning import VerifiedTopology
from traffic_density.data import build_neighbor_index
from traffic_density.deploy.hybrid import HybridDensity
from traffic_density.features import LOOKBACK
from traffic_density.option4 import online
from traffic_density.option4.contracts import mapping_digest
from traffic_density.option4.topology import load_config
from traffic_density.pems_ingest import load_sensor_mapping, parse_d04_file


class EmptyCollection:
    def find_one(self, *args, **kwargs):
        return None


class ReplayDatabase:
    ticks = versions = baselines = EmptyCollection()


def stage(_db, _event, clean, forecasts):
    return clean, forecasts


def contiguous_files(archive, count):
    previous = None
    run = []
    latest = []
    for path in sorted(archive.glob("5minagg_*.txt")):
        stamp = datetime.strptime(path.stem.removeprefix("5minagg_"), "%Y%m%d%H%M%S")
        if previous is None or stamp - previous != timedelta(minutes=5):
            run = []
        run.append(path)
        if len(run) >= count:
            latest = run[-count:]
        previous = stamp
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--topology", type=Path, default=Path("data/geo/d04-junction-pilot.json"))
    parser.add_argument("--mapping", type=Path, default=Path("data/processed/d04_sensor_subset_269/option4/mapping.csv"))
    parser.add_argument("--distance", type=Path,
                        default=Path("data/processed/d04_sensor_subset_269/option4/distance_d04_subset.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/d04_269/option4/stid_hybrid.npz"))
    parser.add_argument("--ticks", type=int, default=96)
    args = parser.parse_args()
    files = contiguous_files(args.archive, args.ticks)
    if args.ticks < 32 or len(files) != args.ticks:
        parser.error("Replay requires a contiguous archive window of at least 32 five-minute files")
    mapping = load_sensor_mapping(args.mapping)
    junctions = load_config(args.topology, mapping)
    review = json.loads(args.topology.read_text(encoding="utf-8"))
    station_indices = {row.station_id: row.model_sensor_id for row in mapping}
    targets = {station_indices[row["replay_target_station"]]: row["id"] for row in review["junctions"]}
    model = HybridDensity(args.model)
    digest = mapping_digest(mapping)
    model_version = sha256(args.model.read_bytes()).hexdigest()
    topology_version = sha256(args.topology.read_bytes()).hexdigest()
    if (model.metadata["mapping_hash"] != digest
            or model.metadata["graph_sha256"] != sha256(args.distance.read_bytes()).hexdigest()):
        parser.error("Local mapping and graph must match the STID bundle")
    neighbors = build_neighbor_index(args.distance, len(mapping), k=8)
    cleaners = {
        "persistence": online.Cleaner(mapping, neighbors, VerifiedTopology([], "")),
        "junction": online.Cleaner(mapping, neighbors, junctions.topology, junctions.stations),
    }
    histories = {key: deque(maxlen=LOOKBACK + 1) for key in cleaners}
    forecast_ticks = Counter()
    scores = {name: {junction: [] for junction in targets.values()} for name in cleaners}
    methods = {name: {junction: Counter() for junction in targets.values()} for name in cleaners}
    archive_mapping = junctions.parse_mapping(mapping)
    db = ReplayDatabase()
    previous = None
    started = time.monotonic()
    with patch.object(online.store, "stage", stage):
        for offset, file in enumerate(files):
            tick = parse_d04_file(file, archive_mapping, allow_partial=True)
            if previous is not None and tick.step != previous + 1:
                raise ValueError(f"Nonconsecutive replay at {file.name}")
            previous = tick.step
            event = tick.event()
            junctions.separate_context(event, len(mapping))
            event.update(namespace="replay-d04-junction", district="D04", mapping_hash=digest,
                         file_id=file.name, checksum=sha256(file.read_bytes()).hexdigest(),
                         revision=1, ingested_at=online.utc_now())
            # Reserve the first 24 ticks for causal calibration, then mask every
            # third tick. Leave other values (including context) as observed.
            held_out = {}
            if offset >= 24 and offset % 3 == 0:
                for index in targets:
                    row = event["observations"][index]
                    if row["flow"] is not None:
                        held_out[index] = row["flow"]
                        row["flow"] = None
            for name, cleaner in cleaners.items():
                clean, forecasts = online.process(db, event, model, mapping, cleaner, histories[name], digest,
                                                  model_version, topology_version if name == "junction" else None)
                forecast_ticks[name] += bool(forecasts)
                for index, actual in held_out.items():
                    row = clean["observations"][index]
                    junction = targets[index]
                    methods[name][junction][row.get("flow_method", "missing")] += 1
                    if row["flow"] is not None:
                        scores[name][junction].append((actual, abs(row["flow"] - actual)))
    results = {}
    for name, all_scores in scores.items():
        results[name] = {}
        for junction, series in all_scores.items():
            actual = sum(item[0] for item in series)
            abs_error = sum(item[1] for item in series)
            results[name][junction] = {
                "scored": len(series),
                "mae": abs_error / len(series) if series else None,
                "wape_percent": 100 * abs_error / actual if actual else None,
                "methods": dict(methods[name][junction]),
            }
    report = {"ticks": len(files), "first_file": files[0].name, "last_file": files[-1].name,
              "elapsed_seconds": round(time.monotonic() - started, 2),
              "forecast_ticks": dict(forecast_ticks), "results": results}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
