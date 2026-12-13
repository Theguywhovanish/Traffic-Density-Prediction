"""Locate PEMS04 nodes for visualization only. Never infer verified road topology."""
import csv
import hashlib
import sys
from collections import defaultdict
from statistics import median

import numpy as np

from fetch_ramp_data import FILES, PRE_JANUARY, ROOT, inputs

sys.path.insert(0, str(ROOT / "src"))
from traffic_density.deploy.geography import coordinate_summary, load_sensor_coordinates


def stations(path):
    result = {}
    with path.open(encoding="latin1", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["District"] != "4" or not (row["Latitude"] and row["Longitude"]):
                continue
            sid = int(row["ID"])
            if sid in result:
                raise ValueError(f"Duplicate station {sid} in {path}")
            result[sid] = row
    return result


def exact_candidates(flow, reported, observed, ids):
    """Index complete January traces, keeping all ties regardless of station order."""
    def digest(values):
        return hashlib.sha256(values.astype("<f4").tobytes()).digest()

    groups = defaultdict(list)
    for col, sid in enumerate(ids):
        trace = reported[:, col]
        if observed[:, col].all() and np.isfinite(trace).all() and (trace >= 0).all():
            groups[digest(trace)].append((int(sid), col))
    return [[sid for sid, col in groups[digest(trace)] if np.array_equal(trace, reported[:, col])]
            for trace in flow.T]


def estimate_locations(candidates, meta, edges):
    """Estimate positions along same-route corridors for ambiguous traces only.

    Calibrate signed postmile change per unit graph cost on unique matches.
    Propagate distances from those anchors through ambiguous nodes, stopping at
    other anchors. A tie never yields a station ID in the dashboard or CSV.
    """
    def route(sid):
        return meta[sid]["Fwy"], meta[sid]["Dir"]

    def pm(sid):
        return float(meta[sid]["Abs_PM"])

    anchors = {i: ids[0] for i, ids in enumerate(candidates) if len(ids) == 1 and ids[0] in meta}
    ratios = defaultdict(list)
    graph = defaultdict(list)
    for i, j, cost in edges:
        if cost <= 0:
            raise ValueError("Expected positive edge cost")
        graph[i].append((j, cost))
        graph[j].append((i, -cost))
        if i in anchors and j in anchors:
            a, b = anchors[i], anchors[j]
            if route(a) == route(b):
                ratios[route(a)].append((pm(b) - pm(a)) / cost)

    scales = {key: median(values) for key, values in ratios.items() if len(values) >= 3}
    proposals = defaultdict(lambda: defaultdict(list))
    for anchor, station in anchors.items():
        key = route(station)
        if key not in scales:
            continue
        stack = [(anchor, 0.)]
        seen = {anchor}
        while stack:
            src, distance = stack.pop()
            for dst, cost in graph[src]:
                if dst in seen or len(candidates[dst]) < 2:
                    continue
                options = [s for s in candidates[dst] if s in meta and route(s) == key]
                if not options:
                    continue
                seen.add(dst)
                target = pm(station) + (distance + cost) * scales[key]
                for sid in options:
                    proposals[dst][sid].append(abs(pm(sid) - target))
                stack.append((dst, distance + cost))

    # Process the best-supported proposals first. Do not reuse a station.
    used = set(anchors.values())
    chosen = dict(anchors)
    ranked = sorted((-len(err), median(err), i, sid)
                    for i, options in proposals.items() for sid, err in options.items())
    for _, error, i, sid in ranked:
        if i not in chosen and sid not in used and error <= 2.0:
            chosen[i] = sid
            used.add(sid)
    return chosen


def main():
    archive, snapshot, earlier = inputs(files={**FILES, **PRE_JANUARY})
    previous, current = stations(earlier), stations(snapshot)
    fields = ("Fwy", "Dir", "Abs_PM", "Latitude", "Longitude")
    meta = {sid: row for sid, row in current.items() if sid in previous and
            all(row[k] == previous[sid][k] for k in fields)}
    with np.load(archive, allow_pickle=False) as data, np.load(ROOT / "data/raw/pems04.npz") as raw:
        times = data["timestamps"]
        if not np.array_equal(times, 1514764800 + np.arange(31*288)*300):
            raise ValueError("Expected January 2018 five-minute timestamps")
        candidates = exact_candidates(raw["data"][:len(times), :, 0], data["y"],
                                      data["observed"], data["sensor_ids"])
    with (ROOT / "data/raw/distance.csv").open() as stream:
        edges = [(int(e["from"]), int(e["to"]), float(e["cost"])) for e in csv.DictReader(stream)]
    chosen = estimate_locations(candidates, meta, edges)
    rows = []
    for i, sid in sorted(chosen.items()):
        count = len(candidates[i])
        rows.append((i, sid if count == 1 else "", meta[sid]["Latitude"], meta[sid]["Longitude"],
                     "exact_flow" if count == 1 else "estimated", count))
    if not rows:
        raise ValueError("No stations matched the January traces")
    dest = ROOT / "data/geo/sensor_coordinates.csv"
    dest.parent.mkdir(exist_ok=True, parents=True)
    temporary = dest.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sensor_id", "station_id", "latitude", "longitude", "location_method",
                         "candidate_count"])
        writer.writerows(rows)
    print(coordinate_summary(load_sensor_coordinates(temporary)))
    print("Unplaced nodes", sorted(set(range(len(candidates))) - set(chosen)))
    temporary.replace(dest)


if __name__ == "__main__":
    main()
