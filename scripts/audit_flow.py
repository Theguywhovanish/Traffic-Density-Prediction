"""Offline single-tick flow masking. Distance edges are a negative control only."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.cleaning import audit_case, load_verified_topology
from traffic_density.data import load_pems04
from traffic_density.pipeline import chronological_boundaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", type=Path, help="Reviewed junction JSON with all branches measured")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/flow_audit")
    args = parser.parse_args()
    graph = ROOT / "data/raw/distance.csv"
    data = load_pems04(ROOT / "data/raw/pems04.npz", graph)
    flow = data.raw[:, :, 0].astype(np.float64)
    bounds = chronological_boundaries(len(flow))
    rows = []
    if args.topology:
        mode = "verified_junctions"
        topology = load_verified_topology(args.topology, data.sensors)
        for j in topology:
            for target in j["incoming"] + j["outgoing"]:
                rows.append({"case": j["id"], "source": topology.source,
                             **audit_case(flow, j["incoming"], j["outgoing"], target, *bounds)})
    else:
        mode = "neighbor_copy_control"
        with graph.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                a, b = int(row["from"]), int(row["to"])
                if a != b:
                    rows.append({"case": f"{a}->{b}", "source": "distance.csv (unverified)",
                                 **audit_case(flow, [a], [b], b, *bounds)})
    if not rows:
        parser.error("No usable cases")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{mode}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(mode, len(rows), "cases,", rows[0]["test_ticks"], "test ticks per case")
    for metric in ("prior_mae", "balance_mae", "blend_mae"):
        wins = sum(r[metric] < r["prior_mae"] for r in rows)
        print(metric, np.mean([r[metric] for r in rows]), "wins over prior:", wins)


if __name__ == "__main__":
    main()
