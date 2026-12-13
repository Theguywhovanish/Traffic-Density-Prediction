"""Create an ID-keyed coordinate crosswalk from reviewed PeMS station coordinates."""

import argparse
import csv
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--coordinates", type=Path, required=True,
                        help="Reviewed CSV with station_id, latitude, longitude. Also accepts sensor_id, lat, lon.")
    parser.add_argument("--year", type=int, default=2018, help="Year filter when source contains a year column")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    positions = {}
    ambiguous = set()
    for row in rows(args.coordinates):
        if row.get("year") and int(row["year"]) != args.year:
            continue
        if row.get("location_method") == "estimated":
            continue
        station = int(row.get("station_id") or row.get("pems_station_id") or row["sensor_id"])
        coords = float(row.get("latitude") or row["lat"]), float(row.get("longitude") or row["lon"])
        if not (-90 <= coords[0] <= 90 and -180 <= coords[1] <= 180):
            continue
        if station in positions and positions[station] != coords:
            ambiguous.add(station)
        positions[station] = coords
    match = []
    for row in rows(args.mapping):
        station = int(row["station_id"])
        if (station in positions and station not in ambiguous
                and row["mapping_evidence"] != "forced_provisional_assignment"):
            match.append((int(row["source_sensor_id"]), station, *positions[station]))
    if not match:
        raise ValueError("No unambiguous station matches")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sensor_id", "station_id", "latitude", "longitude"))
        writer.writerows(match)
    print(f"Wrote {len(match)} checked ID matches to {args.output}. Conflicting coordinates were excluded.")


if __name__ == "__main__":
    main()
