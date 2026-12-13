"""Build dashboard coordinates from screen_ramps.py and two D04 station snapshots."""
import csv
import json
import sys

from fetch_ramp_data import FILES, PRE_JANUARY, ROOT, inputs

sys.path.insert(0, str(ROOT / "src"))
from traffic_density.deploy.geography import coordinate_summary, load_sensor_coordinates


def locations(path):
    result = {}
    with path.open(encoding="latin1", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["District"] != "4" or not (row["Latitude"] and row["Longitude"]):
                continue
            if row["ID"] in result:
                raise ValueError(f"Duplicate station {row['ID']} in {path}")
            result[row["ID"]] = (float(row["Latitude"]), float(row["Longitude"]))
    return result


def main():
    snapshots = {k: v for k, v in {**PRE_JANUARY, **FILES}.items() if k.endswith(".txt")}
    previous, current = map(locations, inputs(files=snapshots))
    matches = json.loads((ROOT / "artifacts/flow_audit/january_candidate_ids.json").read_text())
    rows = []
    for station, match in matches.items():
        corr, margin = match["correlation"], match["margin"]
        if not (0.995 <= corr <= 1.00000001 and margin >= 0.005):
            continue
        if station not in current or current[station] != previous.get(station):
            continue
        rows.append((match["tensor_index"], station, *current[station], min(corr, 1),
                     corr - margin, margin))
    if not rows:
        raise ValueError("No candidate stations have consistent D04 coordinates")
    dest = ROOT / "data/geo/sensor_coordinates.csv"
    dest.parent.mkdir(exist_ok=True, parents=True)
    temporary = dest.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sensor_id", "station_id", "latitude", "longitude",
                         "match_correlation", "runner_up_correlation", "margin"])
        writer.writerows(sorted(rows))
    print(coordinate_summary(load_sensor_coordinates(temporary)))
    temporary.replace(dest)


if __name__ == "__main__":
    main()
