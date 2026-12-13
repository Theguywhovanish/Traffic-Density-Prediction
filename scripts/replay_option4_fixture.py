"""Generate deterministic station TXT fixtures without contacting PeMS."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mapping", type=Path, default=Path("data/geo/d04_269_sensor_mapping.csv"))
    parser.add_argument("--ticks", type=int, default=64)
    parser.add_argument("--start", default="2025-01-06T08:00:00")
    args = parser.parse_args()
    with args.mapping.open(encoding="utf-8-sig") as stream:
        ids = [int(row["station_id"]) for row in csv.DictReader(stream)]
    args.output.mkdir(parents=True, exist_ok=True)
    origin = datetime.fromisoformat(args.start)
    for step in range(args.ticks):
        stamp = origin + timedelta(minutes=5 * step)
        with (args.output / stamp.strftime("5minagg_%Y%m%d%H%M%S.txt")).open("x", newline="") as stream:
            stream.write(stamp.strftime("%m/%d/%Y %H:%M:%S") + "\n")
            rows = csv.writer(stream)
            for idx, station in enumerate(ids):
                if step == 16 and idx == 1:
                    continue
                rows.writerow([station, 0 if idx == 0 else 100 + (step + idx) % 20,
                               0.15, "" if step == 17 and idx == 2 else 55 - (step + idx) % 5])


if __name__ == "__main__":
    main()
