"""Join PEMS04-to-LargeST candidates to the station IDs in crawled D04 files.

This is an audit step, not an automatic approval step. High-confidence historical
matches remain candidates, and forced one-to-one assignments stay provisional.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SENSORS = 307
TIME_FORMATS = ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M")


def parse_interval(value: str, path: Path) -> datetime:
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            pass
    raise ValueError(f"Unrecognized interval timestamp in {path}: {value!r}")


def read_tick(path: Path) -> tuple[datetime, set[int], int, int]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        first_line = stream.readline()
        if not first_line:
            raise ValueError(f"Empty D04 file: {path}")
        interval = parse_interval(first_line, path)
        station_ids: set[int] = set()
        row_count = 0
        duplicate_rows = 0
        for row_number, row in enumerate(csv.reader(stream), start=2):
            if not row or not any(field.strip() for field in row):
                continue
            try:
                station_id = int(row[0].strip())
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Invalid station ID at {path}:{row_number}") from exc
            row_count += 1
            if station_id in station_ids:
                duplicate_rows += 1
            station_ids.add(station_id)
    return interval, station_ids, row_count, duplicate_rows


def load_candidates(path: Path) -> list[dict[str, str]]:
    required = {
        "sensor_id", "best_station_id", "best_correlation", "runner_up_correlation",
        "margin", "winner_is_unique", "status",
    }
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Candidate map is missing columns: {sorted(missing)}")
        rows = list(reader)
    for row in rows:
        row.setdefault("mapping_mode", "")

    sensor_ids = [int(row["sensor_id"]) for row in rows]
    if len(rows) != EXPECTED_SENSORS or sorted(sensor_ids) != list(range(EXPECTED_SENSORS)):
        raise ValueError(f"Expected exactly sensor IDs 0..{EXPECTED_SENSORS - 1}")
    return sorted(rows, key=lambda row: int(row["sensor_id"]))


def audit(candidate_path: Path, feed_dir: Path, output_csv: Path,
          output_json: Path) -> dict:
    candidates = load_candidates(candidate_path)
    files = sorted(feed_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No crawled D04 TXT files found in {feed_dir}")

    by_station: dict[int, list[datetime]] = defaultdict(list)
    latest: tuple[datetime, Path, set[int], int, int] | None = None
    feed_station_union: set[int] = set()
    total_rows = 0
    duplicate_rows = 0
    for path in files:
        interval, ids, row_count, duplicates = read_tick(path)
        total_rows += row_count
        duplicate_rows += duplicates
        feed_station_union.update(ids)
        for station_id in ids:
            by_station[station_id].append(interval)
        item = (interval, path, ids, row_count, duplicates)
        if latest is None or (interval, path.name) > (latest[0], latest[1].name):
            latest = item

    assert latest is not None
    latest_interval, latest_path, latest_ids, latest_rows, latest_duplicates = latest
    candidate_station_counts = Counter(int(row["best_station_id"]) for row in candidates)
    columns = [
        "sensor_id", "station_id", "mapping_evidence", "candidate_status", "mapping_mode",
        "best_correlation", "runner_up_correlation", "margin", "winner_is_unique",
        "candidate_station_id_collision",
        "seen_in_any_crawled_file", "archive_file_count", "last_seen_interval",
        "present_in_latest_file", "latest_file", "latest_file_interval",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in candidates:
            sensor_id = int(row["sensor_id"])
            station_id = int(row["best_station_id"])
            intervals = by_station.get(station_id, [])
            mode = row.get("mapping_mode", "")
            status = row["status"]
            if ((mode == "preserved_existing" and status == "matched_candidate")
                    or (not mode and status == "matched_candidate")):
                evidence = "high_confidence_historical_candidate"
            elif mode == "forced_best_available" or status != "matched_candidate":
                evidence = "forced_provisional_assignment"
            else:
                evidence = "review_required"
            writer.writerow({
                "sensor_id": sensor_id,
                "station_id": station_id,
                "mapping_evidence": evidence,
                "candidate_status": row["status"],
                "mapping_mode": row["mapping_mode"],
                "best_correlation": row["best_correlation"],
                "runner_up_correlation": row["runner_up_correlation"],
                "margin": row["margin"],
                "winner_is_unique": row["winner_is_unique"],
                "candidate_station_id_collision": candidate_station_counts[station_id] > 1,
                "seen_in_any_crawled_file": bool(intervals),
                "archive_file_count": len(intervals),
                "last_seen_interval": max(intervals).isoformat(sep=" ") if intervals else "",
                "present_in_latest_file": station_id in latest_ids,
                "latest_file": latest_path.name,
                "latest_file_interval": latest_interval.isoformat(sep=" "),
            })

    evidence_counts = Counter()
    evidence_latest_counts = Counter()
    ever_seen_count = 0
    for row in candidates:
        station_id = int(row["best_station_id"])
        mode = row.get("mapping_mode", "")
        status = row["status"]
        evidence = (
            "high_confidence_historical_candidate"
            if ((mode == "preserved_existing" and status == "matched_candidate")
                or (not mode and status == "matched_candidate"))
            else "forced_provisional_assignment"
            if mode == "forced_best_available" or status != "matched_candidate"
            else "review_required"
        )
        evidence_counts[evidence] += 1
        if station_id in by_station:
            ever_seen_count += 1
            if station_id in latest_ids:
                evidence_latest_counts[evidence] += 1

    report = {
        "candidate_map": str(candidate_path),
        "feed_directory": str(feed_dir),
        "archive_files_scanned": len(files),
        "unique_station_ids_in_archive": len(feed_station_union),
        "candidate_sensor_count": len(candidates),
        "unique_candidate_station_id_count": len({int(row["best_station_id"]) for row in candidates}),
        "candidate_station_id_collisions": sum(
            count > 1 for count in candidate_station_counts.values()
        ),
        "candidate_station_ids_ever_seen": ever_seen_count,
        "latest_file": latest_path.name,
        "latest_interval": latest_interval.isoformat(sep=" "),
        "latest_file_station_rows": latest_rows,
        "latest_file_unique_station_ids": len(latest_ids),
        "latest_file_duplicate_station_rows": latest_duplicates,
        "all_archive_rows": total_rows,
        "all_archive_duplicate_station_rows": duplicate_rows,
        "candidate_counts_by_evidence": dict(evidence_counts),
        "candidate_ids_present_in_latest_by_evidence": dict(evidence_latest_counts),
        "candidate_ids_absent_from_archive": len(candidates) - ever_seen_count,
        "note": (
            "Station IDs are compared exactly with the first field of each crawled D04 record. "
            "Historical correlation candidates are not independently confirmed ground truth. "
            "Forced assignments remain provisional. The active model requires all 307 sensors."
        ),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path,
                        default=ROOT / "data/geo/pems04_large_st_match_candidates.csv")
    parser.add_argument("--feed-dir", type=Path,
                        default=ROOT / "data/raw/pems_realtime/D04")
    parser.add_argument("--output-csv", type=Path,
                        default=ROOT / "data/geo/d04_station_sensor_crosswalk.csv")
    parser.add_argument("--output-json", type=Path,
                        default=ROOT / "data/geo/d04_station_sensor_crosswalk_audit.json")
    args = parser.parse_args()
    report = audit(args.candidates, args.feed_dir, args.output_csv, args.output_json)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
