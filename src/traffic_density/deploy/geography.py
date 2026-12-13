"""Utilities for joining coordinate candidates to stable PEMS04 sensor IDs."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


def load_sensor_coordinates(path: str | Path, sensor_count: int = 307) -> list[dict]:
    """Load an ID-keyed coordinate crosswalk and reject unsafe joins."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"sensor_id", "latitude", "longitude"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("coordinate CSV requires sensor_id,latitude,longitude")
        rows = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            try:
                sensor_id = int(row["sensor_id"])
                latitude = float(row["latitude"])
                longitude = float(row["longitude"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid coordinate row {line}") from exc
            if not 0 <= sensor_id < sensor_count:
                raise ValueError(f"sensor_id {sensor_id} on row {line} is outside 0..{sensor_count - 1}")
            if sensor_id in seen:
                raise ValueError(f"duplicate sensor_id {sensor_id} in coordinate CSV")
            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError(f"invalid latitude/longitude on row {line}")
            seen.add(sensor_id)
            item = {
                "sensor_id": sensor_id,
                "latitude": latitude,
                "longitude": longitude,
            }
            if row.get("location_method"):
                method = row["location_method"]
                if method not in ("exact_flow", "estimated"):
                    raise ValueError(f"unknown location method on row {line}")
                if method == "estimated" and row.get("station_id"):
                    raise ValueError("estimated locations must not assert a station ID")
                item["location_method"] = method
                item["candidate_count"] = int(row["candidate_count"])
            for name in ("station_id", "match_correlation", "runner_up_correlation", "margin"):
                if row.get(name):
                    item[name] = int(row[name]) if name == "station_id" else float(row[name])
            rows.append(item)
    return rows


def coordinate_summary(coordinates: list[dict], sensor_count: int = 307) -> dict:
    """Count exact coordinate overlaps without moving or jittering points."""
    locations = Counter((row["latitude"], row["longitude"]) for row in coordinates)
    duplicate_groups = sum(count > 1 for count in locations.values())
    return {
        "total_sensors": sensor_count,
        "mapped_sensors": len(coordinates),
        "estimated_locations": sum(c.get("location_method") == "estimated" for c in coordinates),
        "unique_flow_matches": sum(c.get("location_method") == "exact_flow" for c in coordinates),
        "unique_coordinates": len(locations),
        "duplicate_coordinate_groups": duplicate_groups,
        "duplicate_coordinate_excess_sensors": len(coordinates) - len(locations),
        "missing_coordinates": sensor_count - len(coordinates),
    }
