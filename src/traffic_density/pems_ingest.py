"""Parse PeMS D04 station-level 5-minute records into the 269-model contract."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


PEMS_TIMEZONE = ZoneInfo("America/Los_Angeles")
EXPECTED_CHANNELS = 3


@dataclass(frozen=True)
class SensorMap:
    model_sensor_id: int
    source_sensor_id: int
    station_id: int
    mapping_evidence: str


@dataclass(frozen=True)
class D04Tick:
    step: int
    timestamp: str
    source_file: str
    readings: np.ndarray
    sensors: tuple[SensorMap, ...]
    quality: dict[int, dict[str, str]] | None = None

    def event(self) -> dict:
        observations = []
        for mapping, values in zip(self.sensors, self.readings):
            observations.append({
                "sensor_id": mapping.model_sensor_id,
                "source_sensor_id": mapping.source_sensor_id,
                "station_id": mapping.station_id,
                **{metric: float(value) if np.isfinite(value) else None
                   for metric, value in zip(("flow", "occupancy", "speed"), values)},
                **({"invalid_values": self.quality[mapping.model_sensor_id]}
                   if self.quality and mapping.model_sensor_id in self.quality else {}),
                "mapping_evidence": mapping.mapping_evidence,
            })
        return {
            "version": 2,
            "source": "PEMS_D04",
            "step": self.step,
            "timestamp": self.timestamp,
            "source_file": self.source_file,
            "scenario": None,
            "observations": observations,
        }


def load_sensor_mapping(path: str | Path, expected_sensors: int = 269) -> tuple[SensorMap, ...]:
    """Load the compact model order and its source PEMS04/D04 identities."""
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"model_sensor_id", "source_sensor_id", "station_id", "mapping_evidence"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Sensor mapping requires columns {sorted(required)}")
        rows = list(reader)
    if len(rows) != expected_sensors:
        raise ValueError(f"Expected {expected_sensors} mapped sensors, found {len(rows)}")

    result = []
    for model_id, row in enumerate(rows):
        try:
            item = SensorMap(
                model_sensor_id=int(row["model_sensor_id"]),
                source_sensor_id=int(row["source_sensor_id"]),
                station_id=int(row["station_id"]),
                mapping_evidence=row["mapping_evidence"].strip(),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid sensor mapping row {model_id + 2}") from exc
        if item.model_sensor_id != model_id or not item.mapping_evidence:
            raise ValueError("Mapping rows must be complete and ordered by model_sensor_id")
        result.append(item)

    if (len({item.source_sensor_id for item in result}) != expected_sensors
            or len({item.station_id for item in result}) != expected_sensors):
        raise ValueError("Source sensor IDs and station IDs must be unique")
    return tuple(result)


def parse_interval(value: str, source: str = "D04 TXT") -> datetime:
    """Parse the PeMS local timestamp and return an aware Pacific timestamp."""
    try:
        naive = datetime.strptime(value.strip(), "%m/%d/%Y %H:%M:%S")
    except ValueError as exc:
        raise ValueError(f"Invalid {source} interval timestamp: {value!r}") from exc
    if naive.second != 0 or naive.minute % 5:
        raise ValueError(f"PeMS interval is not aligned to five minutes: {value!r}")

    first = naive.replace(tzinfo=PEMS_TIMEZONE, fold=0)
    second = naive.replace(tzinfo=PEMS_TIMEZONE, fold=1)
    if first.utcoffset() != second.utcoffset():
        raise ValueError(f"Ambiguous daylight-saving interval needs disambiguation: {value!r}")
    roundtrip = first.astimezone(timezone.utc).astimezone(PEMS_TIMEZONE).replace(tzinfo=None)
    if roundtrip != naive:
        raise ValueError(f"Nonexistent daylight-saving interval: {value!r}")
    return first


def parse_d04_file(path: str | Path, sensors: tuple[SensorMap, ...], *,
                   allow_partial: bool = False) -> D04Tick:
    """Parse one complete station aggregate file; reject any incomplete mapped tick.

    PeMS D04 TXT rows start with station ID followed by the station-level
    5-minute total flow, average occupancy, and average speed. Lane fields after
    those summaries remain archived in the original TXT and are not used here.
    """
    path = Path(path)
    mapping_by_station = {item.station_id: item for item in sensors}
    readings = np.full((len(sensors), EXPECTED_CHANNELS), np.nan, dtype=np.float32)
    found: set[int] = set()
    quality: dict[int, dict[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        first_line = stream.readline()
        if not first_line:
            raise ValueError(f"Empty D04 feed file: {path}")
        interval = parse_interval(first_line, str(path))
        for line_number, row in enumerate(csv.reader(stream), start=2):
            if not row or not any(field.strip() for field in row):
                continue
            try:
                station_id = int(row[0].strip())
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Invalid station ID at {path}:{line_number}") from exc
            mapping = mapping_by_station.get(station_id)
            if mapping is None:
                continue
            if station_id in found:
                raise ValueError(f"Duplicate mapped station {station_id} at {path}:{line_number}")
            if allow_partial:
                for column, metric in enumerate(("flow", "occupancy", "speed"), start=1):
                    token = row[column].strip() if column < len(row) else ""
                    try:
                        value = float(token)
                    except ValueError:
                        value = np.nan
                    valid = (np.isfinite(value) and 0 <= value <= np.finfo(np.float32).max
                             and (metric != "occupancy" or value <= 1)
                             and (metric != "speed" or value >= np.finfo(np.float32).tiny))
                    if valid:
                        readings[mapping.model_sensor_id, column - 1] = value
                    else:
                        quality.setdefault(mapping.model_sensor_id, {})[metric] = token
                found.add(station_id)
                continue
            if len(row) < 4:
                raise ValueError(f"Station {station_id} has fewer than four fields at {path}:{line_number}")
            try:
                values = np.asarray([float(row[i].strip()) for i in (1, 2, 3)], dtype=np.float32)
            except ValueError as exc:
                raise ValueError(f"Missing or invalid flow/occupancy/speed for station {station_id} "
                                 f"at {path}:{line_number}") from exc
            flow, occupancy, speed = (float(value) for value in values)
            if (not np.isfinite(values).all() or flow < 0 or not 0 <= occupancy <= 1 or speed <= 0):
                raise ValueError(f"Out-of-range flow/occupancy/speed for station {station_id} "
                                 f"at {path}:{line_number}")
            readings[mapping.model_sensor_id] = values
            found.add(station_id)

    missing = sorted(set(mapping_by_station) - found)
    if missing and not allow_partial:
        sample = ", ".join(str(value) for value in missing[:10])
        raise ValueError(f"Incomplete D04 tick: {len(missing)}/{len(sensors)} mapped stations missing "
                         f"({sample}) in {path.name}")

    step = int(interval.timestamp() // 300)
    if step * 300 != int(interval.timestamp()) or (not allow_partial and not np.isfinite(readings).all()):
        raise ValueError(f"Invalid normalized D04 tick in {path}")
    return D04Tick(
        step=step,
        timestamp=interval.isoformat(timespec="seconds"),
        source_file=path.name,
        readings=readings,
        sensors=sensors,
        quality=quality or None,
    )
