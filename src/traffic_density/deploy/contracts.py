"""Strict sensor-tick event format shared by producer, bridge and predictor."""

from __future__ import annotations

from typing import Any

import numpy as np

from traffic_density.data import TrafficData, estimate_density


def build_tick(raw: np.ndarray, step: int, scenario: str | None = None) -> dict[str, Any]:
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("Expected one tick with shape [sensor,3]")
    if not np.isfinite(raw).all() or (raw[:, 0] < 0).any() or (raw[:, 2] <= 0).any():
        raise ValueError("Invalid measurements")
    return {
        "version": 1,
        "source": "PEMS04",
        "step": int(step),
        "timestamp": TrafficData.timestamp(int(step)),
        "scenario": scenario,
        "observations": [
            {"sensor_id": int(i), "flow": float(v[0]), "occupancy": float(v[1]),
             "speed": float(v[2])}
            for i, v in enumerate(raw)
        ],
    }


def build_partial_tick(raw: np.ndarray, step: int, scenario: str | None = None) -> dict[str, Any]:
    """Build schema v2; missing measurements become JSON null, never NaN."""
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected one tick with shape [sensor,3]")
    records = []
    for sensor_id, row in enumerate(values):
        fields: dict[str, Any] = {"sensor_id": int(sensor_id)}
        for index, name in enumerate(("flow", "occupancy", "speed")):
            value = float(row[index])
            if not np.isfinite(value):
                fields[name] = None
            else:
                if name == "flow" and value < 0:
                    raise ValueError("Flow cannot be negative")
                if name == "occupancy" and not 0 <= value <= 1:
                    raise ValueError("Occupancy must be within [0,1]")
                if name == "speed" and value <= 0:
                    raise ValueError("Speed must be positive when observed")
                fields[name] = value
        records.append(fields)
    return {"version": 2, "source": "PEMS04", "step": int(step),
            "timestamp": TrafficData.timestamp(int(step)), "scenario": scenario,
            "observations": records}


def tick_to_partial_array(event: dict, expected_sensors: int = 307) -> tuple[np.ndarray, np.ndarray]:
    """Parse v1/v2 events to [sensor,channel] values and an observed mask.

    Version 1 remains strict and backward compatible. Version 2 maps null to
    internal NaN; callers must clean or retain it before JSON serialization.
    """
    if event.get("source") != "PEMS04" or event.get("version") not in (1, 2):
        raise ValueError("Unsupported event source/schema version")
    if not isinstance(event.get("step"), int) or event["step"] < 0:
        raise ValueError("Invalid timestamp step")
    if event.get("timestamp") != TrafficData.timestamp(event["step"]):
        raise ValueError("Event timestamp does not match step")
    observations = event.get("observations")
    if not isinstance(observations, list) or len(observations) != expected_sensors:
        raise ValueError(f"Expected exactly {expected_sensors} sensor readings")
    data = np.full((expected_sensors, 3), np.nan, dtype=np.float32)
    seen: set[int] = set()
    for record in observations:
        sid = record.get("sensor_id")
        if not isinstance(sid, int) or sid < 0 or sid >= expected_sensors or sid in seen:
            raise ValueError("Invalid or duplicated sensor ID")
        seen.add(sid)
        for channel, name in enumerate(("flow", "occupancy", "speed")):
            value = record.get(name)
            if value is None:
                if event["version"] == 1:
                    raise ValueError(f"Version 1 event is missing {name} for sensor {sid}")
                continue
            value = float(value)
            if not np.isfinite(value):
                raise ValueError("Non-finite event values must be encoded as null")
            if name == "flow" and value < 0:
                raise ValueError("Flow cannot be negative")
            if name == "occupancy" and not 0 <= value <= 1:
                raise ValueError("Occupancy must be within [0,1]")
            if name == "speed" and value <= 0:
                raise ValueError("Speed must be positive when observed")
            data[sid, channel] = value
    mask = np.isfinite(data)
    return data, mask


def tick_to_array(event: dict, expected_sensors: int = 307) -> np.ndarray:
    data, mask = tick_to_partial_array(event, expected_sensors)
    if not mask.all():
        raise ValueError("Incomplete sensor tick; run the causal cleaner before the density predictor")
    return data


def synthetic_sensors(event: dict) -> set[int]:
    """Share per-sensor repair flags across the database and streaming output."""
    repaired = {row["sensor_id"] for row in event.get("imputation_provenance", [])}
    if not repaired and event.get("scenario"):
        return {row["sensor_id"] for row in event["observations"]}
    return repaired


def rows_for_spark(event: dict, data: np.ndarray) -> list[dict]:
    density = estimate_density(data[:, 0], data[:, 2])
    synthetic = synthetic_sensors(event)
    return [
        {"step": event["step"], "timestamp": event["timestamp"], "sensor_id": int(i),
         "flow": float(row[0]), "occupancy": float(row[1]), "speed": float(row[2]),
         "density": float(density[i]), "synthetic": i in synthetic}
        for i, row in enumerate(data)
    ]
