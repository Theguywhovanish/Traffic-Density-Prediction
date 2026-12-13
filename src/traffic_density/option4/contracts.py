from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone


METRICS = ("flow", "occupancy", "speed", "density")
HORIZONS = tuple(range(1, 13))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def encoded(value: dict) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def identity(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def mapping_digest(mapping) -> str:
    return identity(*(tuple(getattr(row, field) for field in (
        "model_sensor_id", "source_sensor_id", "station_id", "mapping_evidence"
    )) for row in mapping))


def topic(kind: str) -> str:
    suffix = {"raw": "raw.ticks", "clean": "clean.ticks", "quarantine": "quarantine"}[kind]
    prefix = "traffic" if namespace() == "live" else "traffic.replay"
    return os.getenv(kind.upper() + "_TOPIC", f"{prefix}.{suffix}")


def namespace() -> str:
    scope = os.getenv("TRAFFIC_NAMESPACE", "live")
    if not scope or len(scope) > 64 or not scope.isascii() or not scope[0].isalnum() or any(
            not (char.isalnum() or char in "_-") for char in scope):
        raise ValueError("TRAFFIC_NAMESPACE must be a short data namespace")
    return scope
