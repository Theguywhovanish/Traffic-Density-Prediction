"""Transactional serving writes for Compose (Postgres) and local D04 (SQLite)."""

from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

from traffic_density.data import estimate_density
from traffic_density.deploy.contracts import synthetic_sensors
from traffic_density.features import HORIZONS


_SCHEMA_MIGRATED = False
_SCHEMA_LOCK = threading.Lock()


def _ensure_live_columns(conn) -> None:
    """Upgrade an existing Compose database volume before serving live D04."""
    global _SCHEMA_MIGRATED
    if _SCHEMA_MIGRATED:
        return
    with _SCHEMA_LOCK:
        if _SCHEMA_MIGRATED:
            return
        with conn.cursor() as cur:
            cur.execute("ALTER TABLE observations ADD COLUMN IF NOT EXISTS model_sensor_id INTEGER")
            cur.execute("ALTER TABLE observations ADD COLUMN IF NOT EXISTS station_id BIGINT")
            cur.execute("ALTER TABLE observations ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'PEMS04'")
            cur.execute("ALTER TABLE observations ADD COLUMN IF NOT EXISTS source_file TEXT")
            cur.execute("ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS model_sensor_id INTEGER")
            cur.execute("ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS station_id BIGINT")
            cur.execute("ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS model_name TEXT NOT NULL DEFAULT 'Ridge'")
            cur.execute("UPDATE observations SET model_sensor_id=sensor_id WHERE model_sensor_id IS NULL")
            cur.execute("UPDATE forecasts SET model_sensor_id=sensor_id WHERE model_sensor_id IS NULL")
        _SCHEMA_MIGRATED = True


def db_connection():
    if path := os.getenv("D04_SQLITE_PATH"):
        from .local_db import connect
        return connect(path)

    import psycopg

    # Read queries do not leave an implicit outer transaction open; commit_tick
    # owns one explicit atomic transaction for observations and predictions.
    conn = psycopg.connect(os.getenv("DATABASE_URL", "postgresql://traffic:traffic_demo@localhost:5432/traffic"),
                           autocommit=True)
    try:
        _ensure_live_columns(conn)
    except Exception:
        conn.close()
        raise
    return conn


def previous_complete_ticks(conn, before_step: int, sensors: int,
                            count: int = 12) -> list[tuple[int, np.ndarray, str]]:
    first = max(0, before_step - count)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT step, COALESCE(model_sensor_id,sensor_id), event_time, flow, occupancy, speed
            FROM observations WHERE step >= %s AND step < %s
            ORDER BY step, COALESCE(model_sensor_id,sensor_id)
        """, (first, before_step))
        result = cur.fetchall()
    grouped: dict[int, list] = {}
    for step, model_sensor_id, event_time, flow, occ, speed in result:
        grouped.setdefault(step, []).append((model_sensor_id, event_time, flow, occ, speed))
    expected = list(range(before_step - count, before_step))
    if before_step < count or list(grouped) != expected:
        return []
    values = []
    for step in expected:
        if len(grouped[step]) != sensors or [row[0] for row in grouped[step]] != list(range(sensors)):
            return []
        timestamps = {record[1] for record in grouped[step]}
        if len(timestamps) != 1:
            return []
        values.append((step,
                       np.array([record[2:] for record in grouped[step]], dtype=np.float32),
                       str(next(iter(timestamps)))))
    return values


def commit_tick(conn, event: dict[str, Any], data: np.ndarray,
                predictions: np.ndarray | None, model_name: str = "Ridge") -> None:
    """Upsert raw events and forecasts, then verify forecasts maturing now."""
    step, stamp = event["step"], event["timestamp"]
    density = estimate_density(data[:, 0], data[:, 2])
    synthetic = synthetic_sensors(event)
    identities = {int(row["sensor_id"]): row for row in event.get("observations", [])}
    if set(identities) != set(range(data.shape[0])):
        raise ValueError("Event identities do not cover the model sensor array")
    sensor_ids = [int(identities[i].get("source_sensor_id", i)) for i in range(data.shape[0])]
    if len(set(sensor_ids)) != len(sensor_ids):
        raise ValueError("Event maps multiple model sensors to the same source sensor")
    source = str(event.get("source", "PEMS04"))
    source_file = event.get("source_file")
    rows = [
        (step, sensor_ids[i], i, identities[i].get("station_id"), source, source_file,
         stamp, float(row[0]), float(row[1]), float(row[2]), float(density[i]), i in synthetic)
        for i, row in enumerate(data)
    ]
    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO observations(step,sensor_id,model_sensor_id,station_id,source,source_file,
                                         event_time,flow,occupancy,speed,density,synthetic)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (step,sensor_id) DO UPDATE SET
                    model_sensor_id=EXCLUDED.model_sensor_id,
                    station_id=EXCLUDED.station_id,
                    source=EXCLUDED.source,
                    source_file=EXCLUDED.source_file,
                    event_time=EXCLUDED.event_time,
                    flow=EXCLUDED.flow, occupancy=EXCLUDED.occupancy,
                    speed=EXCLUDED.speed, density=EXCLUDED.density,
                    synthetic=EXCLUDED.synthetic
            """, rows)
            if predictions is not None:
                forecast_rows = [
                    (step, step + horizon, sensor_ids[sensor], sensor,
                     identities[sensor].get("station_id"), horizon * 5,
                     float(predictions[sensor, h_idx]), float(density[sensor]), model_name)
                    for h_idx, horizon in enumerate(HORIZONS)
                    for sensor in range(data.shape[0])
                ]
                cur.executemany("""
                    INSERT INTO forecasts(origin_step,target_step,sensor_id,model_sensor_id,station_id,
                                          horizon_min,predicted_density,origin_density,model_name)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (origin_step,sensor_id,horizon_min) DO UPDATE SET
                        model_sensor_id=EXCLUDED.model_sensor_id,
                        station_id=EXCLUDED.station_id,
                        predicted_density=EXCLUDED.predicted_density,
                        origin_density=EXCLUDED.origin_density,
                        model_name=EXCLUDED.model_name
                """, forecast_rows)
            cur.execute("""
                UPDATE forecasts AS p SET
                    absolute_error = CASE WHEN o.synthetic THEN NULL ELSE ABS(p.predicted_density - o.density) END
                FROM observations AS o
                WHERE p.target_step = o.step AND p.sensor_id = o.sensor_id AND o.step = %s
            """, (step,))


def rows_as_dict(cur) -> list[dict]:
    columns = [desc[0] for desc in cur.description]
    return [dict(zip(columns, row)) for row in cur.fetchall()]
