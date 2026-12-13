"""FastAPI serving layer over persisted forecasts and Spark materialized views."""

from __future__ import annotations

import json
import os
import csv
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from traffic_density.deploy.geography import coordinate_summary, load_sensor_coordinates
from traffic_density.deploy.storage import db_connection, rows_as_dict
from traffic_density.pems_ingest import load_sensor_mapping

app = FastAPI(title="PeMS D04 Live Traffic Density", version="1.1.0")
SHARED = Path(os.getenv("SHARED_DIR", "/shared"))
SPEED_OUTPUT = Path(os.getenv("SPEED_OUTPUT", SHARED / "speed_output"))
DASHBOARD = Path(os.getenv("DASHBOARD_PATH", "/app/stack/dashboard.html"))
DISTANCE = Path(os.getenv("DISTANCE_PATH", "/app/data/raw/distance.csv"))
COORDINATES = Path(os.getenv("COORDINATES_PATH", "/app/data/geo/sensor_coordinates.csv"))
SENSOR_MAPPING_PATH = Path(os.getenv("SENSOR_MAPPING_PATH", "/app/data/geo/d04_269_sensor_mapping.csv"))
EXPECTED_SENSORS = int(os.getenv("EXPECTED_SENSORS", "269"))
INGEST_STATUS = SHARED / "pems_ingest_status.json"
CRAWLER_STATUS = SHARED / "pems_crawler_status.json"
LOCAL = bool(os.getenv("D04_SQLITE_PATH"))
SUPPORTED_DENSITY_HORIZONS = (15, 30, 60)
ACTIVE_MODEL = "STID Hybrid" if os.getenv("MODEL_PATH", "").endswith(".npz") else "Ridge"


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def latest_speed_snapshot() -> dict | None:
    if os.getenv("SPEED_OUTPUT"):
        return read_json(SPEED_OUTPUT / "latest.json") or None
    files = sorted(SPEED_OUTPUT.glob("batch_*.json"))
    if not files:
        return None
    content = json.loads(files[-1].read_text(encoding="utf-8"))
    rows = content.get("rows", [])
    return max(rows, key=lambda item: item["step"]) if rows else None


@lru_cache(maxsize=1)
def sensor_mapping() -> list[dict]:
    return [
        {"model_sensor_id": row.model_sensor_id,
         "source_sensor_id": row.source_sensor_id,
         "station_id": row.station_id,
         "mapping_evidence": row.mapping_evidence}
        for row in load_sensor_mapping(SENSOR_MAPPING_PATH, expected_sensors=EXPECTED_SENSORS)
    ]


def active_sensor_ids() -> set[int]:
    return {row["source_sensor_id"] for row in sensor_mapping()}


def require_active_sensor(sensor_id: int) -> None:
    if sensor_id not in active_sensor_ids():
        raise HTTPException(404, "Sensor ID is not included in the active D04 model")


@lru_cache(maxsize=1)
def sensor_edges() -> list[dict]:
    """Load the benchmark's graph edges; these are not geographic coordinates."""
    if not DISTANCE.exists():
        raise HTTPException(status_code=503, detail="Sensor graph file is unavailable")
    source_ids = [row["source_sensor_id"] for row in sensor_mapping()]
    with DISTANCE.open(newline="", encoding="utf-8") as fp:
        return [
            {"from": source_ids[int(row["from"])], "to": source_ids[int(row["to"])],
             "cost": float(row["cost"])}
            for row in csv.DictReader(fp)
            if 0 <= int(row["from"]) < len(source_ids)
            and 0 <= int(row["to"]) < len(source_ids)
        ]


@lru_cache(maxsize=1)
def sensor_coordinates() -> list[dict]:
    """Read a sensor-ID crosswalk; coordinates are never inferred by row order."""
    mapping_by_source = {row["source_sensor_id"]: row for row in sensor_mapping()}
    rows = load_sensor_coordinates(COORDINATES)
    selected = []
    for row in rows:
        mapping = mapping_by_source.get(row["sensor_id"])
        if mapping is not None:
            selected.append({**row, "station_id": mapping["station_id"],
                         "model_sensor_id": mapping["model_sensor_id"],
                         "mapping_evidence": mapping["mapping_evidence"]})
    return selected


def load_batch_baseline(sensor: int, weekday: int, hour: int) -> dict | None:
    directory = SHARED / "batch_output/seasonal"
    for path in directory.glob("part-*.json"):
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                row = json.loads(line)
                if row["sensor_id"] == sensor and row["day_of_week"] == weekday and row["hour"] == hour:
                    return row
    return None


@app.get("/")
def home():
    return FileResponse(DASHBOARD)


@app.get("/health")
def health():
    try:
        with db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return {"status": "ok", "postgres": not LOCAL, "database": "sqlite" if LOCAL else "postgres"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {type(exc).__name__}")


@app.get("/api/status")
def status():
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM observations WHERE station_id IS NOT NULL")
            (obs_count,) = cur.fetchone()
            cur.execute("""
                SELECT step,event_time,received_at,source,source_file
                FROM observations WHERE station_id IS NOT NULL
                ORDER BY step DESC LIMIT 1
            """)
            latest = cur.fetchone()
            if latest is None:
                latest_step = latest_event_time = last_received_at = source = source_file = None
            else:
                latest_step, latest_event_time, last_received_at, source, source_file = latest
            cur.execute("""
                SELECT COUNT(*) FROM observations
                WHERE station_id IS NOT NULL AND step=%s
            """, (latest_step,))
            (latest_sensor_count,) = cur.fetchone()
            cur.execute("""
                SELECT COUNT(*), COUNT(absolute_error) FROM forecasts
                WHERE station_id IS NOT NULL AND model_name=%s
            """, (ACTIVE_MODEL,))
            total, verified = cur.fetchone()
    return {
        "model": ACTIVE_MODEL,
        "runtime": "local" if LOCAL else "compose",
        "analytics_enabled": bool(os.getenv("MONGO_URI")),
        "crawler_status": read_json(CRAWLER_STATUS),
        "dataset": "PEMS D04", "source": source or "PEMS_D04",
        "target": "estimated_density_veh_per_mile",
        "expected_sensors": EXPECTED_SENSORS,
        "provisional_mapping_sensors": sum(
            row["mapping_evidence"] == "forced_provisional_assignment"
            for row in sensor_mapping()
        ),
        "sensor_ids": sorted(active_sensor_ids()),
        "sensor_observations": obs_count, "last_step": latest_step,
        "latest_tick_sensor_count": latest_sensor_count,
        "last_source_file": source_file,
        "last_event_time": latest_event_time, "last_received_at": last_received_at,
        "forecasts": total, "verified_forecasts": verified,
        "batch_ready": (SHARED / "batch_output/seasonal/_SUCCESS").exists(),
        "spark_speed_latest": latest_speed_snapshot(),
        "spark_stream": read_json(SPEED_OUTPUT / "progress.json"),
        "ingest_status": read_json(INGEST_STATUS),
    }


@app.get("/api/analytics/{sensor_id}")
def analytics(sensor_id: int):
    require_active_sensor(sensor_id)
    if not os.getenv("MONGO_URI"):
        raise HTTPException(503, "MongoDB analytics are disabled")
    from pymongo.errors import PyMongoError
    from traffic_density.deploy.analytics import database, read_analytics

    try:
        return read_analytics(database(), sensor_id)
    except PyMongoError as exc:
        raise HTTPException(503, "MongoDB analytics are unavailable") from exc


@app.get("/api/network")
def network():
    """Latest detector readings plus the available sensor graph topology."""
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT step,event_time FROM observations WHERE station_id IS NOT NULL
                ORDER BY step DESC LIMIT 1
            """)
            latest = cur.fetchone()
            if latest is None:
                return {"step": None, "event_time": None, "nodes": [], "edges": sensor_edges()}
            step, event_time = latest
            cur.execute("""
                SELECT sensor_id, model_sensor_id, station_id, source, source_file,
                       flow, occupancy, speed, density, synthetic
                FROM observations WHERE step=%s AND station_id IS NOT NULL ORDER BY sensor_id
            """, (step,))
            nodes = rows_as_dict(cur)
    return {"step": step, "event_time": event_time, "nodes": nodes,
            "edges": sensor_edges()}


@app.get("/api/geo/network")
def geographic_network(horizon_min: int = Query(15, ge=5, le=60)):
    """Join the latest D04 tick and density forecasts to mapped sensor coordinates."""
    if horizon_min % 5:
        raise HTTPException(422, detail="horizon_min must be a multiple of 5")
    try:
        coordinates = sensor_coordinates()
    except FileNotFoundError as exc:
        raise HTTPException(503, detail="Sensor coordinate crosswalk is unavailable") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(503, detail=f"Sensor coordinate crosswalk is invalid: {exc}") from exc

    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT step,event_time,received_at,source,source_file
                FROM observations WHERE station_id IS NOT NULL ORDER BY step DESC LIMIT 1
            """)
            latest = cur.fetchone()
            observations = {}
            forecasts = {}
            if latest is not None:
                step, event_time, received_at, source, source_file = latest
                cur.execute("""
                    SELECT sensor_id,model_sensor_id,station_id,source,source_file,
                           flow,occupancy,speed,density,synthetic
                    FROM observations WHERE step=%s AND station_id IS NOT NULL ORDER BY sensor_id
                """, (step,))
                observations = {row["sensor_id"]: row for row in rows_as_dict(cur)}
                if horizon_min in SUPPORTED_DENSITY_HORIZONS:
                    cur.execute("""
                        SELECT sensor_id,target_step,predicted_density
                        FROM forecasts WHERE origin_step=%s AND horizon_min=%s
                          AND station_id IS NOT NULL AND model_name=%s
                        ORDER BY sensor_id
                    """, (step, horizon_min, ACTIVE_MODEL))
                    forecasts = {row["sensor_id"]: row for row in rows_as_dict(cur)}
            else:
                step = event_time = received_at = source = source_file = None

    nodes = []
    for coordinate in coordinates:
        sensor_id = coordinate["sensor_id"]
        observation = observations.get(sensor_id)
        forecast = forecasts.get(sensor_id)
        node = {
            **coordinate,
            "telemetry_available": observation is not None,
            "telemetry_status": "available" if observation is not None else "no_telemetry",
            "quality_status": "observed_feed" if observation is not None else "no_telemetry",
            "quality_provenance_available": False,
            "flow": observation.get("flow") if observation else None,
            "occupancy": observation.get("occupancy") if observation else None,
            "speed": observation.get("speed") if observation else None,
            "density": observation.get("density") if observation else None,
            "synthetic": observation.get("synthetic") if observation else None,
            "forecast": None,
        }
        if forecast is not None:
            target_time = None
            try:
                source_time = datetime.fromisoformat(str(event_time).replace("Z", "+00:00"))
                target_time = (source_time + timedelta(minutes=horizon_min)).isoformat()
            except (TypeError, ValueError):
                pass
            node["forecast"] = {
                "metric": "density",
                "value": forecast["predicted_density"],
                "origin_step": step,
                "target_step": forecast["target_step"],
                "horizon_min": horizon_min,
                "target_time": target_time,
            }
        nodes.append(node)

    summary = coordinate_summary(coordinates, sensor_count=EXPECTED_SENSORS)
    sensors_with_telemetry = sum(node["telemetry_available"] for node in nodes)
    summary["mapped_sensors_with_telemetry"] = sensors_with_telemetry
    summary["mapped_sensors_without_telemetry"] = len(nodes) - sensors_with_telemetry
    summary["sensors_with_telemetry"] = len(observations)
    summary["sensors_without_telemetry"] = summary["total_sensors"] - len(observations)
    return {
        "step": step,
        "event_time": event_time,
        "last_received_at": received_at,
        "source": source,
        "source_file": source_file,
        "expected_sensors": EXPECTED_SENSORS,
        "latest_tick_sensor_count": len(observations),
        "nodes": nodes,
        "summary": summary,
        "coordinate_status": "candidate_crosswalk",
        "forecast_capability": {
            "metrics": ["density"],
            "horizons_min": list(SUPPORTED_DENSITY_HORIZONS),
            "requested_horizon_min": horizon_min,
            "available_for_requested_horizon": horizon_min in SUPPORTED_DENSITY_HORIZONS,
        },
    }


@app.get("/api/metrics")
def metrics():
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT horizon_min, COUNT(*) AS n,
                       ROUND(CAST(AVG(absolute_error) AS NUMERIC), 4) AS mae
                FROM forecasts WHERE absolute_error IS NOT NULL AND station_id IS NOT NULL
                  AND model_name=%s
                GROUP BY horizon_min ORDER BY horizon_min
            """, (ACTIVE_MODEL,))
            return {"online_metrics": rows_as_dict(cur)}


@app.get("/api/forecasts/{sensor_id}")
def forecasts(sensor_id: int, limit: int = Query(12, ge=1, le=300)):
    require_active_sensor(sensor_id)
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT origin_step,target_step,sensor_id,horizon_min,model_name,
                       predicted_density,origin_density,absolute_error
                FROM forecasts WHERE sensor_id=%s AND station_id IS NOT NULL AND model_name=%s
                ORDER BY origin_step DESC,horizon_min LIMIT %s
            """, (sensor_id, ACTIVE_MODEL, limit))
            return {"sensor_id": sensor_id, "forecasts": rows_as_dict(cur)}


@app.get("/api/observations/{sensor_id}")
def observations(sensor_id: int, limit: int = Query(48, ge=1, le=500)):
    require_active_sensor(sensor_id)
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT step,event_time,flow,occupancy,speed,density,synthetic
                FROM observations WHERE sensor_id=%s AND station_id IS NOT NULL
                ORDER BY step DESC LIMIT %s
            """, (sensor_id, limit))
            return {"sensor_id": sensor_id, "observations": rows_as_dict(cur)}


@app.get("/api/reconciliation/{sensor_id}")
def reconciliation(sensor_id: int):
    require_active_sensor(sensor_id)
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT step,event_time,density FROM observations
                WHERE sensor_id=%s AND station_id IS NOT NULL ORDER BY step DESC LIMIT 1
            """, (sensor_id,))
            result = cur.fetchone()
    if result is None:
        return {"sensor_id": sensor_id, "status": "waiting_for_stream"}
    step, timestamp, observed = result
    event_datetime = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
    baseline = load_batch_baseline(sensor_id, event_datetime.weekday(), event_datetime.hour)
    if baseline is None:
        return {"sensor_id": sensor_id, "step": step, "event_time": timestamp,
                "observed_density": observed, "status": "waiting_for_batch"}
    historical = float(baseline["historical_mean_density"])
    return {"sensor_id": sensor_id, "step": step, "event_time": timestamp,
            "observed_density": observed, "historical_mean_density": historical,
            "density_delta": round(observed - historical, 4),
            "history_count": baseline["sample_count"], "status": "ready"}
