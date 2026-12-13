"""Read committed MongoDB results for the geographic dashboard."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from traffic_density.deploy.geography import load_sensor_coordinates
from traffic_density.pems_ingest import PEMS_TIMEZONE, load_sensor_mapping
from . import store
from .contracts import HORIZONS, METRICS, identity, namespace


app = FastAPI(title="PeMS D04 Lambda")
SCOPE = namespace()


@lru_cache(maxsize=1)
def database():
    return store.connect()


@lru_cache(maxsize=1)
def sensors():
    return {row.station_id: row for row in load_sensor_mapping(os.environ["SENSOR_MAPPING_PATH"])}


@lru_cache(maxsize=1)
def coordinates():
    path = Path(os.environ["COORDINATES_PATH"])
    if not path.is_file():
        return {}
    matched = {row.source_sensor_id: row for row in sensors().values()}
    result = {}
    for row in load_sensor_coordinates(path):
        station = matched.get(row["sensor_id"])
        if (station and row.get("station_id") == station.station_id and row.get("location_method") != "estimated"
                and station.mapping_evidence != "forced_provisional_assignment"):
            result[station.station_id] = {"latitude": row["latitude"], "longitude": row["longitude"]}
    return result


@lru_cache(maxsize=1)
def station_names():
    path = Path(os.getenv("STATION_NAMES_PATH", "/app/stack/option4/station_names.csv"))
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["station_id"]): row["name"] for row in csv.DictReader(stream) if row["name"]}


@app.get("/")
def home():
    return FileResponse(os.getenv("DASHBOARD_PATH", "/app/stack/option4/dashboard.html"))


@app.get("/health")
def health():
    database().command("ping")
    return {"status": "ok"}


def latest_tick(db):
    return db.ticks.find_one({"namespace": SCOPE, "status": "committed"}, {"forecast_rows": 0},
                             sort=[("step", -1)])


def step_timestamp(step):
    return datetime.fromtimestamp(step * 300, timezone.utc).isoformat()


def committed_ticks(db, first, last, observations=False):
    projection = {"step": 1, "clean.ingested_at": 1}
    if observations:
        projection["clean.observations"] = 1
    return {row["step"]: row for row in db.ticks.find(
        {"namespace": SCOPE, "status": "committed", "step": {"$gte": first, "$lte": last}}, projection)}


def observation_values(row):
    return {metric: row.get(metric) if row.get(metric + "_observed") else None for metric in METRICS}


def latest_predictions(db, ticks, deadlines, *, station_id=None):
    """Choose the last forecast issued before the cutoff for each target/station."""
    ids = [row["_id"] for row in ticks.values()]
    if not ids or not deadlines:
        return {}
    query = {"namespace": SCOPE, "tick_id": {"$in": ids}, "target_steps": {"$in": list(deadlines)}}
    if station_id is not None:
        query["station_id"] = station_id
    selected = {}
    for row in db.forecasts.find(query, {"_id": 0, "step": 1, "station_id": 1,
                                        "target_steps": 1, "horizons": 1, "created_at": 1}):
        issued = datetime.fromisoformat(row["created_at"])
        for step, values in zip(row["target_steps"], row["horizons"]):
            if step not in deadlines or issued >= deadlines[step]:
                continue
            key = (step, row["station_id"])
            rank = (issued, row["step"])
            if key not in selected or rank > selected[key][0]:
                selected[key] = (rank, {
                    "issued_at": row["created_at"], "origin_at": step_timestamp(row["step"]),
                    "metrics": {metric: values.get(metric) for metric in METRICS},
                })
    return {key: value for key, (_, value) in selected.items()}


def confirmed_window(db, match):
    for row in db.confirmed_windows.find(match, {"_id": 0}):
        version = db.versions.find_one({"_id": row["version"]}, {"published_at": 1})
        if not version:
            continue
        yield row, version["published_at"]


def reconciliation(db, station, end):
    match = {"namespace": SCOPE, "station_id": station, "minutes": 30, "end": end}
    confirmed = max(confirmed_window(db, match), key=lambda row: row[1], default=None)
    if confirmed:
        return {"status": "batch_confirmed", **confirmed[0]}
    speed = db.traffic_windows.find_one(match, {"_id": 0})
    return {"status": "speed_provisional", **speed} if speed else {"status": "missing"}


@app.get("/api/network")
def network(horizon: int = Query(15, ge=0, le=60), metric: str = "density",
            view: Literal["origin", "forecast", "last_observed"] = "origin"):
    if horizon % 5 or metric not in METRICS or (view == "origin" and horizon == 0):
        raise HTTPException(422, "Select a supported metric and five-minute horizon")
    db = database()
    tick = latest_tick(db)
    records = {}
    issued = {}
    target = None
    if view == "forecast":
        now = datetime.now(timezone.utc)
        target = int(now.timestamp() // 300) + horizon // 5
        origins = committed_ticks(db, target - max(HORIZONS), target - 1)
        issued = {station: row for (_, station), row in latest_predictions(db, origins, {target: now}).items()}
    elif view == "last_observed" and tick:
        target = tick["step"] - 3
        observed = committed_ticks(db, target, target, observations=True).get(target)
        if observed:
            records = {row["station_id"]: row for row in observed["clean"]["observations"]}
    elif view == "origin" and tick:
        records = {row["station_id"]: row for row in tick["clean"]["observations"]}
        rows = db.forecasts.find({"namespace": SCOPE, "step": tick["step"], "tick_id": tick["_id"]})
        for row in rows:
            issued[row["station_id"]] = next(item[metric] for item in row["horizons"] if item["minutes"] == horizon)
    nodes = []
    for station_id, mapping in sensors().items():
        row = records.get(station_id, {})
        value = row.get(metric)
        forecast = issued.get(station_id)
        if view == "last_observed":
            values = observation_values(row)
            value = values[metric]
        elif view == "forecast":
            values = forecast["metrics"] if forecast else dict.fromkeys(METRICS)
        nodes.append({
            "station_id": station_id, "mapping_evidence": mapping.mapping_evidence,
            "name": station_names().get(station_id),
            "coordinate": coordinates().get(station_id),
            "value": value, "observed": row.get(metric + "_observed", False),
            "method": row.get(metric + "_method"),
            "forecast": values[metric] if view == "forecast" else forecast,
            **({"metrics": values, "issued_at": forecast["issued_at"] if view == "forecast" and forecast else None}
               if view != "origin" else {}),
        })
    status = db.spark_status.find_one({"_id": SCOPE}, {"_id": 0, "at": 1})
    return {
        "namespace": SCOPE, "timestamp": tick["timestamp"] if tick else None,
        "received_at": tick["clean"]["ingested_at"] if tick else None,
        "source_file": tick["clean"]["file_id"] if tick else None,
        "model_ready": bool(tick and tick["clean"]["ready"]), "spark": status,
        "baseline": store.current_baseline(db).get("version"), "horizons": [h * 5 for h in HORIZONS], "nodes": nodes,
        "target_at": step_timestamp(target) if target is not None else None,
    }


@app.get("/api/sensors/{station_id}/history")
def station_history(station_id: int, limit: int = Query(12, ge=1, le=60)):
    if station_id not in sensors():
        raise HTTPException(404, "Station outside configured D04 crosswalk")
    db = database()
    now = datetime.now(timezone.utc)
    last = int(now.timestamp() // 300)
    first = last - limit + 1
    ticks = committed_ticks(db, first, last, observations=True)
    origins = committed_ticks(db, first - max(HORIZONS), last - 1)
    deadlines = {}
    observed = {}
    revisions = {}
    candidates = list(db.revised_actuals.find(
        {"namespace": SCOPE, "station_id": station_id, "step": {"$gte": first, "$lte": last}},
        {"_id": 0}))
    versions = {row["_id"]: row["published_at"] for row in db.versions.find(
        {"_id": {"$in": list({row["version"] for row in candidates})}}, {"published_at": 1})}
    for row in candidates:
        published = versions.get(row["version"])
        if published and published > revisions.get(row["step"], ("", {}))[0]:
            revisions[row["step"]] = (published, row)
    for step in range(first, last + 1):
        tick = ticks.get(step)
        row = next((r for r in (tick or {}).get("clean", {}).get("observations", [])
                    if r["station_id"] == station_id), {})
        revision = revisions.get(step, ("", {}))[1]
        actual = observation_values(revision or row)
        first_receipt = (tick["clean"].get("ingested_at")
                         if tick and any(value is not None for value in observation_values(row).values()) else None)
        revised_receipt = revision.get("ingested_at")
        arrival_times = [datetime.fromisoformat(value) for value in (first_receipt, revised_receipt) if value]
        target_at = datetime.fromtimestamp(step * 300, timezone.utc)
        deadlines[step] = min([now, target_at, *arrival_times])
        receipt = revised_receipt or first_receipt
        observed[step] = (actual, receipt)
    predictions = latest_predictions(db, origins, deadlines, station_id=station_id)
    return {"rows": [{"target_at": step_timestamp(step), "forecast": predictions.get((step, station_id)),
                      "observed": observed[step][0], "received_at": observed[step][1]}
                     for step in range(last, first - 1, -1)]}


@app.get("/api/sensors/{station_id}")
def inspection(station_id: int, limit: int = Query(12, ge=1, le=60)):
    if station_id not in sensors():
        raise HTTPException(404, "Station outside configured D04 crosswalk")
    db = database()
    tick = latest_tick(db)
    if tick is None:
        return {"forecasts": [], "observation": None, "baseline": None, "window": {"status": "missing"}}
    stamp = datetime.fromisoformat(tick["timestamp"])
    local = stamp.astimezone(PEMS_TIMEZONE)
    slot = local.hour * 12 + local.minute // 5
    manifest = store.current_baseline(db)
    if manifest.get("cutoff", "") > tick["timestamp"]:
        manifest = db.versions.find_one({"namespace": SCOPE, "baseline": True, "retired_at": {"$exists": False},
                                         "cutoff": {"$lte": tick["timestamp"]}},
                                        sort=[("cutoff", -1), ("published_at", -1)]) or {}
    baseline = db.baselines.find_one({"namespace": SCOPE, "version": manifest.get("version"),
                                     "station_id": station_id, "weekday": local.weekday(), "slot": slot}, {"_id": 0})
    origin_rows = list(db.forecasts.find({"namespace": SCOPE, "station_id": station_id, "step": {"$lte": tick["step"]}},
                                        {"_id": 0}).sort("step", -1).limit(limit))
    target_steps = {step for row in origin_rows for step in row["target_steps"]}
    actuals = {}
    for item in db.ticks.find({"namespace": SCOPE, "step": {"$in": sorted(target_steps)}, "status": "committed"},
                              {"step": 1, "_id": 0, "clean.observations": 1}).batch_size(4):
        row = next((r for r in item["clean"]["observations"] if r["station_id"] == station_id), None)
        if row:
            actuals[item["step"]] = row
    revisions = list(db.revised_actuals.find({"namespace": SCOPE, "station_id": station_id,
                                              "step": {"$in": sorted(target_steps)}}))
    versions = {row["_id"]: row["published_at"] for row in db.versions.find(
        {"_id": {"$in": sorted({row["version"] for row in revisions})}}, {"published_at": 1})}
    for actual in revisions:
        published = versions.get(actual["version"])
        current = actuals.get(actual["step"], {})
        if published and current.get("published_at", "") <= published:
            actuals[actual["step"]] = {**actual, "published_at": published}
    committed_ids = {row["_id"] for row in db.ticks.find(
        {"_id": {"$in": [row["tick_id"] for row in origin_rows]}, "status": "committed"}, {"_id": 1})}
    origin_rows = [row for row in origin_rows if row["tick_id"] in committed_ids]
    for origin in origin_rows:
        for offset, prediction in zip(origin["target_steps"], origin["horizons"]):
            actual = actuals.get(offset, {})
            prediction["absolute_error"] = {
                m: abs(actual[m] - prediction[m]) if actual.get(m + "_observed") else None for m in METRICS
            }
    end = stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "forecasts": origin_rows,
        "observation": next((row for row in tick["clean"]["observations"] if row["station_id"] == station_id), None),
        "baseline": baseline, "window": reconciliation(db, station_id, end),
    }


@app.get("/api/analytics/map")
def analytics_map():
    manifest = database().manifests.find_one(
        {"_id": identity("analytics-pems04", "dashboard")}, {"map_flags": 1, "_id": 0})
    return {"map_flags": (manifest or {}).get("map_flags", {})}


@app.get("/api/analytics")
def analytics(limit: int = Query(40, ge=1, le=100)):
    db = database()
    historical_scope = "analytics-pems04"
    historical = db.manifests.find_one({"_id": identity(historical_scope, "dashboard")})
    if historical:
        match = {"namespace": historical_scope, "version": historical["version"]}
        jobs = {row["kind"]: row for row in db.jobs.find(
            match, {"_id": 0, "kind": 1, "status": 1, "error": 1, "finished_at": 1})}
        return {
            "source": historical["source"], "counts": historical["counts"],
            "graph_at": historical["graph_at"], "holdout_from": historical["holdout_from"],
            "jobs": jobs, "history_ready": True, "baseline_ready": True,
            "model_metrics": list(db.model_metrics.find(match, {"_id": 0}).limit(1)),
            "congestion_clusters": list(db.congestion_clusters.find(match, {"_id": 0})
                                        .sort([("component", 1), ("station_id", 1)]).limit(limit)),
            "anomalies": list(db.anomalies.find(match, {"_id": 0})
                              .sort([("timestamp", -1), ("station_id", 1)]).limit(limit)),
            "drift": list(db.drift.find(match, {"_id": 0})
                          .sort([("timestamp", -1), ("station_id", 1)]).limit(limit)),
        }
    active = store.current_baseline(db)
    jobs = {}
    for kind in ("graph", "quality", "ml"):
        job = db.jobs.find_one({"namespace": SCOPE, "kind": kind},
                               {"_id": 0, "status": 1, "error": 1, "finished_at": 1},
                               sort=[("created_at", -1), ("_id", -1)])
        jobs[kind] = job or {"status": "not_run"}
    return {
        "jobs": jobs,
        "baseline_ready": bool(active.get("baseline")),
        "history_ready": db.versions.find_one({"namespace": SCOPE}, {"_id": 1}) is not None,
        "model_metrics": list(db.model_metrics.find({"namespace": SCOPE}, {"_id": 0}).sort("at", -1).limit(1)),
        "congestion_clusters": list(db.congestion_clusters.find({"namespace": SCOPE}, {"_id": 0})
                                    .sort("at", -1).limit(limit)),
        "anomalies": list(db.anomalies.find({"namespace": SCOPE}, {"_id": 0}).sort("timestamp", -1).limit(limit)),
        "drift": list(db.drift.find({"namespace": SCOPE, "drift": True}, {"_id": 0})
                      .sort("timestamp", -1).limit(limit)),
    }
