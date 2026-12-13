"""MongoDB serving and durable, idempotent publication for a whole prediction tick."""

from __future__ import annotations

import os

from .contracts import identity, namespace


def connect():
    from pymongo import MongoClient

    client = MongoClient(os.environ["MONGO_URI"], maxPoolSize=5, serverSelectionTimeoutMS=5000,
                         retryWrites=False)
    return client[os.getenv("MONGO_DATABASE", "traffic")]


def ensure_indexes(db):
    db.ticks.create_index([("namespace", 1), ("status", 1), ("step", -1)])
    db.ticks.create_index("expires_at", expireAfterSeconds=0)
    db.forecasts.create_index("expires_at", expireAfterSeconds=0)
    db.traffic_windows.create_index("expires_at", expireAfterSeconds=0)
    db.confirmed_windows.create_index("expires_at", expireAfterSeconds=0)
    db.baselines.create_index("expires_at", expireAfterSeconds=0)
    db.forecasts.create_index([("namespace", 1), ("station_id", 1), ("step", -1)])
    db.forecasts.create_index("tick_id")
    db.forecasts.create_index([("namespace", 1), ("station_id", 1), ("target_steps", 1)])
    db.traffic_windows.create_index([("namespace", 1), ("station_id", 1), ("minutes", 1), ("end", -1)])
    db.baselines.create_index([("namespace", 1), ("version", 1), ("station_id", 1), ("slot", 1)])
    db.baselines.create_index([("namespace", 1), ("version", 1), ("weekday", 1), ("slot", 1)])
    db.confirmed_windows.create_index([("namespace", 1), ("station_id", 1), ("minutes", 1), ("end", 1)])
    db.revised_actuals.create_index([("namespace", 1), ("station_id", 1), ("step", 1)])
    db.jobs.create_index([("namespace", 1), ("status", 1), ("kind", 1), ("created_at", 1)])


def last_step(db, scope):
    row = db.ticks.find_one({"namespace": scope, "status": "committed"}, {"step": 1}, sort=[("step", -1)])
    return row["step"] if row else None


def stage(db, event, clean, forecasts):
    """Freeze outputs before any sink write so retries cannot revise issued forecasts."""
    key = identity(event["namespace"], event["source"], event["step"])
    db.ticks.update_one({"_id": key}, {"$setOnInsert": {
        "namespace": event["namespace"], "source": event["source"], "step": event["step"],
        "timestamp": event["timestamp"], "status": "pending",
        "raw_observations": event["observations"], "junction_flows": event.get("junction_flows", {}),
        "clean": clean, "forecast_rows": forecasts,
    }}, upsert=True)
    return db.ticks.find_one({"_id": key})


def commit(db, tick, producer, topic):
    from pymongo import UpdateOne

    from .contracts import encoded

    if tick["status"] == "committed":
        return
    writes = [UpdateOne({"_id": item["_id"]},
                        {"$setOnInsert": {**item, "tick_id": tick["_id"]}}, upsert=True)
              for item in tick["forecast_rows"]]
    if writes:
        db.forecasts.bulk_write(writes, ordered=False)
    # The Kafka archive retains the issued forecast as well as the clean tick.
    archive = {**tick["clean"], "forecasts": tick["forecast_rows"]}
    producer.send(topic, key=f"{tick['namespace']}:D04".encode(), value=encoded(archive)).get(timeout=30)
    db.ticks.update_one({"_id": tick["_id"], "status": "pending"},
                        {"$set": {"status": "committed"}, "$unset": {"forecast_rows": ""}})


def current_baseline(db):
    return db.manifests.find_one({"_id": identity(namespace(), "gold")}) or {}
