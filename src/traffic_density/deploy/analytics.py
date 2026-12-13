"""Materialize Spark training profiles and live network summaries in MongoDB."""

from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import time

LOG = logging.getLogger("stack.analytics")


@lru_cache(maxsize=1)
def database():
    from pymongo import MongoClient

    client = MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=3000,
                         connectTimeoutMS=3000, socketTimeoutMS=5000)
    return client.get_default_database()


def publish_profiles(db, report, expected=269):
    manifest = report["manifest"]
    profiles = report["profiles"]
    version = manifest["run_id"]
    ids = {p["sensor_id"] for p in profiles}
    if (len(ids) != expected or len(profiles) != expected or manifest["sensors"] != expected
            or len(manifest["feature_columns"]) != 26 or manifest["split"] != "train"
            or sum(p["rows"] for p in profiles) != manifest["feature_rows"]):
        raise ValueError("Invalid Spark training profile report")
    # Publish the pointer last, so an interrupted write cannot expose a partial run.
    for profile in profiles:
        key = f"{version}:{profile['sensor_id']}"
        db.sensor_profiles.replace_one({"_id": key}, {**profile, "run_id": version},
                                       upsert=True)
    db.manifests.replace_one({"_id": "active"}, manifest, upsert=True)


def publish_batch(db, batch, expected=269):
    for row in batch["rows"]:
        if row["sensor_count"] != expected:
            continue  # Exclude old 307-sensor replay batches in shared volumes.
        db.network_ticks.replace_one({"_id": int(row["step"])}, row, upsert=True)


def sync(db, shared, expected=269):
    report = shared / "features/report.json"
    if report.is_file():
        payload = json.loads(report.read_text(encoding="utf-8"))
        active = db.manifests.find_one({"_id": "active"})
        if not active or active["run_id"] != payload["manifest"]["run_id"]:
            publish_profiles(db, payload, expected)
    output = Path(os.getenv("SPEED_OUTPUT", shared / "speed_output"))
    # The bridge and native Kafka queries have independent Spark batch sequences.
    key = "stream" if output == shared / "speed_output" else f"stream:{output.name}"
    state = db.manifests.find_one({"_id": key}) or {}
    for path in sorted(output.glob("batch_*.json")):
        if path.name <= state.get("filename", ""):
            continue
        publish_batch(db, json.loads(path.read_text(encoding="utf-8")), expected)
        db.manifests.replace_one({"_id": key}, {"filename": path.name}, upsert=True)


def read_analytics(db, sensor_id):
    active = db.manifests.find_one({"_id": "active"}, {"_id": 0})
    latest = db.network_ticks.find_one({}, {"_id": 0}, sort=[("_id", -1)])
    profile = None
    if active:
        key = f"{active['run_id']}:{sensor_id}"
        profile = db.sensor_profiles.find_one({"_id": key}, {"_id": 0})
    return {"manifest": active, "sensor": profile, "latest_network": latest}


def run():
    from pymongo.errors import PyMongoError

    db = database()
    shared = Path(os.getenv("SHARED_DIR", "/shared"))
    while True:
        try:
            sync(db, shared, int(os.getenv("EXPECTED_SENSORS", "269")))
        except (PyMongoError, OSError, ValueError, KeyError):
            LOG.exception("Analytics sync failed. Retrying from the last completed write")
        time.sleep(5)
