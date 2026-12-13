"""Publish historical dashboard analytics from the PEMS04 tensor."""

from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import argparse
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import SparkSession, functions as F

from spark_batch import baseline, calendar, graph_clusters, ml_challenger, publish
from spark_common import BASE, SCOPE
from traffic_density.option4 import store
from traffic_density.option4.contracts import identity, utc_now
from traffic_density.pems_ingest import PEMS_TIMEZONE, load_sensor_mapping


DATASET = "pems04"
START = datetime(2018, 1, 1, tzinfo=PEMS_TIMEZONE)
TRAIN_DAYS = 42
TICKS_PER_DAY = 288
PREVIEW_LIMIT = 200


def stage_tensor(tensor_path, mapping_path, directory):
    mapping = load_sensor_mapping(mapping_path)
    with np.load(tensor_path, allow_pickle=False) as archive:
        readings = archive["data"]
    if readings.shape != (16992, len(mapping), 3):
        raise ValueError("Expected the 59-day PEMS04 subset in the Option 4 model order")
    if not np.isfinite(readings).all():
        raise ValueError("PEMS04 subset contains non-finite observations")
    station_ids = np.array([row.station_id for row in mapping], dtype=np.int64)
    mapping_evidence = [row.mapping_evidence for row in mapping]
    first = int(START.timestamp()) // 300
    for offset in range(0, len(readings), TICKS_PER_DAY):
        block = readings[offset:offset + TICKS_PER_DAY]
        table = pa.table({
            "step": np.repeat(np.arange(first + offset, first + offset + len(block)), len(mapping)),
            "station_id": np.tile(station_ids, len(block)),
            "mapping_evidence": mapping_evidence * len(block),
            "flow": block[:, :, 0].ravel(),
            "occupancy": block[:, :, 1].ravel(),
            "speed": block[:, :, 2].ravel(),
        })
        pq.write_table(table, Path(directory) / f"day-{offset // TICKS_PER_DAY:02}.parquet")
    return first, first + len(readings) - 1, len(mapping)


def prepare_history(spark, tensor_path, mapping_path, output):
    with TemporaryDirectory(prefix="pems04-") as directory:
        first, last, sensors = stage_tensor(tensor_path, mapping_path, directory)
        rows = (spark.read.parquet(directory)
                .withColumn("namespace", F.lit(SCOPE))
                .withColumn("event_ts", F.timestamp_seconds(F.col("step") * 300))
                .withColumn("event_date", F.to_date("event_ts"))
                .withColumn("density", F.try_divide(F.lit(12) * F.col("flow"), F.col("speed")))
                .withColumn("density_observed", F.col("density").isNotNull()))
        rows.repartition(4, "event_date").write.partitionBy("event_date").parquet(output)
    return spark.read.parquet(output), first, last, sensors


def quality(rows, first, output):
    split = first + TRAIN_DAYS * TICKS_PER_DAY
    training = calendar(rows.where(F.col("step") < split))
    expected = (baseline(training)
                .select("namespace", "station_id", "weekday", "slot", "mean_density", "std_density"))
    expected.write.parquet(output + "/baseline")
    spark = rows.sparkSession
    keys = ["namespace", "station_id", "weekday", "slot"]
    scores = (calendar(rows.where(F.col("step") >= split))
              .join(spark.read.parquet(output + "/baseline"), keys)
              .withColumn("z_density", F.when(F.col("std_density") > 1e-6,
                                             (F.col("density") - F.col("mean_density")) / F.col("std_density")))
              .where(F.col("z_density").isNotNull())
              .select("namespace", "station_id", "event_ts", "event_date", "z_density"))
    scores.write.parquet(output + "/scores")
    scores = spark.read.parquet(output + "/scores")
    alerts = (scores.where(F.abs("z_density") >= 3)
              .withColumn("timestamp", F.date_format("event_ts", "yyyy-MM-dd'T'HH:mm:ssXXX")))
    alerts.write.parquet(output + "/anomalies")
    drift = (scores.groupBy("namespace", "station_id", "event_date")
             .agg(F.avg(F.abs("z_density")).alias("mean_absolute_z"), F.count("z_density").alias("n"))
             .withColumn("timestamp", F.col("event_date").cast("string"))
             .withColumn("drift", (F.col("n") >= 12) & (F.col("mean_absolute_z") >= 2)))
    drift.write.parquet(output + "/drift")
    return split, scores.count()


def publish_preview(rows, collection, run_id, fields, order):
    count = rows.count()
    preview = rows.withColumn("version", F.lit(run_id)).orderBy(*order).limit(PREVIEW_LIMIT)
    publish(preview, collection, ["namespace", "version", *fields])
    return count


def map_flags(spark, output):
    """Use the latest scored period for each layer, including periods with zero flags."""
    scores = spark.read.parquet(output + "/scores")
    latest = scores.agg(F.max("event_ts").alias("latest")).first()["latest"]
    drift = spark.read.parquet(output + "/drift")
    latest_day = drift.agg(F.max("event_date").alias("latest")).first()["latest"]

    def snapshot(scored, flagged):
        return {"station_ids": sorted({row["station_id"] for row in flagged.select("station_id").collect()}),
                "available": bool(scored.select("station_id").take(1))}

    anomalies = scores.where(F.col("event_ts") == F.lit(latest))
    day = drift.where((F.col("event_date") == F.lit(latest_day)) & (F.col("n") >= 12))
    return {
        "anomalies": snapshot(anomalies, anomalies.where(F.abs("z_density") >= 3)),
        "drift": snapshot(day, day.where("drift")),
    }


def refresh_map(spark, db):
    key = identity(SCOPE, "dashboard")
    existing = db.manifests.find_one({"_id": key})
    if existing is None:
        raise ValueError("Publish PEMS04 analytics before refreshing map flags")
    flags = map_flags(spark, f"{BASE}/runs/{existing['version']}")
    updated = db.manifests.update_one({"_id": key, "version": existing["version"]},
                                      {"$set": {"map_flags": flags}})
    if updated.matched_count != 1:
        raise RuntimeError("Active analytics version changed during the map refresh")
    print(json.dumps({kind: len(item["station_ids"]) for kind, item in flags.items()}), flush=True)


def run(spark, db, tensor_path, mapping_path):
    if SCOPE != "analytics-pems04":
        raise ValueError("PEMS04 analytics requires the analytics-pems04 data namespace")
    run_id = uuid4().hex
    output = f"{BASE}/runs/{run_id}"
    source = {"dataset": DATASET, "label": "PEMS04 · historical dataset",
              "sha256": hashlib.sha256(tensor_path.read_bytes()).hexdigest()}
    active_key = identity(SCOPE, "dashboard")
    job_ids = {kind: identity(SCOPE, run_id, kind) for kind in ("graph", "quality", "ml")}
    created = utc_now()
    for kind, job_id in job_ids.items():
        db.jobs.insert_one({"_id": job_id, "namespace": SCOPE, "kind": kind, "status": "queued",
                            "created_at": created, "version": run_id})

    def job(kind, work):
        db.jobs.update_one({"_id": job_ids[kind]}, {"$set": {"status": "running"}})
        result = work()
        db.jobs.update_one({"_id": job_ids[kind]},
                           {"$set": {"status": "done", "finished_at": utc_now()}})
        return result

    try:
        rows, first, last, sensors = prepare_history(spark, tensor_path, mapping_path, output + "/silver")
        source.update(sensor_count=sensors, from_at=START.isoformat(),
                      to_at=(START + timedelta(minutes=(last - first) * 5)).isoformat())
        db.versions.insert_one({"_id": run_id, "namespace": SCOPE, "silver": output + "/silver",
                                "source": source, "published_at": utc_now()})

        def graph():
            # The closing tick has no congestion. Choose the peak measured
            # congestion in the final complete day and publish its exact time.
            peak = (rows.where((F.col("step") > last - TICKS_PER_DAY) & (F.col("speed") < 30)
                               & (F.col("mapping_evidence") != "forced_provisional_assignment"))
                    .groupBy("step").count().orderBy(F.desc("count"), F.desc("step")).first())
            if peak is None:
                return 0, 0, None
            graph_clusters(spark, rows.where(F.col("step") == peak["step"]), output + "/graph")
            graph_time = datetime.fromtimestamp(peak["step"] * 300, PEMS_TIMEZONE).isoformat()
            members = (spark.read.parquet(output + "/graph").where(F.col("component").isNotNull())
                       .withColumn("namespace", F.lit(SCOPE)).withColumn("at", F.lit(graph_time)))
            groups = members.groupBy("component").count().where(F.col("count") >= 2)
            members = members.join(groups.select("component"), "component")
            count = publish_preview(members, "congestion_clusters", run_id, ["station_id"],
                                    [F.asc("component"), F.asc("station_id")])
            return count, groups.count(), graph_time

        def quality_report():
            split, scored = quality(rows, first, output)
            alerts = spark.read.parquet(output + "/anomalies").drop("event_ts", "event_date")
            drift = spark.read.parquet(output + "/drift").where("drift").drop("event_date")
            counts = [publish_preview(frame, collection, run_id, ["station_id", "timestamp"],
                                      [F.desc("timestamp"), F.asc("station_id")])
                      for frame, collection in ((alerts, "anomalies"), (drift, "drift"))]
            return split, scored, *counts

        def model_report():
            reports = ml_challenger(rows, output + "/ml", horizons=(3,), origin_stride=3)
            if not reports:
                raise ValueError("No MLlib training and holdout pairs")
            results = [json.loads(record) for record in reports]
            db.model_metrics.insert_one({"_id": run_id, "namespace": SCOPE, "version": run_id,
                                         "at": utc_now(), "results": results})
            return len(results)

        members, clusters, graph_time = job("graph", graph)
        split, scored, anomalies, drift = job("quality", quality_report)
        reports = job("ml", model_report)
        manifest = {"_id": active_key, "namespace": SCOPE, "version": run_id, "source": source,
                    "published_at": utc_now(), "graph_at": graph_time,
                    "holdout_from": datetime.fromtimestamp(split * 300, PEMS_TIMEZONE).isoformat(),
                    "map_flags": map_flags(spark, output),
                    "counts": {"congestion_clusters": members, "clusters": clusters, "anomalies": anomalies,
                               "drift": drift, "model_metrics": reports, "scored_observations": scored}}
        db.manifests.replace_one({"_id": active_key}, manifest, upsert=True)
        print(json.dumps(manifest), flush=True)
    except Exception as error:
        db.jobs.update_many({"_id": {"$in": list(job_ids.values())}, "status": {"$in": ["running", "queued"]}},
                            {"$set": {"status": "failed", "error": str(error)[:500]}})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tensor", nargs="?", type=Path)
    parser.add_argument("mapping", nargs="?", type=Path)
    parser.add_argument("--refresh-map", action="store_true")
    args = parser.parse_args()
    if SCOPE != "analytics-pems04":
        parser.error("PEMS04 analytics requires the analytics-pems04 data namespace")
    if not args.refresh_map and (args.tensor is None or args.mapping is None):
        parser.error("Specify a tensor and station mapping, or use --refresh-map")
    spark = SparkSession.builder.appName("PEMS04HistoricalAnalytics").getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    try:
        db = store.connect()
        if args.refresh_map:
            refresh_map(spark, db)
        else:
            run(spark, db, args.tensor, args.mapping)
    finally:
        spark.stop()
