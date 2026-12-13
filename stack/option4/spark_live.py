"""Spark application sharing one driver and two executors across the Lambda paths."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from datetime import date

from pyspark.sql import SparkSession, functions as F
from pyspark import InheritableThread

from spark_batch import publish, run_gold, run_heavy
from spark_common import BASE, KEYS, SCOPE, WATERMARK, WINDOWS, aggregate, kafka, normalize
from traffic_density.option4 import store
from traffic_density.option4.contracts import topic, utc_now


def start_streams(spark):
    raw = topic("raw")
    clean = topic("clean")
    invalid = topic("quarantine")
    trigger = {"processingTime": "60 seconds"}
    bronze = (kafka(spark, ",".join((raw, clean, invalid))).withColumn("namespace", F.get_json_object("payload", "$.namespace"))
              .where(F.col("namespace") == SCOPE).withColumn("ingest_date", F.to_date("kafka_at"))
              .writeStream.format("parquet").partitionBy("ingest_date").outputMode("append")
              .option("checkpointLocation", f"{BASE}/checkpoints/archive")
              .trigger(**trigger).start(f"{BASE}/bronze/kafka"))
    silver_path = f"{BASE}/silver/stream-observations"
    normalized = normalize(kafka(spark, raw), clean=False)
    # Create the file-source directory before starting the downstream query.
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    path = spark._jvm.org.apache.hadoop.fs.Path(silver_path)
    path.getFileSystem(conf).mkdirs(path)
    silver = (normalized.withWatermark("event_ts", WATERMARK).dropDuplicatesWithinWatermark(KEYS)
              .writeStream.format("parquet").outputMode("append")
              .option("checkpointLocation", f"{BASE}/checkpoints/stream-observations")
              .trigger(**trigger).start(silver_path))
    source = spark.readStream.schema(normalized.schema).option("maxFilesPerTrigger", 8).parquet(silver_path)
    queries = [bronze, silver]
    for minutes in WINDOWS:
        def write_window(df, batch_id):
            publish(df, "traffic_windows", ["namespace", "station_id", "minutes", "end"],
                    expire_days=7 if SCOPE == "live" else None)

        query = (aggregate(source.withWatermark("event_ts", WATERMARK), minutes)
                 .writeStream.outputMode("update").foreachBatch(write_window)
                 .option("checkpointLocation", f"{BASE}/checkpoints/window-{minutes}")
                 .trigger(**trigger).start())
        queries.append(query)
    return queries


def serve(spark, db):
    spark.sparkContext.setLocalProperty("spark.scheduler.pool", "stream")
    queries = start_streams(spark)
    sc = spark.sparkContext
    deadline = max(60, int(os.getenv("SMALL_BATCH_DEADLINE_SECONDS", "900")))
    try:
        while True:
            if any(not q.isActive for q in queries):
                raise RuntimeError("A Spark query stopped")
            status = [{"id": str(query.id), "progress": query.lastProgress} for query in queries]
            db.spark_status.replace_one({"_id": SCOPE}, {"_id": SCOPE, "at": utc_now(), "queries": status}, upsert=True)
            job = db.jobs.find_one({"namespace": SCOPE, "status": {"$in": ["queued", "running"]},
                                   "kind": {"$in": ["baseline", "backfill"]}}, sort=[("created_at", 1)])
            if job:
                attempts = job.get("attempts", 0)
                if attempts >= 3:
                    db.jobs.update_one({"_id": job["_id"]}, {"$set": {
                        "status": "failed", "error": "Exceeded Spark restart retry limit"}})
                    continue
                db.jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "running"}, "$inc": {"attempts": 1}})
                def run_request():
                    sc.setLocalProperty("spark.scheduler.pool", "batch")
                    sc.setJobGroup(job["_id"], "Versioned Gold publication", interruptOnCancel=True)
                    try:
                        run_gold(spark, db, job)
                    except Exception as exc:
                        db.jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "failed", "error": str(exc)}})
                        print(f"Gold publication failed: {exc}", flush=True)
                    else:
                        db.jobs.update_one({"_id": job["_id"]},
                                           {"$set": {"status": "done", "finished_at": utc_now()}})
                    finally:
                        sc.setLocalProperty("spark.jobGroup.id", None)

                worker = InheritableThread(target=run_request, daemon=True)
                worker.start()
                end = time.monotonic() + deadline
                while worker.is_alive():
                    worker.join(5)
                    if time.monotonic() > end or any(not query.isActive for query in queries):
                        sc.cancelJobGroup(job["_id"])
                        worker.join(20)
                        if worker.is_alive() or any(not query.isActive for query in queries):
                            raise RuntimeError("Spark must restart to recover stalled work")
                    status = [{"id": str(query.id), "progress": query.lastProgress} for query in queries]
                    db.spark_status.replace_one({"_id": SCOPE}, {"_id": SCOPE, "at": utc_now(), "queries": status},
                                                upsert=True)
            else:
                time.sleep(10)
    finally:
        for query in queries:
            query.stop()


def demo_modes(spark, directory, run_id):
    for mode in ("append", "update", "complete"):
        rows = spark.readStream.schema("station_id LONG, timestamp STRING, density DOUBLE").option(
            "maxFilesPerTrigger", 1).json(directory)
        rows = (rows.withColumn("event_ts", F.to_timestamp("timestamp"))
                .withWatermark("event_ts", WATERMARK))
        output = (rows.groupBy("station_id").count() if mode == "complete" else
                  rows.groupBy("station_id", F.window("event_ts", "15 minutes")).avg("density"))
        query = (output.writeStream.format("console").outputMode(mode).trigger(availableNow=True)
                 .option("checkpointLocation", f"{BASE}/checkpoints/{run_id}-{mode}").start())
        query.awaitTermination()


def main():
    spark = SparkSession.builder.appName("TrafficOption4").getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        command = sys.argv[1] if len(sys.argv) > 1 else "live"
        if command == "modes":
            demo_modes(spark, sys.argv[2], sys.argv[3])
        elif command == "live":
            serve(spark, store.connect())
        else:
            db = store.connect()
            request = json.loads(sys.argv[2])
            db.jobs.update_one({"_id": request["_id"]}, {"$setOnInsert": {"created_at": utc_now(), **request},
                               "$set": {"status": "running"}}, upsert=True)
            try:
                result = run_heavy(spark, db, request)
            except Exception as exc:
                db.jobs.update_one({"_id": request["_id"]}, {"$set": {"status": "failed", "error": str(exc)}})
                raise
            db.jobs.update_one({"_id": request["_id"]},
                               {"$set": {"status": "done", "result": result, "finished_at": utc_now()}})
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
