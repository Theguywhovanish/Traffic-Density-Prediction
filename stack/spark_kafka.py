"""Direct Kafka speed layer for complete D04 events, one network tick per record."""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


EVENT = """version int, source string, step long, timestamp string,
           observations array<struct<sensor_id:int,source_sensor_id:int,station_id:bigint,
                                     flow:double,occupancy:double,speed:double>>"""


def load_identities(path, expected=269):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = [(int(r["model_sensor_id"]), int(r["source_sensor_id"]), int(r["station_id"]))
                for r in csv.DictReader(stream)]
    if ([r[0] for r in rows] != list(range(expected)) or
            any(len({r[i] for r in rows}) != expected for i in (1, 2))):
        raise ValueError("Expected a unique, ordered D04 station mapping")
    return rows


def decode_ticks(messages, identities):
    """Validate before applying a watermark so a corrupt tick cannot advance it."""
    event = messages.select(F.from_json(F.col("value").cast("string"), EVENT).alias("e")).select("e.*")
    obs = F.col("observations")
    actual = F.array_sort(F.transform(obs, lambda r: F.array(
        r.sensor_id.cast("long"), r.source_sensor_id.cast("long"), r.station_id)))
    expected = F.from_json(F.lit(json.dumps(identities)), "array<array<bigint>>")
    valid = F.forall(obs, lambda r: (
        (r.flow >= 0) & (r.flow < float("inf")) & r.occupancy.between(0, 1)
        & (r.speed > 0) & (r.speed < float("inf"))
        & (12.0 * r.flow / r.speed < float("inf"))))
    data = (event.withColumn("event_time", F.try_to_timestamp("timestamp"))
            .where((F.col("version") == 2) & (F.col("source") == "PEMS_D04")
                   & F.col("timestamp").rlike(r"(Z|[+-]\d\d:\d\d)$")
                   & (F.col("step") >= 0)
                   & (F.unix_micros("event_time") == F.col("step") * 300000000)
                   & (F.size(obs) == len(identities)) & (actual == expected) & valid))
    # The Kafka contract contains an entire network snapshot, so aggregation is
    # within a record. No partial sensor batches or cross-trigger joins are needed.
    density = F.transform(obs, lambda r: 12.0 * r.flow / r.speed)
    return data.select(
        "step", "timestamp", "event_time", F.size(obs).alias("sensor_count"),
        (F.aggregate(density, F.lit(0.0), lambda a, x: a + x) / F.size(obs)).alias("mean_density"),
        F.array_max(density).alias("max_density"),
        (F.aggregate(obs, F.lit(0.0), lambda a, r: a + r.speed) / F.size(obs)).alias("mean_speed"),
        F.lit(0).alias("synthetic_observations"))


def unique_ticks(messages, identities, delay="15 minutes"):
    return (decode_ticks(messages, identities).withWatermark("event_time", delay)
            .dropDuplicates(["step", "event_time"]))


def atomic_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(content, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def publish(output, batch_id, rows):
    """One idempotent file per Spark batch. Delayed ticks never rewind the API."""
    if not rows:
        return
    rows.sort(key=lambda row: row["step"])
    atomic_json(output / f"batch_{batch_id:012d}.json", {"batch_id": batch_id, "rows": rows})
    latest = output / "latest.json"
    if not latest.exists() or json.loads(latest.read_text(encoding="utf-8"))["step"] <= rows[-1]["step"]:
        atomic_json(latest, rows[-1])


def start(ticks, output, checkpoint, bounded=False):
    def write_batch(batch, batch_id):
        # Each Kafka trigger is bounded by maxOffsetsPerTrigger. A full action is
        # required even on a retry so Spark can commit the deduplication state.
        rows = [r.asDict() for r in batch.drop("event_time").collect()]
        publish(output, batch_id, rows)

    writer = (ticks.writeStream.queryName("d04-kafka-speed").foreachBatch(write_batch)
              .option("checkpointLocation", checkpoint))
    trigger = {"availableNow": True} if bounded else {"processingTime": "5 seconds"}
    return writer.trigger(**trigger).start()


def main():
    spark = (SparkSession.builder.appName("D04-Kafka-Speed")
             .config("spark.sql.shuffle.partitions", "2")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    ids = load_identities(os.environ["SENSOR_MAPPING_PATH"])
    topic = os.environ["KAFKA_TOPIC"]
    checkpoint = os.environ["SPEED_CHECKPOINT"]
    output = Path(os.environ["SPEED_OUTPUT"])
    delay = os.getenv("WATERMARK_DELAY", "15 minutes")
    messages = (spark.readStream.format("kafka")
                .option("kafka.bootstrap.servers", os.environ["KAFKA_BOOTSTRAP_SERVERS"])
                .option("subscribe", topic).option("startingOffsets", "earliest")
                .option("maxOffsetsPerTrigger", 100).option("failOnDataLoss", "true").load())
    query = start(unique_ticks(messages, ids, delay), output, checkpoint)
    try:
        while not query.awaitTermination(5):
            progress = query.lastProgress or {}
            atomic_json(output / "progress.json", {
                "reported_at": datetime.now(timezone.utc).isoformat(),
                "master": spark.sparkContext.master, "application_id": spark.sparkContext.applicationId,
                "query_id": str(query.id), "run_id": str(query.runId),
                "topic": topic, "checkpoint": checkpoint, "watermark_delay": delay,
                "batch_id": progress.get("batchId"), "input_rows": progress.get("numInputRows"),
                "event_time": progress.get("eventTime", {}),
                "state": progress.get("stateOperators", []),
                "sources": [s.get("description") for s in progress.get("sources", [])],
            })
    finally:
        query.stop()
        spark.stop()


if __name__ == "__main__":
    main()
