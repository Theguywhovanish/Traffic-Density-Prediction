"""Shared Spark schema, quality rules and event-time windows."""

from __future__ import annotations

import os

from pyspark.sql import functions as F, types as T

from traffic_density.option4.contracts import namespace


METRICS = ("flow", "occupancy", "speed", "density")
ROOT = os.getenv("LAKE_ROOT", "hdfs://namenode:8020/traffic")
SCOPE = namespace()
BASE = f"{ROOT}/{SCOPE}"
WINDOWS = (15, 30, 60)
KEYS = ["namespace", "station_id", "event_ts"]
WATERMARK = os.getenv("WATERMARK", "15 minutes")

OBS = T.StructType(
    [T.StructField("station_id", T.LongType()), T.StructField("source_sensor_id", T.IntegerType()),
     T.StructField("mapping_evidence", T.StringType())]
    + [T.StructField(name, T.DoubleType()) for name in METRICS]
    + [T.StructField(name + "_observed", T.BooleanType()) for name in METRICS]
    + [T.StructField(name + "_method", T.StringType()) for name in METRICS]
)
EVENT = T.StructType(
    [T.StructField(key, T.StringType()) for key in (
        "namespace", "source", "timestamp", "ingested_at", "available_at", "mapping_hash",
        "checksum", "topology_version", "cleaner_version")]
    + [T.StructField("version", T.IntegerType()), T.StructField("revision", T.IntegerType()),
       T.StructField("step", T.LongType()), T.StructField("observations", T.ArrayType(OBS))]
)


def normalize(payloads, clean):
    parsed = payloads.select(F.from_json("payload", EVENT).alias("event")).select("event.*")
    events = (
        parsed.withColumn("event_ts", F.expr("try_to_timestamp(timestamp)"))
        .withColumn("ingest_ts", F.expr("try_to_timestamp(ingested_at)"))
        .where((F.col("version") == 2) & (F.col("namespace") == SCOPE)
               & (F.col("source") == "PEMS_D04")
               & (F.col("event_ts").cast("long") == F.col("step") * 300)
               & (F.col("event_ts") <= F.col("ingest_ts") + F.expr("INTERVAL 10 MINUTES")))
    )
    rows = (events.withColumn("station", F.explode("observations"))
            .select("namespace", "source", "step", "event_ts", "ingest_ts", "revision", "checksum",
                    "mapping_hash", "available_at", "topology_version", "cleaner_version", "station.*")
            .where(F.col("station_id") > 0))
    for metric in METRICS[:3]:
        column = F.col(metric)
        valid = (column >= 0) & (column < float("inf")) & ~F.isnan(column)
        if metric == "speed":
            valid = valid & (column > 0)
        if metric == "occupancy":
            valid = valid & (column <= 1)
        rows = rows.withColumn(metric, F.when(valid, column))
        observed = F.col(metric).isNotNull()
        if clean:
            observed = observed & F.coalesce(F.col(metric + "_observed"), F.lit(False))
        rows = rows.withColumn(metric + "_observed", observed)
    rows = rows.withColumn("density", F.try_divide(F.lit(12) * F.col("flow"), F.col("speed")))
    return (rows.withColumn("density_observed", F.col("flow_observed") & F.col("speed_observed"))
            .withColumn("event_date", F.to_date("event_ts")))


def aggregate(rows, minutes):
    groups = rows.groupBy("namespace", "station_id", F.window("event_ts", f"{minutes} minutes", "5 minutes"))
    actual = [F.when(F.col(metric + "_observed"), F.col(metric)) for metric in METRICS]
    return groups.agg(
        *[F.avg(value).alias("mean_" + metric) for metric, value in zip(METRICS, actual)],
        *[F.count(value).alias("n_" + metric) for metric, value in zip(METRICS, actual)],
    ).select("namespace", "station_id", F.lit(minutes).alias("minutes"),
             F.date_format("window.start", "yyyy-MM-dd'T'HH:mm:ssXXX").alias("start"),
             F.date_format("window.end", "yyyy-MM-dd'T'HH:mm:ssXXX").alias("end"),
             *["mean_" + metric for metric in METRICS], *["n_" + metric for metric in METRICS])


def kafka(spark, topics):
    return (spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", os.environ["KAFKA_BOOTSTRAP_SERVERS"])
            .option("subscribe", topics).option("startingOffsets", "earliest")
            .option("failOnDataLoss", "true").option("maxOffsetsPerTrigger", 32)
            .load().select("topic", "partition", "offset", F.col("timestamp").alias("kafka_at"),
                           F.col("value").cast("string").alias("payload")))
