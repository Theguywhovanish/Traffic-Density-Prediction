"""Build the D04 training feature table using Spark SQL expressions only."""

import json
import math
from uuid import uuid4
import os
from pathlib import Path

from pyspark.sql import SparkSession, Window, functions as F

READINGS = ("step int, timestamp string, sensor_id int, flow double, occupancy double, "
            "speed double, density double, day_of_week int, hour int")
GRAPH = "sensor_id int, station_id long, mapping_evidence string, slot int, neighbor_id int"


def build_features(readings, graph):
    """One row per source sensor and time with 13 complete consecutive ticks."""
    # Do not collapse duplicate neighbor IDs. The model always averages four slots.
    neighbors = (readings.select("step", F.col("sensor_id").alias("neighbor_id"), "density")
                 .join(F.broadcast(graph), "neighbor_id")
                 .groupBy("sensor_id", "station_id", "mapping_evidence", "step")
                 .agg(F.avg("density").alias("neighbors_density"), F.count("density").alias("slots"))
                 .where("slots = 4"))
    joined = readings.join(neighbors, ["sensor_id", "step"])
    ordered = Window.partitionBy("sensor_id").orderBy("step")
    hour = ordered.rowsBetween(-11, 0)
    features = {}
    for key in ("density", "flow", "occupancy", "speed", "neighbors_density"):
        features[key + "_t"] = F.col(key)
        for lag in ((1, 2, 3, 6, 12) if key == "density" else (3, 12)):
            features[f"{key}_t-{lag}"] = F.lag(key, lag).over(ordered)
    features.update(
        density_last_hour_mean=F.avg("density").over(hour),
        density_last_hour_std=F.stddev_pop("density").over(hour),
        occupancy_last_hour_mean=F.avg("occupancy").over(hour),
        speed_last_hour_mean=F.avg("speed").over(hour),
    )
    for name, angle in (("time_of_day", (F.col("step") % 288) * (math.tau / 288)),
                        ("day_of_week", F.col("day_of_week") * (math.tau / 7))):
        features[name + "_sin"] = F.sin(angle)
        features[name + "_cos"] = F.cos(angle)
    return (joined.select("sensor_id", "station_id", "mapping_evidence", "step", "timestamp",
                          F.to_date("timestamp").alias("event_date"),
                          F.lag("step", 12).over(ordered).alias("first_step"),
                          *(expr.alias(name) for name, expr in features.items()))
            .where("first_step = step - 12").drop("first_step"))


def profile_rows(features):
    return (features.groupBy("sensor_id", "station_id", "mapping_evidence")
            .agg(F.count("*").alias("rows"), F.min("step").alias("first_step"),
                 F.max("step").alias("last_step"), F.avg("density_t").alias("mean_density"),
                 F.avg("speed_t").alias("mean_speed"),
                 F.avg("neighbors_density_t").alias("mean_neighbor_density")))


def run(spark, root, history, edges, report, expected_sensors=269):
    # Publish to a new directory so a failed rerun preserves the active table.
    run_id = uuid4().hex
    root = f"{root}/{run_id}"
    source = spark.read.option("header", True).option("mode", "FAILFAST")
    readings = source.schema(READINGS).csv(history)
    graph = spark.read.option("header", True).option("mode", "FAILFAST").schema(GRAPH).csv(edges)
    if (graph.count() != 4 * expected_sensors or
            graph.select("sensor_id", "slot").distinct().count() != 4 * expected_sensors):
        raise ValueError("Invalid D04 neighborhood slots")
    graph.write.parquet(root + "/graph")
    graph = spark.read.parquet(root + "/graph")
    active = graph.select("sensor_id").distinct()
    readings = readings.join(F.broadcast(active), "sensor_id")
    (readings.withColumn("event_date", F.to_date("timestamp"))
     .repartition("event_date").write
     .partitionBy("event_date").parquet(root + "/readings"))
    history_df = spark.read.parquet(root + "/readings").cache()
    try:
        bounds = history_df.agg(F.max("step"), F.count("*"),
                                F.countDistinct("sensor_id", "step")).first()
        steps = bounds[0] + 1
        if steps <= 12 or bounds[1] != steps * expected_sensors or bounds[2] != bounds[1]:
            raise ValueError("Training history is incomplete or duplicated")
        features = build_features(history_df, graph)
        features.explain()
        (features.repartition("event_date").write
         .partitionBy("event_date").parquet(root + "/features"))
    finally:
        history_df.unpersist()
    # Publish only after reading the distributed result back and checking coverage.
    saved = spark.read.parquet(root + "/features")
    profiles = [row.asDict() for row in profile_rows(saved).collect()]
    if len(profiles) != expected_sensors or any(p["rows"] != steps - 12 for p in profiles):
        raise ValueError("Incomplete Spark feature output")
    manifest = {"dataset": "PEMS04_D04", "split": "train", "storage": root, "run_id": run_id,
                "application_id": spark.sparkContext.applicationId,
                "master": spark.sparkContext.master, "sensors": len(profiles),
                "feature_rows": sum(p["rows"] for p in profiles),
                "feature_columns": [name for name in saved.columns if name not in
                                    ("sensor_id", "station_id", "mapping_evidence",
                                     "step", "timestamp", "event_date")]}
    if len(manifest["feature_columns"]) != 26:
        raise ValueError("Unexpected feature count")
    dest = Path(report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps({"manifest": manifest, "profiles": profiles}, allow_nan=False),
                    encoding="utf-8")
    os.replace(temp, dest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    session = (SparkSession.builder.appName("D04-Feature-Engineering")
               .config("spark.sql.shuffle.partitions", "16").getOrCreate())
    try:
        run(session, os.environ["FEATURE_ROOT"].rstrip("/"),
            os.getenv("BATCH_INPUT", "file:///shared/batch_input/history.csv"),
            os.getenv("NEIGHBOR_INPUT", "file:///shared/batch_input/neighbors.csv"),
            os.getenv("FEATURE_REPORT", "/shared/features/report.json"))
    finally:
        session.stop()
