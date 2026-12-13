"""Versioned history, seasonal baselines and Spark milestone analytics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import hashlib
import base64
import binascii
from time import perf_counter
from uuid import uuid4

from pyspark.sql import functions as F, types as T, Window
from pyspark import StorageLevel

from spark_common import BASE, KEYS, METRICS, SCOPE, WINDOWS, aggregate, normalize
from traffic_density.option4.contracts import identity, topic, utc_now

DATE = "%Y-%m-%d"
ISSUED = T.StructType([T.StructField("station_id", T.LongType()), T.StructField("step", T.LongType()),
                       T.StructField("model_version", T.StringType()),
                       T.StructField("horizons", T.ArrayType(T.StructType(
                           [T.StructField("minutes", T.IntegerType())]
                           + [T.StructField(m, T.DoubleType()) for m in METRICS])))])
ISSUED_EVENT = T.StructType([T.StructField("namespace", T.StringType()),
                             T.StructField("forecasts", T.ArrayType(ISSUED))])


def publish(df, collection, identity_fields, *, expire_days=None):
    def write(rows):
        from pymongo import MongoClient, ReplaceOne

        from traffic_density.option4.contracts import identity

        expiry = datetime.now(timezone.utc) + timedelta(days=expire_days) if expire_days else None

        with MongoClient(os.environ["MONGO_URI"], retryWrites=False, maxPoolSize=2) as client:
            table = client[os.getenv("MONGO_DATABASE", "traffic")][collection]
            pending = []
            for row in rows:
                item = row.asDict(recursive=True)
                key = identity(*(item[field] for field in identity_fields))
                if expiry is not None:
                    item["expires_at"] = expiry
                pending.append(ReplaceOne({"_id": key}, {"_id": key, **item}, upsert=True))
                if len(pending) == 200:
                    table.bulk_write(pending, ordered=False)
                    pending.clear()
            if pending:
                table.bulk_write(pending, ordered=False)

    df.foreachPartition(write)


def bounds(request):
    if ("from" in request) != ("to" in request):
        raise ValueError("Provide both from and to dates")
    end = datetime.strptime(request["to"], DATE) if "to" in request else datetime.now(timezone.utc).replace(
        tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    start = datetime.strptime(request["from"], DATE) if "from" in request else end - timedelta(days=30)
    if not start < end or end - start > timedelta(days=120):
        raise ValueError("Specify an exclusive range of 1–120 UTC days")
    return start.strftime(DATE), end.strftime(DATE)


def source_history(spark, start, end):
    raw_topic = topic("raw")
    clean_topic = topic("clean")
    archive = spark.read.parquet(f"{BASE}/bronze/kafka")
    # Broker timestamps are assigned on arrival. Allow an adjacent UTC day
    # for source clock skew across midnight.
    first_day = (datetime.strptime(start, DATE) - timedelta(days=1)).strftime(DATE)
    rough_dates = archive.where(F.col("ingest_date") >= F.lit(first_day))
    raw = normalize(rough_dates.where(F.col("topic") == raw_topic), clean=False)
    cleaned = normalize(rough_dates.where(F.col("topic") == clean_topic), clean=True)
    final = (raw.where((F.col("event_date") >= start) & (F.col("event_date") < end))
             .withColumn("rank", F.row_number().over(Window.partitionBy(*KEYS)
                 .orderBy(F.desc("revision"), F.desc("ingest_ts"), F.desc("checksum"))))
             .where(F.col("rank") == 1).drop("rank"))
    # Silver keeps final actual and the decision-time clean value as separate columns.
    decisions = (cleaned.withColumn("rank", F.row_number().over(Window.partitionBy(*KEYS)
                 .orderBy("available_at", "checksum"))).where(F.col("rank") == 1))
    clean_fields = []
    for metric in METRICS:
        clean_fields.extend(F.col(metric + suffix).alias("clean_" + metric + suffix)
                            for suffix in ("", "_observed", "_method"))
    return final.join(decisions.select(*KEYS, "available_at", "topology_version", "cleaner_version", *clean_fields),
                      KEYS, "left")


def calendar(rows):
    local = F.from_utc_timestamp("event_ts", "America/Los_Angeles")
    return (rows.withColumn("weekday", F.pmod(F.dayofweek(local) + 5, F.lit(7)))
            .withColumn("slot", (F.hour(local) * 12 + F.floor(F.minute(local) / 5)).cast("int"))
            .withColumn("day_group", F.when(F.col("weekday") < 5, F.lit("weekday")).otherwise("weekend")))


def baseline(rows):
    stats = [F.avg(m).alias("mean_" + m) for m in METRICS]
    stats += [F.count(m).alias("n_" + m) for m in METRICS]
    stats += [F.stddev_samp(m).alias("std_" + m) for m in METRICS]
    slots = ["namespace", "station_id", "slot"]
    exact = rows.groupBy(*slots, "weekday", "day_group").agg(*stats)
    group = rows.groupBy(*slots, "day_group").agg(*stats)
    hours = (rows.withColumn("hour", F.floor(F.col("slot") / 12))
             .groupBy("namespace", "station_id", "day_group", "hour").agg(*stats))
    days = rows.select("namespace", "station_id").distinct().withColumn("weekday", F.explode(F.sequence(
        F.lit(0), F.lit(6)))).withColumn("slot", F.explode(F.sequence(F.lit(0), F.lit(287))))
    keys = (days.withColumn("day_group", F.when(F.col("weekday") < 5, "weekday").otherwise("weekend"))
            .withColumn("hour", F.floor(F.col("slot") / 12)))
    keys = keys.join(exact, [*slots, "weekday", "day_group"], "left")
    for name, table, on in (("group", group, [*slots, "day_group"]),
                            ("hour", hours, ["namespace", "station_id", "day_group", "hour"])):
        keys = keys.join(table.select(*on, *[F.col(c).alias(f"{name}_{c}") for c in table.columns if c not in on]),
                         on, "left")
    output = ["namespace", "station_id", "weekday", "slot"]
    for m in METRICS:
        for stat in ("mean", "std", "n"):
            col = f"{stat}_{m}"
            keys = keys.withColumn(f"result_{col}", F.when(F.col("n_" + m) >= 4, F.col(col))
                                   .when(F.col("group_n_" + m) >= 4, F.col("group_" + col))
                                   .when(F.col("hour_n_" + m) >= 4, F.col("hour_" + col)))
            output.append(F.col("result_" + col).alias(col))
        output.append(F.when(F.col("n_" + m) >= 4, "weekday_slot")
                      .when(F.col("group_n_" + m) >= 4, "day_group_slot")
                      .when(F.col("hour_n_" + m) >= 4, "day_group_hour").alias("level_" + m))
    result = keys.select(*output)
    return result.where(F.coalesce(*["n_" + metric for metric in METRICS]).isNotNull())


def mark_archived_for_expiry(db, rows):
    """Keep 28 days of decision history for the cleaner and expire verified older copies."""
    if SCOPE != "live":
        return
    cutoff_step = int((datetime.now(timezone.utc) - timedelta(days=29)).timestamp()) // 300
    expires_at = datetime.now(timezone.utc) + timedelta(days=1)
    with_decision = rows.where((F.col("step") < cutoff_step) & F.col("available_at").isNotNull())
    for block in with_decision.select("source", "step").distinct().toLocalIterator():
        key = identity(SCOPE, block.source, block.step)
        committed = db.ticks.find_one({"_id": key, "status": "committed"}, {"expires_at": 1})
        if committed:
            expiry = committed.get("expires_at") or expires_at
            db.forecasts.update_many({"tick_id": key}, {"$min": {"expires_at": expiry}})
            db.ticks.update_one({"_id": key}, {"$min": {"expires_at": expiry}})


def acknowledge_archive(spark, db, since):
    """Check original TXT bytes against their checksum before enabling local cleanup."""
    raw = topic("raw")
    invalid = topic("quarantine")
    manifest = (spark.read.parquet(f"{BASE}/bronze/kafka").where(
        (F.col("ingest_date") >= F.lit(since)) & F.col("topic").isin(raw, invalid))
        .select(*[F.get_json_object("payload", "$." + key).alias(key)
                  for key in ("namespace", "file_id", "checksum", "original_b64")]))
    # Run checksum calculation before select so the payload stays off the driver.
    @F.udf("boolean")
    def matches_checksum(data, checksum):
        if not data or not checksum:
            return False
        try:
            return hashlib.sha256(base64.b64decode(data, validate=True)).hexdigest() == checksum
        except (ValueError, binascii.Error):
            return False

    verified = (manifest.where(matches_checksum("original_b64", "checksum"))
                .select("namespace", "file_id", "checksum").dropDuplicates())
    publish(verified, "archived_files", ["namespace", "file_id", "checksum"])


def run_gold(spark, db, request):
    start, end = bounds(request)
    version = request["_id"]
    existing = db.versions.find_one({"_id": version})
    if existing:
        if existing["baseline"]:
            active = db.manifests.find_one({"_id": identity(SCOPE, "gold")})
            if not active or active["published_at"] <= existing["published_at"]:
                key = identity(SCOPE, "gold")
                db.manifests.replace_one({"_id": key}, {**existing, "_id": key}, upsert=True)
        return
    attempt = uuid4().hex
    folder = f"{BASE}/gold/{version}/{attempt}"
    silver = f"{BASE}/silver/history/{version}/{attempt}"
    history = source_history(spark, start, end).persist(StorageLevel.DISK_ONLY)
    try:
        if history.limit(1).count() == 0:
            raise ValueError("Requested interval has no archived observations")
        history.write.partitionBy("event_date").parquet(silver)
        revisions = history.where((F.col("revision") > 1) | F.col("available_at").isNull()).select(
            "namespace", "station_id", "step",
            F.date_format("ingest_ts", "yyyy-MM-dd'T'HH:mm:ss.SSSXXX").alias("ingested_at"),
            *METRICS, *[m + "_observed" for m in METRICS]).withColumn("version", F.lit(version))
        publish(revisions, "revised_actuals", ["namespace", "station_id", "step", "version"])
        recent_time = (datetime.strptime(end, DATE) - timedelta(days=28)).strftime(DATE)
        observed = calendar(history.where(F.col("event_date") >= recent_time))
        # Backfills repair actuals. A regularly scheduled run owns the active baseline.
        publish_baseline = request.get("kind") == "baseline"
        if publish_baseline:
            baseline_data = baseline(observed).withColumn("version", F.lit(version))
            baseline_data.write.parquet(f"{folder}/baseline")
            publish(spark.read.parquet(f"{folder}/baseline"), "baselines",
                    ["namespace", "version", "station_id", "weekday", "slot"])
        days_to_confirm = (datetime.strptime(end, DATE) - timedelta(days=1)).strftime(DATE)
        first_window = max(start, days_to_confirm) if publish_baseline and "from" not in request else start
        # Read one extra UTC date for windows that cross midnight.
        scan_start = (datetime.strptime(first_window, DATE) - timedelta(days=1)).strftime(DATE)
        window_history = history.where(F.col("event_date") >= scan_start)
        for minutes in WINDOWS:
            confirmed = (aggregate(window_history, minutes)
                         .where((F.col("end") > F.lit(first_window + "T00:00:00Z")) &
                                (F.col("end") <= F.lit(end + "T00:00:00Z")) &
                                (F.col("n_density") == minutes // 5))
                         .withColumn("version", F.lit(version)))
            path = f"{folder}/confirmed/{minutes}"
            confirmed.write.parquet(path)
            publish(spark.read.parquet(path), "confirmed_windows",
                    ["namespace", "version", "station_id", "minutes", "end"],
                    expire_days=7 if SCOPE == "live" else None)
        manifest = {"_id": version, "namespace": SCOPE, "version": version, "silver": silver,
                    "path": folder, "from": start, "to": end, "cutoff": end + "T00:00:00+00:00",
                    "published_at": utc_now(), "baseline": publish_baseline}
        db.versions.replace_one({"_id": version}, manifest, upsert=True)
        if publish_baseline:
            key = identity(SCOPE, "gold")
            db.manifests.replace_one({"_id": key}, {**manifest, "_id": key}, upsert=True)
            if SCOPE == "live":
                retired = db.versions.find(
                    {"namespace": SCOPE, "baseline": True, "retired_at": {"$exists": False},
                     "_id": {"$ne": version}}, {"_id": 1}, sort=[("published_at", -1)]).skip(2)
                for item in retired:
                    db.baselines.update_many({"namespace": SCOPE, "version": item["_id"],
                                              "expires_at": {"$exists": False}},
                                             {"$set": {"expires_at": datetime.now(timezone.utc) + timedelta(days=1)}})
                    db.versions.update_one({"_id": item["_id"]}, {"$set": {"retired_at": utc_now()}})
        if publish_baseline:
            try:
                if SCOPE == "live":
                    acknowledge_archive(spark, db, start)
                mark_archived_for_expiry(db, history)
            except Exception as exc:
                print(f"Archive and serving retention could not be updated: {exc}", flush=True)
    finally:
        history.unpersist()


def advanced_transforms(spark, rows, output):
    from pyspark.sql.functions import PandasUDFType, pandas_udf

    @F.udf("string")
    def quality(flag, evidence):
        return "missing" if not flag else ("provisional" if evidence == "forced_provisional_assignment" else "observed")

    @pandas_udf("double", PandasUDFType.GROUPED_AGG)
    def congestion_rms(density):
        valid = density.dropna()
        return float(((valid / 80).clip(0, 1).pow(2).mean()) ** 0.5) if len(valid) else None

    named = rows.withColumn("quality", quality("density_observed", "mapping_evidence"))
    lag_window = Window.partitionBy("station_id").orderBy(F.col("event_ts").cast("long"))
    features = named.select("*", *[
        F.avg("density").over(lag_window.rangeBetween(-minute * 60, -1)).alias(f"rolling_{minute}")
        for minute in WINDOWS])
    features.write.parquet(f"{output}/rolling")
    local = calendar(rows).withColumn("hour", F.floor(F.col("slot") / 12))
    (local.groupBy("station_id", "weekday").pivot("hour", list(range(24))).agg(F.avg("density"))
     .unpivot(["station_id", "weekday"], [str(h) for h in range(24)], "hour", "density")
     .write.parquet(f"{output}/heatmap"))
    (rows.groupBy("station_id", "event_date").agg(congestion_rms("density").alias("congestion_rms"))
     .write.parquet(f"{output}/congestion_score"))


def join_benchmark(spark, rows, output):
    metadata = (spark.read.option("header", True).csv(os.environ["SENSOR_MAPPING_PATH"])
                .select(F.col("station_id").cast("long"), F.col("model_sensor_id").cast("int").alias("node")))
    graph = (spark.read.option("header", True).csv(os.environ["DISTANCE_PATH"])
             .select(F.col("from").cast("int").alias("src"), F.col("to").cast("int").alias("dst"))
             .dropna().dropDuplicates())
    enriched = rows.join(F.broadcast(metadata), "station_id")
    neighbors = (enriched.join(graph, enriched.node == graph.dst).groupBy("src", "event_ts")
                 .agg(F.avg("density").alias("neighbor_density")))
    joined = (enriched.alias("sensor").join(neighbors.alias("neighbor"),
                (F.col("sensor.node") == F.col("neighbor.src"))
                & (F.col("sensor.event_ts") == F.col("neighbor.event_ts")), "left")
              .select("sensor.*", "neighbor.neighbor_density"))
    joined.explain("formatted")
    joined.write.parquet(f"{output}/neighbor_features")

    left = rows.where(F.col("density_observed")).select("station_id", "event_ts", F.col("density").alias("actual"))
    archived = spark.read.parquet(f"{BASE}/bronze/kafka").where(
        F.col("topic") == topic("clean"))
    issued = archived.select(F.from_json("payload", ISSUED_EVENT).alias("evt")).where(
        F.col("evt.namespace") == SCOPE).select(F.explode("evt.forecasts").alias("prediction"))
    right = (issued.select("prediction.*").select("station_id", "step", "model_version",
                F.explode("horizons").alias("forecast")).where(F.col("forecast.minutes") == 5)
             .select("station_id", F.timestamp_seconds((F.col("step") + 1) * 300).alias("event_ts"),
                     F.col("forecast.density").alias("predicted_density"), "model_version").dropDuplicates())
    comparison = left.hint("merge").join(right.hint("merge"), ["station_id", "event_ts"])
    timings = []
    for cache in (False, True):
        data = comparison.persist(StorageLevel.MEMORY_AND_DISK) if cache else comparison
        started = perf_counter()
        if cache:
            data.count()
        try:
            for _ in range(3):
                result = (data.agg(F.count("*").alias("pairs"),
                                   F.avg(F.abs(F.col("actual") - F.col("predicted_density"))).alias("mae")))
                value = result.first().asDict()
                result.explain("formatted")
                timings.append((cache, perf_counter() - started, json.dumps(value)))
                started = perf_counter()
        finally:
            if cache:
                data.unpersist()
    spark.createDataFrame(timings, ["cached", "seconds", "result"]).write.json(f"{output}/timings")
    # Catalog is scoped to this application. Explicit paths retain benchmark data.
    prefix = "traffic_" + uuid4().hex[:10]
    for name, source in (("actual", left), ("forecast", right)):
        (source.write.option("path", f"{output}/bucketed/{name}").bucketBy(8, "station_id", "event_ts")
         .sortBy("station_id", "event_ts").saveAsTable(f"{prefix}_{name}"))
    bucketed = spark.table(f"{prefix}_actual").hint("merge").join(
        spark.table(f"{prefix}_forecast").hint("merge"), ["station_id", "event_ts"])
    bucketed.explain("formatted")
    bucketed.write.parquet(f"{output}/bucketed/join")
    first_day = rows.agg(F.min("event_date")).first()[0]
    scan = rows.where(F.col("event_date") == first_day)
    scan.explain("formatted")
    scan.groupBy("event_date").count().write.json(f"{output}/pruning")


def graph_clusters(spark, rows, output):
    from graphframes import GraphFrame

    latest = rows.agg(F.max("event_ts").cast("long")).first()[0]
    metadata = (spark.read.option("header", True).csv(os.environ["SENSOR_MAPPING_PATH"])
                .select(F.col("station_id").cast("long"), F.col("model_sensor_id").cast("int").alias("id"))
                .where(F.col("station_id").isNotNull()))
    vertices = (rows.where((F.col("event_ts").cast("long") == latest) & (F.col("speed") < 30) & F.col("density_observed")
                           & (F.col("mapping_evidence") != "forced_provisional_assignment"))
                .select("station_id").join(metadata, "station_id"))
    edges = (spark.read.option("header", True).csv(os.environ["DISTANCE_PATH"])
             .select(F.col("from").cast("int").alias("src"), F.col("to").cast("int").alias("dst"))
             .where(F.col("src") != F.col("dst")).dropDuplicates()
             .join(vertices.select(F.col("id").alias("src")), "src")
             .join(vertices.select(F.col("id").alias("dst")), "dst"))
    if not vertices.limit(1).count():
        vertices.withColumn("component", F.lit(None).cast("long")).write.parquet(output)
        return
    spark.sparkContext.setCheckpointDir(f"{BASE}/checkpoints/graph")
    groups = GraphFrame(vertices, edges).connectedComponents()
    groups.write.parquet(output)
    groups.unpersist()


def ml_challenger(rows, output, horizons=range(1, 13), origin_stride=1):
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import LinearRegression

    quantiles = rows.approxQuantile("step", [0.7], 0.01)
    if not quantiles:
        return []
    cutoff = quantiles[0]
    keys = ["station_id", "step"]
    features = calendar(rows).select(*keys, *METRICS, "weekday", "slot").dropna()
    previous = features.select("station_id", (F.col("step") + 1).alias("step"), F.col("density").alias("lag5"))
    features = features.join(previous, keys).persist(StorageLevel.DISK_ONLY)
    reports = []
    try:
        for horizon in horizons:
            for metric in METRICS:
                target = features.select("station_id", (F.col("step") - horizon).alias("step"),
                                         F.col(metric).alias("label"))
                pairs = features.join(target, keys).where(F.pmod(F.col("step"), F.lit(origin_stride)) == 0)
                train = pairs.where(F.col("step") + horizon < cutoff)
                test = pairs.where(F.col("step") >= cutoff)
                if not train.limit(1).count() or not test.limit(1).count():
                    continue
                model = Pipeline(stages=[VectorAssembler(inputCols=[*METRICS, "lag5", "weekday", "slot"],
                                                         outputCol="features"),
                                         LinearRegression(regParam=0.1, maxIter=10)]).fit(train)
                model.write().save(f"{output}/model/{metric}/{horizon}")
                error = F.col("label") - F.col("prediction")
                report = model.transform(test).agg(F.avg(F.abs(error)).alias("mae"),
                    F.sqrt(F.avg(error * error)).alias("rmse"),
                    F.try_divide(F.sum(F.abs(error)), F.sum(F.abs("label"))).alias("wape"),
                    (1 - F.try_divide(F.avg(error * error), F.var_pop("label"))).alias("r2"),
                    F.avg(F.abs(F.col("label") - F.col(metric))).alias("persistence_mae"),
                    F.count("*").alias("n")).first().asDict()
                reports.append(json.dumps({"metric": metric, "minutes": horizon * 5, "cutoff": cutoff, **report}))
    finally:
        features.unpersist()
    return reports


def run_quality(spark, db, rows, output, version):
    manifest = db.manifests.find_one({"_id": identity(SCOPE, "gold")})
    previous = list(db.versions.find({
        "namespace": SCOPE, "baseline": True, "cutoff": {"$lte": manifest["cutoff"]}
    }).sort([("cutoff", -1), ("published_at", -1)]).limit(3)) if manifest else []
    if not previous:
        raise ValueError("Seasonal baseline is required")
    # Each score receives the latest baseline already published at the decision.
    observations = calendar(rows).withColumn("ingested", F.date_format(
        "ingest_ts", "yyyy-MM-dd'T'HH:mm:ss.SSSXXX"))
    parts = []
    for item in previous:
        expected = spark.read.parquet(f"{item['path']}/baseline")
        joined = observations.where(
            (F.date_format("event_ts", "yyyy-MM-dd'T'HH:mm:ssXXX") >= item["cutoff"].replace("+00:00", "Z"))
            & (F.to_timestamp("ingested") >= F.to_timestamp(F.lit(item["published_at"])))
        ).join(expected, ["namespace", "station_id", "weekday", "slot"], "left")
        parts.append(joined.withColumn("baseline_version", F.lit(item["version"]))
                     .withColumn("baseline_cutoff", F.lit(item["cutoff"])))
    scores = parts[0]
    for part in parts[1:]:
        scores = scores.unionByName(part)
    scores = (scores.withColumn("rank", F.row_number().over(Window.partitionBy(*KEYS)
                            .orderBy(F.desc("baseline_cutoff")))).where(F.col("rank") == 1)
              .withColumn("z_density", F.when(F.col("std_density") > 1e-6,
                          (F.col("density") - F.col("mean_density")) / F.col("std_density"))))
    alerts = (scores.where(F.abs("z_density") >= 3).select("namespace", "station_id", "baseline_version",
            F.date_format("event_ts", "yyyy-MM-dd'T'HH:mm:ssXXX").alias("timestamp"), "z_density"))
    alerts.write.parquet(f"{output}/anomalies")
    publish(spark.read.parquet(f"{output}/anomalies"), "anomalies", ["namespace", "station_id", "timestamp"])
    drift = scores.groupBy("namespace", "station_id", "event_date").agg(
        F.avg(F.abs("z_density")).alias("mean_absolute_z"), F.count("z_density").alias("n"))
    drift = drift.select("namespace", "station_id", F.col("event_date").cast("string").alias("timestamp"),
                         "mean_absolute_z", "n", ((F.col("n") >= 12) & (F.col("mean_absolute_z") >= 2)).alias("drift"))
    drift.write.parquet(f"{output}/drift")
    publish(spark.read.parquet(f"{output}/drift"), "drift", ["namespace", "station_id", "timestamp"])


def run_heavy(spark, db, request):
    kind = request["kind"]
    latest = db.versions.find_one({"namespace": SCOPE}, sort=[("published_at", -1)])
    if not latest:
        raise ValueError("Publish a baseline or backfill before running historical analytics")
    rows = spark.read.parquet(latest["silver"])
    output = f"{BASE}/gold/jobs/{request['_id']}/{uuid4().hex}"
    start, end = bounds(request) if "from" in request or "to" in request else (latest["from"], latest["to"])
    rows = rows.where((F.col("event_date") >= start) & (F.col("event_date") < end))
    if not rows.limit(1).count():
        raise ValueError("Requested analytics interval has no Silver observations")
    if kind == "compact":
        if (start, end) != (latest["from"], latest["to"]):
            raise ValueError("Compaction must retain all dates in the current Silver version")
        compacted = rows.repartition("event_date")
        compacted.write.partitionBy("event_date").parquet(output)
        original_counts = rows.groupBy("event_date").count()
        compacted_counts = spark.read.parquet(output).groupBy("event_date").count()
        if original_counts.exceptAll(compacted_counts).count() or compacted_counts.exceptAll(original_counts).count():
            raise ValueError("Compaction changed partition coverage")
        db.versions.update_one({"_id": latest["_id"], "silver": latest["silver"]}, {"$set": {"silver": output}})
    elif kind == "analytics":
        advanced_transforms(spark, rows, output)
        join_benchmark(spark, rows, output)
    elif kind == "graph":
        graph_clusters(spark, rows, output)
        publish(spark.read.parquet(output).withColumn("namespace", F.lit(SCOPE))
                .withColumn("version", F.lit(request["_id"])).withColumn("at", F.lit(utc_now())), "congestion_clusters",
                ["namespace", "version", "station_id"])
    elif kind == "quality":
        run_quality(spark, db, rows, output, request["_id"])
    elif kind == "ml":
        reports = ml_challenger(rows, output)
        if not reports:
            raise ValueError("Not enough complete train and holdout pairs")
        db.model_metrics.replace_one({"_id": request["_id"]},
            {"_id": request["_id"], "namespace": SCOPE, "at": utc_now(),
             "results": [json.loads(record) for record in reports]},
            upsert=True)
    else:
        raise ValueError(f"Unsupported batch job {kind}")
    return output
