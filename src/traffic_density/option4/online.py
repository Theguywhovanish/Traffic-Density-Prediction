"""Online cleaning and STID inference on the original tick contract."""

from __future__ import annotations

from collections import deque
import logging
import os
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np

from traffic_density.cleaning import VerifiedTopology, clean_tick
from traffic_density.data import TrafficData, build_neighbor_index, estimate_density
from traffic_density.deploy.contracts import tick_to_partial_array, validate_event_mapping
from traffic_density.deploy.hybrid import HybridDensity
from traffic_density.features import FEATURE_NAMES, LOOKBACK, feature_matrix
from traffic_density.pems_ingest import PEMS_TIMEZONE, load_sensor_mapping
from . import store
from .contracts import HORIZONS, METRICS, identity, mapping_digest, namespace, topic, utc_now
from .topology import JunctionConfig, load_config


LOG = logging.getLogger(__name__)
DAY_STEPS = 288


class ObservationHistory:
    """Store observed values in a bounded ring, never feed imputed values back to calibration."""

    def __init__(self, sensors: int, days: int = 28):
        self.values = np.full((DAY_STEPS * days, sensors, 3), np.nan, dtype=np.float32)
        self.steps = np.full(len(self.values), -1, dtype=np.int64)
        self.latest = -1

    def put(self, step, values):
        index = step % len(self.steps)
        self.values[index] = values
        self.steps[index] = step
        self.latest = max(self.latest, step)

    def recent(self, step):
        wanted = np.arange(step - 6, step)
        indexes = wanted % len(self.steps)
        keep = self.steps[indexes] == wanted
        return wanted[keep], self.values[indexes[keep]]

    def samples(self, step, ids, lag=0):
        # Indexing columns first would copy the whole history for each junction.
        wanted = np.arange(max(0, step - len(self.steps) + 1), step)
        indexes = (wanted - lag) % len(self.steps)
        available = self.steps[indexes] == wanted - lag
        return wanted, np.where(available[:, None], self.values[indexes[:, None], ids, 0], np.nan)


class Cleaner:
    def __init__(self, mapping, neighbors, topology, context_stations=()):
        self.mapping = mapping
        self.junctions = JunctionConfig(topology, tuple(context_stations))
        self.history = ObservationHistory(len(mapping) + len(context_stations))
        self.neighbors = neighbors
        self.model_neighbors = neighbors[:, :4]
        self.topology = VerifiedTopology([], topology.source)
        self.residuals = {}
        self.last_fit = None
        self.eligible_junctions = [
            junction for junction in topology
            if len(junction["incoming"] + junction["outgoing"]) <= 9
            and all(i >= len(mapping) or mapping[i].mapping_evidence != "forced_provisional_assignment"
                    for i in junction["incoming"] + junction["outgoing"])
        ]

    def calibrate(self, step):
        if not self.eligible_junctions:
            return
        if self.last_fit is not None and step - self.last_fit < DAY_STEPS:
            return
        if np.count_nonzero(self.history.steps >= 0) < 13:
            return
        active = VerifiedTopology([], self.topology.source)
        residuals = {}
        for junction in self.eligible_junctions:
            incoming, outgoing = junction["incoming"], junction["outgoing"]
            # The verified topology supplies junction membership. Use the previous
            # observation for known branches and fit a target-specific residual.
            _, current = self.history.samples(step, incoming + outgoing)
            signs = np.array([1] * len(incoming) + [-1] * len(outgoing))
            for lag in range(1, 7):
                _, previous = self.history.samples(step, incoming + outgoing, lag=lag)
                for index, sensor in enumerate(incoming + outgoing):
                    mixed = previous.copy()
                    mixed[:, index] = current[:, index]
                    samples = (mixed * signs).sum(axis=1)
                    samples = samples[np.isfinite(samples)]
                    if len(samples) >= 12:
                        residuals[(junction["id"], sensor, lag)] = float(np.median(samples))
            active.append(junction)
        self.topology, self.residuals = active, residuals
        if residuals:
            self.last_fit = step

    def with_context(self, raw, event):
        if not self.junctions.stations:
            return raw
        return np.concatenate((raw, self.junctions.parse_context(event)), axis=0)

    def clean(self, step, raw, seasonal):
        prior_steps, history = self.history.recent(step)
        self.calibrate(step)
        topology = VerifiedTopology([], self.topology.source)
        known_by_junction = {}
        residuals = {}
        for junction in self.topology:
            members = junction["incoming"] + junction["outgoing"]
            missing = [i for i in members if i < len(self.mapping) and not np.isfinite(raw[i, 0])]
            if not missing:
                continue
            for past_step, past in zip(reversed(prior_steps), reversed(history)):
                if any(not np.isfinite(past[i, 0]) for i in members if i not in missing):
                    continue
                if len(missing) == 1:
                    key = (junction["id"], missing[0], step - past_step)
                    if key not in self.residuals:
                        continue
                    residuals[junction["id"]] = self.residuals[key]
                topology.append(junction)
                known_by_junction[junction["id"]] = past[:, 0]
                break
        result = clean_tick(raw, step, history[:, :, 0], prior_steps, topology=topology,
                            junction_flows=known_by_junction, junction_residuals=residuals,
                            target_sensor_count=len(self.mapping))
        clean = result.values[:len(self.mapping)]
        methods = {(entry["sensor_id"], entry["channel"]): entry["method"] for entry in result.provenance
                   if entry["sensor_id"] < len(self.mapping)}
        for sensor, channel in np.argwhere(~np.isfinite(clean)):
            metric = METRICS[channel]
            samples = history[:, sensor, channel]
            valid = samples[np.isfinite(samples)]
            if channel and len(valid):
                clean[sensor, channel] = float(valid[-1])
                methods[sensor, metric] = "causal_last_observation"
            elif channel and len(history) and self.mapping[sensor].mapping_evidence != "forced_provisional_assignment":
                candidates = [i for i in np.unique(self.neighbors[sensor]) if i != sensor and
                              self.mapping[i].mapping_evidence != "forced_provisional_assignment"]
                nearby = history[-1, candidates, channel]
                nearby = nearby[np.isfinite(nearby)]
                if len(nearby):
                    clean[sensor, channel] = float(np.median(nearby))
                    methods[sensor, metric] = "causal_neighbor_median"
            if not np.isfinite(clean[sensor, channel]):
                value = seasonal.get((sensor, metric))
                if value is not None:
                    clean[sensor, channel] = value
                    methods[sensor, metric] = "seasonal"
        return clean, methods


def unpack(rows, sensors):
    return np.array([[np.nan if row[metric] is None else row[metric] for metric in METRICS[:3]]
                     for row in sorted(rows, key=lambda row: row["sensor_id"])],
                    dtype=np.float32).reshape(sensors, 3)


def seed(db, scope, digest, cleaner, history):
    last = store.last_step(db, scope)
    if last is None:
        return
    sensors = len(cleaner.neighbors)
    cursor = db.ticks.find({"namespace": scope, "status": "committed", "step": {
        "$gte": last - len(cleaner.history.steps) + 1, "$lt": last - LOOKBACK,
    }, "clean.mapping_hash": digest}, {"step": 1, "raw_observations": 1, "junction_flows": 1, "_id": 0})
    for tick in cursor.sort("step", 1).batch_size(8):
        cleaner.history.put(tick["step"], cleaner.with_context(unpack(tick["raw_observations"], sensors), tick))
    recent = db.ticks.find({"namespace": scope, "status": "committed", "step": {"$gte": last - LOOKBACK},
                            "clean.mapping_hash": digest},
                           {"step": 1, "raw_observations": 1, "junction_flows": 1, "clean.observations": 1, "_id": 0})
    for tick in recent.sort("step", 1).batch_size(4):
        step = tick["step"]
        cleaner.history.put(step, cleaner.with_context(unpack(tick["raw_observations"], sensors), tick))
        update_history(history, step, unpack(tick["clean"]["observations"], sensors))


def update_history(history, step, clean):
    if (history and step != history[-1][0] + 1) or not np.isfinite(clean).all():
        history.clear()
    if np.isfinite(clean).all():
        history.append((step, clean))


def seasonal_values(db, scope, mapping, stamp, event, manifest):
    version = manifest.get("version")
    cutoff = manifest.get("cutoff")
    published = manifest.get("published_at")
    if not version or not cutoff or not published:
        return {}
    if (datetime.fromisoformat(cutoff) > datetime.fromisoformat(event["timestamp"])
            or datetime.fromisoformat(published) > datetime.fromisoformat(event["ingested_at"])):
        return {}
    slot = stamp.hour * 12 + stamp.minute // 5
    rows = db.baselines.find({"namespace": scope, "version": version, "weekday": stamp.weekday(), "slot": slot})
    station_to_sensor = {row.station_id: row.model_sensor_id for row in mapping}
    return {(station_to_sensor[row["station_id"]], metric): row["mean_" + metric]
            for row in rows if row["station_id"] in station_to_sensor
            for metric in METRICS[:3] if row.get("mean_" + metric) is not None}


def process(db, event, model, mapping, cleaner, history, digest, model_version, topology_version):
    scope, step = event["namespace"], event["step"]
    key = identity(scope, event["source"], step)
    already = db.ticks.find_one({"_id": key})
    if already:
        return already
    if cleaner.history.latest >= step:
        # Bronze retains late ticks and revisions. Earlier forecasts remain immutable.
        return None
    stamp = datetime.fromisoformat(event["timestamp"]).astimezone(PEMS_TIMEZONE)
    raw, _ = tick_to_partial_array(event, len(mapping))
    manifest = {}
    seasonal = {}
    if not np.isfinite(raw).all():
        manifest = db.versions.find_one({"namespace": scope, "baseline": True, "retired_at": {"$exists": False},
                                         "cutoff": {"$lte": event["timestamp"]},
                                         "published_at": {"$lte": event["ingested_at"]}},
                                        sort=[("cutoff", -1), ("published_at", -1)]) or {}
        seasonal = seasonal_values(db, scope, mapping, stamp, event, manifest)
    cleaner_input = cleaner.with_context(raw, event)
    clean, methods = cleaner.clean(step, cleaner_input, seasonal)
    update_history(history, step, clean)
    observations = []
    density = estimate_density(clean[:, 0], clean[:, 2])
    raw_density = estimate_density(raw[:, 0], raw[:, 2])
    for row, vals in zip(mapping, clean):
        i = row.model_sensor_id
        item = {"sensor_id": i, "station_id": row.station_id, "source_sensor_id": row.source_sensor_id,
                "mapping_evidence": row.mapping_evidence}
        if np.isfinite(density[i]) and not np.isfinite(raw_density[i]):
            methods[i, "density"] = "derived_from_imputed_input"
        for metric, value, original in zip(METRICS, (*vals, density[i]), (*raw[i], raw_density[i])):
            item[metric] = float(value) if np.isfinite(value) else None
            item[metric + "_observed"] = bool(np.isfinite(original))
            if (i, metric) in methods:
                item[metric + "_method"] = methods[i, metric]
        observations.append(item)
    decision = utc_now()
    clean_event = {name: event[name] for name in ("source", "namespace", "district", "step", "timestamp",
                  "file_id", "checksum", "revision", "ingested_at")}
    clean_event.update(version=2, mapping_hash=digest, cleaner_version="option4-1",
                       topology_version=topology_version, baseline_version=manifest.get("version") if seasonal else None,
                       available_at=decision, ready=len(history) == LOOKBACK + 1, observations=observations)
    forecasts = []
    if clean_event["ready"]:
        window = np.stack([values for _, values in history])
        features = feature_matrix(TrafficData(raw=window, density=estimate_density(window[..., 0], window[..., 2]),
                                              neighbors=cleaner.model_neighbors), LOOKBACK, calendar_timestamp=stamp)
        predictions = model.predict_metrics(features, step, timestamp=stamp.isoformat())
        for row, values in zip(mapping, predictions):
            forecasts.append({
                "_id": identity(scope, row.station_id, step, model_version), "namespace": scope,
                "station_id": row.station_id, "mapping_evidence": row.mapping_evidence, "step": step,
                "timestamp": event["timestamp"], "created_at": utc_now(), "model_version": model_version,
                "target_steps": [step + offset for offset in HORIZONS],
                "horizons": [{"minutes": offset * 5, **dict(zip(METRICS, map(float, pred)))}
                             for offset, pred in zip(HORIZONS, values)],
            })
    publication = store.stage(db, event, clean_event, forecasts)
    cleaner.history.put(step, cleaner_input)
    return publication


def main():
    from kafka import KafkaConsumer, KafkaProducer, TopicPartition
    from kafka.structs import OffsetAndMetadata
    import json

    logging.basicConfig(level=logging.INFO)
    scope = namespace()
    mapping = load_sensor_mapping(os.environ["SENSOR_MAPPING_PATH"])
    digest = mapping_digest(mapping)
    model_path = Path(os.environ["MODEL_PATH"])
    model = HybridDensity(model_path)
    if (model.horizons != HORIZONS or model.metadata["dataset_shape"][1] != len(mapping)
            or model.metadata["feature_names"] != list(FEATURE_NAMES)
            or model.metadata.get("mapping_hash") != digest):
        raise ValueError("STID v2 bundle, feature schema and D04 crosswalk must match")
    graph_path = Path(os.environ["DISTANCE_PATH"])
    if hashlib.sha256(graph_path.read_bytes()).hexdigest() != model.metadata.get("graph_sha256"):
        raise ValueError("Serving graph differs from model export")
    neighbors = build_neighbor_index(graph_path, len(mapping), k=8)
    topology_path = os.getenv("VERIFIED_TOPOLOGY_PATH") or None
    junctions = load_config(topology_path, mapping)
    cleaner = Cleaner(mapping, neighbors, junctions.topology, junctions.stations)
    history = deque(maxlen=LOOKBACK + 1)
    db = store.connect()
    store.ensure_indexes(db)
    servers = os.environ["KAFKA_BOOTSTRAP_SERVERS"].split(",")
    producer = KafkaProducer(bootstrap_servers=servers, acks="all", retries=5,
                             max_in_flight_requests_per_connection=1, max_block_ms=30000,
                             buffer_memory=4 * 1024 * 1024, compression_type="lz4")
    destination = topic("clean")
    for pending in db.ticks.find({"namespace": scope, "status": "pending"}).sort("step", 1):
        store.commit(db, pending, producer, destination)
    seed(db, scope, digest, cleaner, history)
    model_version = hashlib.sha256(model_path.read_bytes()).hexdigest()
    consumer = KafkaConsumer(topic("raw"), bootstrap_servers=servers,
                             group_id=f"option4-model-{scope}", auto_offset_reset="earliest", enable_auto_commit=False,
                             max_poll_records=1)
    expected_mapping = model.metadata["sensor_mapping"]
    topology_version = hashlib.sha256(Path(topology_path).read_bytes()).hexdigest() if topology_path else None
    try:
        for message in consumer:
            event = json.loads(message.value)
            if event["namespace"] == scope:
                if event["mapping_hash"] != digest:
                    raise ValueError("Kafka tick uses a different sensor mapping")
                validate_event_mapping(event, expected_mapping)
                stamp = datetime.fromisoformat(event["timestamp"]).astimezone(timezone.utc)
                receipt = datetime.fromisoformat(event["ingested_at"]).astimezone(timezone.utc)
                if stamp.timestamp() <= receipt.timestamp() + 600:
                    publication = process(db, event, model, mapping, cleaner, history,
                                          digest, model_version, topology_version)
                    if publication:
                        store.commit(db, publication, producer, destination)
                LOG.info("Processed tick namespace=%s step=%s", scope, event["step"])
            # Commit this message only after all durable sink writes succeed.
            consumer.commit({TopicPartition(message.topic, message.partition):
                             OffsetAndMetadata(message.offset + 1, "", -1)})
    finally:
        consumer.close()
        producer.close(timeout=10)


if __name__ == "__main__":
    main()
