"""Kafka consumer for stateful, causally valid multi-horizon predictions."""

from __future__ import annotations

import json
import logging
import os
import time

from traffic_density.deploy.contracts import tick_to_array, validate_event_mapping
from traffic_density.deploy.forecasting import StatefulForecaster
from traffic_density.deploy.storage import commit_tick, db_connection, previous_complete_ticks

LOG = logging.getLogger("stack.predictor")


def run() -> None:
    from kafka import KafkaConsumer

    forecaster = StatefulForecaster(
        os.getenv("MODEL_PATH", "/app/artifacts/model.joblib"),
        os.getenv("DISTANCE_PATH", "/app/data/raw/distance.csv"),
        sensors=int(os.getenv("EXPECTED_SENSORS")) if os.getenv("EXPECTED_SENSORS") else None,
    )
    model_name = "STID Hybrid" if forecaster.hybrid else "Ridge"
    LOG.info("Loaded %s predictor for %d sensors from %s",
             model_name, forecaster.sensors, os.getenv("MODEL_PATH", "/app/artifacts/model.joblib"))
    servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092").split(",")
    topic = os.getenv("KAFKA_TOPIC", "pems04.sensor_ticks")
    group_id = os.getenv("PREDICTOR_GROUP_ID", "pems04-predictor-v1")
    conn = None
    for attempt in range(40):
        try:
            conn = db_connection()
            break
        except Exception as exc:
            LOG.warning("PostgreSQL not ready (%d): %s", attempt + 1, exc)
            time.sleep(3)
    if conn is None:
        raise RuntimeError("PostgreSQL unavailable")

    consumer = None
    for attempt in range(40):
        try:
            consumer = KafkaConsumer(topic, bootstrap_servers=servers,
                                     group_id=group_id, enable_auto_commit=False,
                                     auto_offset_reset="earliest", value_deserializer=json.loads)
            break
        except Exception as exc:
            LOG.warning("Kafka predictor waiting (%d): %s", attempt + 1, exc)
            time.sleep(3)
    if consumer is None:
        raise RuntimeError("Kafka unavailable")
    for message in consumer:
        event = message.value
        validate_event_mapping(event, forecaster.sensor_mapping)
        observations = tick_to_array(event, forecaster.sensors)
        step = event["step"]
        if not forecaster.history or step != forecaster.history[-1][0] + 1:
            forecaster.seed(previous_complete_ticks(conn, step, forecaster.sensors))
        forecast = forecaster.accept(step, observations, event["timestamp"])
        try:
            commit_tick(conn, event, observations, forecast, model_name=model_name)
        except Exception:
            LOG.exception("DB write failed for step=%d; offset not committed", step)
            raise
        consumer.commit()
        if forecast is None:
            LOG.info("WARMUP step=%d history=%d/13", step, len(forecaster.history))
        else:
            LOG.info("PREDICT step=%d sensors=%d +15=%.2f +30=%.2f +60=%.2f veh/mi",
                     step, forecaster.sensors, *forecast.mean(axis=0))
