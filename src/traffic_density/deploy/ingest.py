"""Publish complete D04 crawl files as live 269-sensor Kafka ticks."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from traffic_density.pems_ingest import D04Tick, SensorMap, load_sensor_mapping, parse_d04_file


LOG = logging.getLogger("stack.ingest")
FEED_NAME = re.compile(r"^5minagg_\d{14}\.txt$", re.IGNORECASE)


def feed_files(directory: str | Path) -> list[Path]:
    return sorted((path for path in Path(directory).glob("5minagg_*.txt")
                   if FEED_NAME.fullmatch(path.name)), key=lambda path: path.name)


def bootstrap_ticks(directory: str | Path, sensors: tuple[SensorMap, ...],
                    count: int = 13, scan_limit: int = 40) -> list[D04Tick]:
    """Start with the newest contiguous readings, even during cold start."""
    if count < 1:
        raise ValueError("Bootstrap count must be positive")
    paths = feed_files(directory)[-scan_limit:]
    ticks: list[D04Tick] = []
    for path in paths:
        try:
            ticks.append(parse_d04_file(path, sensors))
        except (OSError, ValueError) as exc:
            LOG.warning("Ignoring invalid bootstrap tick %s: %s", path.name, exc)
    if not ticks:
        if not paths:
            return []
        raise ValueError(f"No complete D04 readings in the last {len(paths)} files")
    by_step = {tick.step: tick for tick in ticks}
    last = max(by_step)
    start = last
    while last - start + 1 < count and start - 1 in by_step:
        start -= 1
    return [by_step[i] for i in range(start, last + 1)]


def send_available(directory: str | Path, sensors: tuple[SensorMap, ...],
                   publish: Callable[[dict], None], state: dict,
                   bootstrap_count: int = 13) -> dict:
    """Publish startup warmup once, then every complete tick after the checkpoint."""
    last_step = state.get("last_step")
    if last_step is None:
        ticks = bootstrap_ticks(directory, sensors, count=bootstrap_count)
    else:
        ticks = []
        last_source_file = str(state.get("last_source_file", ""))
        for path in feed_files(directory):
            if last_source_file and path.name <= last_source_file:
                continue
            try:
                tick = parse_d04_file(path, sensors)
            except (OSError, ValueError) as exc:
                LOG.warning("Ignoring invalid crawl tick %s: %s", path.name, exc)
                continue
            if tick.step > int(last_step):
                ticks.append(tick)
        ticks.sort(key=lambda tick: tick.step)

    for tick in ticks:
        if state.get("last_step") is not None and tick.step <= int(state["last_step"]):
            continue
        publish(tick.event())
        consecutive = (state.get("contiguous_ticks", 0) + 1
                       if state.get("last_step") == tick.step - 1 else 1)
        state.update({
            "contiguous_ticks": consecutive,
            "last_step": tick.step,
            "last_event_time": tick.timestamp,
            "last_source_file": tick.source_file,
            "last_sent_at": datetime.now(timezone.utc).isoformat(),
            "events_sent": int(state.get("events_sent", 0)) + 1,
            "last_error": None,
        })
    return state


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def run() -> None:
    from kafka import KafkaProducer

    directory = Path(os.getenv("CRAWL_DIR", "/app/data/raw/pems_realtime/D04"))
    mapping_path = Path(os.getenv("SENSOR_MAPPING_PATH", "/app/data/geo/d04_269_sensor_mapping.csv"))
    state_path = Path(os.getenv("INGEST_STATE_PATH", "/shared/pems_ingest_state.json"))
    status_path = Path(os.getenv("INGEST_STATUS_PATH", "/shared/pems_ingest_status.json"))
    topic = os.getenv("KAFKA_TOPIC", "pems04.d04_live_ticks")
    servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092").split(",")
    expected = int(os.getenv("EXPECTED_SENSORS", "269"))
    bootstrap_count = int(os.getenv("INGEST_BOOTSTRAP_TICKS", "13"))
    poll_seconds = max(5, int(os.getenv("INGEST_POLL_SECONDS", "15")))
    sensors = load_sensor_mapping(mapping_path, expected_sensors=expected)
    state = read_json(state_path)
    status = {"source": "PEMS_D04", "crawl_dir": str(directory),
              "expected_sensors": expected, "bootstrap_ticks": bootstrap_count,
              "running": True, "started_at": datetime.now(timezone.utc).isoformat(),
              **state}
    write_json_atomic(status_path, status)

    producer = None
    for attempt in range(40):
        try:
            producer = KafkaProducer(
                bootstrap_servers=servers, acks="all",
                key_serializer=lambda value: value.encode("utf-8"),
                value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf-8"),
            )
            break
        except Exception as exc:
            LOG.warning("Kafka ingest waiting (%d): %s", attempt + 1, exc)
            time.sleep(3)
    if producer is None:
        raise RuntimeError("Kafka unavailable for D04 ingest")

    def publish(event: dict) -> None:
        producer.send(topic, key=str(event["step"]), value=event).get(timeout=30)

    try:
        while True:
            try:
                state = send_available(directory, sensors, publish, state, bootstrap_count)
                status.update(state)
                status.update({"running": True, "last_scan_at": datetime.now(timezone.utc).isoformat(),
                               "last_error": None})
                write_json_atomic(state_path, state)
                write_json_atomic(status_path, status)
                if state.get("last_step") is not None:
                    LOG.info("D04 ingest checkpoint step=%s file=%s total=%s",
                             state["last_step"], state.get("last_source_file"), state.get("events_sent", 0))
            except Exception as exc:
                LOG.exception("D04 ingest scan/publish failed")
                write_json_atomic(state_path, state)
                status.update(state)
                status.update({"running": True, "last_scan_at": datetime.now(timezone.utc).isoformat(),
                               "last_error": f"{type(exc).__name__}: {exc}"})
                write_json_atomic(status_path, status)
            time.sleep(poll_seconds)
    finally:
        status.update({"running": False, "stopped_at": datetime.now(timezone.utc).isoformat()})
        write_json_atomic(status_path, status)
        producer.close(timeout=10)
