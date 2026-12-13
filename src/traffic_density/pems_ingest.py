"""Publish completed PeMS crawler TXT files as normalized Kafka interval ticks.

The crawler database and archived TXT files are strictly read-only inputs. This
module keeps its delivery checkpoint in a separate SQLite database.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path, PureWindowsPath
import re
import sqlite3
import time
from typing import Any

LOG = logging.getLogger("traffic_density.pems_ingest")
ROOT = Path(__file__).resolve().parents[2]
FILENAME_RE = re.compile(r"^5minagg_(\d{14})\.txt$", re.IGNORECASE)
NULL_MARKERS = {"", "na", "n/a", "nan", "null", "none", "-"}
PEMS_TIMEZONE = "America/Los_Angeles"


@dataclass(frozen=True)
class CompletedFile:
    source_key: str
    district: int
    filename: str
    published_at: str
    local_path: str
    file_size: int
    sha256: str


def _crawler_uri(path: Path) -> str:
    """Build a SQLite file URI that cannot create or modify the crawler DB."""
    return f"{path.resolve().as_uri()}?mode=ro"


def read_successful_files(database: Path, district: int) -> list[CompletedFile]:
    """Read only successful crawler records; close promptly to avoid file locks."""
    connection = sqlite3.connect(_crawler_uri(database), uri=True, timeout=0)
    try:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            """SELECT source_key, district, filename, published_at, local_path,
                      file_size, sha256
               FROM files
               WHERE status='success' AND district=?
               ORDER BY published_at, filename, source_key""",
            (district,),
        ).fetchall()
    finally:
        connection.close()

    return [CompletedFile(*row) for row in rows]


def _number(value: str, label: str, line_number: int, *, minimum: float,
            maximum: float | None = None) -> float | None:
    stripped = value.strip()
    if stripped.casefold() in NULL_MARKERS:
        return None
    try:
        parsed = float(stripped)
    except ValueError as exc:
        raise ValueError(f"line {line_number}: invalid {label} value {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"line {line_number}: non-finite {label} value {value!r}")
    if parsed < minimum or (maximum is not None and parsed > maximum):
        bounds = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ValueError(f"line {line_number}: {label} must be {bounds}, got {parsed}")
    return parsed


def _file_digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 128):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _resolve_local_file(item: CompletedFile, input_root: Path) -> Path:
    # The crawler stores a host-specific absolute path. Use only its basename
    # so the same record works when the archive is mounted inside Docker.
    saved_name = PureWindowsPath(item.local_path.replace("/", "\\")).name
    if not saved_name or saved_name in {".", ".."}:
        raise ValueError(f"D{item.district:02} {item.filename}: invalid crawler local_path")
    expected_stem = Path(item.filename).stem
    if saved_name != item.filename and not re.fullmatch(
        re.escape(expected_stem) + r"_[0-9a-f]{10}\.txt", saved_name, re.IGNORECASE
    ):
        raise ValueError(f"D{item.district:02} {item.filename}: unexpected archived name {saved_name!r}")

    district_root = (input_root / f"D{item.district:02}").resolve()
    candidate = (district_root / saved_name).resolve(strict=True)
    if candidate.parent != district_root:
        raise ValueError(f"D{item.district:02} {item.filename}: archive path escapes district folder")
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def parse_tick(path: Path, item: CompletedFile) -> dict[str, Any]:
    """Parse one PeMS aggregate file; retain undocumented fields verbatim."""
    match = FILENAME_RE.fullmatch(item.filename)
    if not match:
        raise ValueError(f"unexpected PeMS aggregate filename {item.filename!r}")
    filename_time = datetime.strptime(match.group(1), "%Y%m%d%H%M%S")

    stations: list[dict[str, Any]] = []
    seen_station_ids: set[int] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        header = source.readline().strip()
        try:
            file_time = datetime.strptime(header, "%m/%d/%Y %H:%M:%S")
        except ValueError as exc:
            raise ValueError(f"invalid PeMS interval timestamp header {header!r}") from exc
        if file_time != filename_time:
            raise ValueError(
                f"header timestamp {file_time} does not match filename timestamp {filename_time}"
            )

        for line_number, row in enumerate(csv.reader(source), start=2):
            if not row or all(not field.strip() for field in row):
                continue
            if len(row) < 4:
                raise ValueError(f"line {line_number}: expected station ID, flow, occupancy, and speed")
            try:
                station_id = int(row[0].strip())
            except ValueError as exc:
                raise ValueError(f"line {line_number}: invalid station ID {row[0]!r}") from exc
            if station_id < 0:
                raise ValueError(f"line {line_number}: station ID must be non-negative")
            if station_id in seen_station_ids:
                raise ValueError(f"line {line_number}: duplicate station ID {station_id}")
            seen_station_ids.add(station_id)

            stations.append({
                "station_id": station_id,
                "flow": _number(row[1], "flow", line_number, minimum=0),
                "occupancy": _number(row[2], "occupancy", line_number, minimum=0, maximum=1),
                "speed": _number(row[3], "speed", line_number, minimum=0),
                # PeMS column definitions may vary; don't assign meaning to the rest.
                "extra_fields": [field.strip() for field in row[4:]],
            })

    if not stations:
        raise ValueError("PeMS aggregate file contains no station rows")

    return {
        "schema": "pems.station_tick.v1",
        "source": "pems_crawler",
        "district": item.district,
        # PeMS file timestamps are local wall time; timezone is explicit and no
        # DST-sensitive conversion is applied to the source value.
        "timestamp": file_time.isoformat(timespec="seconds"),
        "timezone": PEMS_TIMEZONE,
        "interval_seconds": 300,
        "units": {"flow": "vehicles/5min", "occupancy": "fraction (0-1)", "speed": "mph"},
        "source_key": item.source_key,
        "source_file": item.filename,
        "source_sha256": item.sha256,
        "station_count": len(stations),
        "stations": stations,
    }


def initialize_state_database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS published_files (
            source_key TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            topic TEXT NOT NULL,
            published_at TEXT NOT NULL,
            PRIMARY KEY (source_key, sha256)
        )
    """)
    connection.commit()
    return connection


def published_versions(state: sqlite3.Connection) -> set[tuple[str, str]]:
    return set(state.execute("SELECT source_key, sha256 FROM published_files").fetchall())


def mark_published(state: sqlite3.Connection, item: CompletedFile, topic: str) -> None:
    state.execute(
        "INSERT OR IGNORE INTO published_files(source_key, sha256, topic, published_at) "
        "VALUES (?, ?, ?, ?)",
        (item.source_key, item.sha256, topic, datetime.now().astimezone().isoformat(timespec="seconds")),
    )
    state.commit()


def publish_cycle(args: argparse.Namespace, state: sqlite3.Connection | None,
                  producer: Any | None) -> tuple[int, int]:
    """Publish newly completed intervals; return (published, already processed)."""
    files = read_successful_files(args.crawler_database, args.district)
    known = published_versions(state) if state is not None else set()
    published_count = 0
    skipped_count = 0
    LOG.info("found %d successful crawler file(s) in D%02d", len(files), args.district)

    for item in files:
        identity = (item.source_key, item.sha256)
        if identity in known:
            skipped_count += 1
            continue
        try:
            if not item.local_path or not item.sha256 or item.file_size is None:
                raise ValueError(f"D{item.district:02} {item.filename}: missing crawler integrity metadata")
            path = _resolve_local_file(item, args.input_root)
            size, digest = _file_digest(path)
            if size != item.file_size or digest.casefold() != item.sha256.casefold():
                raise ValueError(
                    f"D{item.district:02} {item.filename}: file size or SHA-256 differs from crawler record"
                )
            event = parse_tick(path, item)
        except (OSError, ValueError) as exc:
            LOG.error("skipping invalid D%02d %s: %s", item.district, item.filename, exc)
            continue

        topic = args.topic or f"pems.d{item.district:02}.station_ticks"
        if args.dry_run:
            print(f"D{item.district:02} {item.filename}: {event['station_count']} stations -> {topic}")
            published_count += 1
            continue

        try:
            message_key = f"D{item.district:02}:{event['timestamp']}".encode("utf-8")
            producer.send(topic, key=message_key, value=event).get(timeout=args.ack_timeout_seconds)
            assert state is not None
            mark_published(state, item, topic)
            known.add(identity)
            published_count += 1
            LOG.info("published D%02d %s (%d stations) to %s",
                     item.district, item.filename, event["station_count"], topic)
        except Exception:
            # Do not checkpoint unless Kafka acknowledged the message. This is
            # at-least-once delivery if the process stops between ACK and commit.
            LOG.exception("Kafka publish failed for D%02d %s; will retry next cycle",
                          item.district, item.filename)
            break

    return published_count, skipped_count


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Read completed PeMS crawler TXT files and publish normalized interval ticks to Kafka"
    )
    result.add_argument("--district", type=_positive_int,
                        default=int(os.getenv("PEMS_INGEST_DISTRICT", "4")))
    result.add_argument("--crawler-database", type=Path,
                        default=Path(os.getenv("PEMS_CRAWLER_DB", str(ROOT / "data/pems_crawler.sqlite3"))))
    result.add_argument("--input-root", type=Path,
                        default=Path(os.getenv("PEMS_CRAWLER_ROOT", str(ROOT / "data/raw/pems_realtime"))))
    result.add_argument("--state-database", type=Path,
                        default=Path(os.getenv("PEMS_INGEST_STATE_DB", str(ROOT / "data/pems_ingest_state.sqlite3"))))
    result.add_argument("--topic", default=os.getenv("PEMS_INGEST_TOPIC") or None,
                        help="override the default per-district topic")
    result.add_argument("--poll-seconds", type=_positive_int,
                        default=_positive_int(os.getenv("PEMS_INGEST_POLL_SECONDS", "30")))
    result.add_argument("--ack-timeout-seconds", type=_positive_int, default=30)
    result.add_argument("--once", action="store_true", help="process one cycle and exit")
    result.add_argument("--dry-run", action="store_true", help="validate and list files without Kafka or state writes")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.dry_run:
        publish_cycle(args, None, None)
        return 0

    # Import only when sending so dry-run works without kafka-python installed.
    from kafka import KafkaProducer

    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092").split(",")
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        acks="all",
        retries=5,
        compression_type="gzip",
        value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf-8"),
        request_timeout_ms=max(30000, args.ack_timeout_seconds * 1000),
    )
    state = initialize_state_database(args.state_database)
    try:
        while True:
            started = time.monotonic()
            try:
                count, skipped = publish_cycle(args, state, producer)
                LOG.info("cycle complete: published=%d already_published=%d", count, skipped)
            except (OSError, sqlite3.Error, RuntimeError, ValueError):
                LOG.exception("ingest cycle failed; files remain eligible for retry")
            if args.once:
                break
            time.sleep(max(0, args.poll_seconds - (time.monotonic() - started)))
    except KeyboardInterrupt:
        LOG.info("stopped by user")
    finally:
        producer.flush(timeout=args.ack_timeout_seconds)
        producer.close(timeout=args.ack_timeout_seconds)
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
