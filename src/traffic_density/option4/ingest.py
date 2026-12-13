"""Archive and publish PeMS ticks with a durable file revision ledger."""

from __future__ import annotations

import argparse
import base64
import hashlib
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import time

from traffic_density import pems_crawler
from traffic_density.pems_ingest import load_sensor_mapping, parse_d04_file
from .contracts import encoded, identity, mapping_digest, namespace, topic, utc_now
from .topology import load_config


LOG = logging.getLogger(__name__)


class FilePublisher:
    def __init__(self, database, mapping, producer, scope, junctions=None):
        self.db, self.mapping, self.producer, self.scope = database, mapping, producer, scope
        self.mapping_hash = mapping_digest(mapping)
        self.junctions = junctions
        self.parse_mapping = junctions.parse_mapping(mapping) if junctions else mapping
        database.execute("""CREATE TABLE IF NOT EXISTS publications (
            sequence INTEGER PRIMARY KEY, file_id TEXT NOT NULL, checksum TEXT NOT NULL,
            revision INTEGER NOT NULL, received_at TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0,
            UNIQUE(file_id, checksum))""")
        columns = {row[1] for row in database.execute("PRAGMA table_info(publications)")}
        if "pruned" not in columns:
            database.execute("ALTER TABLE publications ADD COLUMN pruned INTEGER NOT NULL DEFAULT 0")
        database.commit()

    def prune_archived_versions(self, state: Path, db, days: int = 7):
        """Release local archive copies only after HDFS publication is acknowledged."""
        from datetime import timedelta

        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        folder = (state / "pems" / "D04").resolve()
        rows = self.db.execute("""
            SELECT file_id,checksum FROM publications
            WHERE sent=1 AND received_at<? AND pruned=0 ORDER BY sequence
            """, (cutoff,))
        completed = 0
        for file_id, checksum in rows.fetchall():
            filename = file_id.rsplit("/", 1)[-1]
            if not re.fullmatch(r"5minagg_\d{14}\.txt", filename, re.IGNORECASE):
                continue
            normal = folder / filename
            revised = normal.with_name(f"{normal.stem}_{checksum[:10]}{normal.suffix}")
            archived = db.archived_files.find_one({"_id": identity(self.scope, file_id, checksum)})
            if not archived:
                continue
            for candidate in (normal, revised):
                if (candidate.is_file() and not candidate.is_symlink()
                        and hashlib.sha256(candidate.read_bytes()).hexdigest() == checksum):
                    candidate.unlink()
            with self.db:
                self.db.execute("UPDATE files SET status='archived',local_path=NULL WHERE filename=? AND sha256=?",
                                (filename, checksum))
                self.db.execute("UPDATE publications SET pruned=1 WHERE file_id=? AND checksum=?", (file_id, checksum))
            completed += 1
            if completed == 128:
                break

    def publish(self, path: Path, file_id: str) -> None:
        with path.open("rb") as source:
            content = source.read(512 * 1024 + 1)
        if len(content) > 512 * 1024:
            raise ValueError(f"PeMS input exceeds the 512 KiB per-file budget: {path.name}")
        checksum = hashlib.sha256(content).hexdigest()
        file_id = f"{self.scope}/{file_id}"
        existing = self.db.execute(
            "SELECT revision,received_at,sent FROM publications WHERE file_id=? AND checksum=?",
            (file_id, checksum),
        ).fetchone()
        if existing is None:
            revision = self.db.execute(
                "SELECT coalesce(max(revision),0)+1 FROM publications WHERE file_id=?", (file_id,)
            ).fetchone()[0]
            received_at = utc_now()
            with self.db:
                self.db.execute(
                    "INSERT INTO publications(file_id,checksum,revision,received_at) VALUES (?,?,?,?)",
                    (file_id, checksum, revision, received_at),
                )
        else:
            revision, received_at, sent = existing
            if sent:
                return
        try:
            event = parse_d04_file(path, self.parse_mapping, allow_partial=True).event()
            if self.junctions:
                self.junctions.separate_context(event, len(self.mapping))
            event["timestamp"] = datetime.fromisoformat(event["timestamp"]).astimezone(timezone.utc).isoformat()
            destination = topic("raw")
        except (ValueError, UnicodeError) as exc:
            event = {"version": 2, "source": "PEMS_D04", "source_file": path.name, "reason": str(exc)}
            destination = topic("quarantine")
        event.update(namespace=self.scope, district="D04", file_id=file_id, checksum=checksum,
                     revision=revision, ingested_at=received_at, mapping_hash=self.mapping_hash,
                     original_b64=base64.b64encode(content).decode("ascii"))
        self.producer.send(destination, key=f"{self.scope}:D04".encode(), value=encoded(event)).get(timeout=30)
        with self.db:
            self.db.execute("UPDATE publications SET sent=1 WHERE file_id=? AND checksum=?", (file_id, checksum))
        LOG.info("Published file=%s revision=%s topic=%s", file_id, revision, destination)


def main():
    from kafka import KafkaProducer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, help="Local TXT fixture directory. Disables crawling.")
    parser.add_argument("--replay-delay", type=float, default=0)
    args = parser.parse_args()
    scope = namespace()
    if (args.replay_dir is None) != (scope == "live"):
        parser.error("Use the live namespace for crawling and a unique non-live namespace for replay")
    if args.replay_dir is not None and not args.replay_dir.is_dir():
        parser.error("Replay directory is missing")
    logging.basicConfig(level=logging.INFO)
    state = Path(os.getenv("INGEST_STATE_DIR", "/state"))
    state.mkdir(parents=True, exist_ok=True)
    mapping = load_sensor_mapping(os.environ["SENSOR_MAPPING_PATH"])
    junctions = load_config(os.getenv("VERIFIED_TOPOLOGY_PATH"), mapping)
    poll_seconds = max(1, int(os.getenv("CRAWL_INTERVAL_SECONDS", "300")))
    producer = KafkaProducer(bootstrap_servers=os.environ["KAFKA_BOOTSTRAP_SERVERS"].split(","),
                             acks="all", max_in_flight_requests_per_connection=1,
                             compression_type="lz4", max_block_ms=30000, retries=5,
                             buffer_memory=4 * 1024 * 1024)
    db = pems_crawler.initialize_database(state / "ingest.sqlite3")
    publisher = FilePublisher(db, mapping, producer, scope, junctions)
    try:
        if args.replay_dir:
            for path in sorted(args.replay_dir.glob("5minagg_*.txt")):
                publisher.publish(path, path.name)
                time.sleep(max(0, args.replay_delay))
            return
        settings = pems_crawler.parser().parse_args(["--output-dir", str(state / "pems")])
        refresh_interval = max(0, int(os.getenv("CRAWL_REFRESH_SECONDS", "3600")))
        last_refresh = None
        last_prune = None
        while True:
            started = time.monotonic()
            refresh = refresh_interval > 0 and (last_refresh is None or started - last_refresh >= refresh_interval)
            try:
                pems_crawler.run_cycle(settings, db, refresh_existing=refresh)
                if refresh:
                    last_refresh = started
            except Exception:
                LOG.exception("PeMS scan failed")
            files = db.execute("""
                SELECT f.filename,f.local_path FROM files f WHERE f.status='success'
                AND NOT EXISTS (SELECT 1 FROM publications p
                                WHERE p.file_id=? || f.filename AND p.checksum=f.sha256 AND p.sent=1)
                ORDER BY f.published_at, f.filename
                """, (scope + "/",))
            for file_id, path in files:
                publisher.publish(Path(path), file_id)
            if last_prune is None or started - last_prune >= 3600:
                try:
                    from .store import connect
                    archive_db = connect()
                    try:
                        publisher.prune_archived_versions(state, archive_db)
                    finally:
                        archive_db.client.close()
                    last_prune = started
                except Exception:
                    LOG.exception("Local staging retained because archive verification failed")
            time.sleep(max(0, poll_seconds - (time.monotonic() - started)))
    finally:
        db.close()
        producer.close(timeout=10)


if __name__ == "__main__":
    main()
