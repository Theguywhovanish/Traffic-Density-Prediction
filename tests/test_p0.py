"""Unit checks for publication, crawler failure and the local serving path."""

import json
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import URLError

import numpy as np

from traffic_density import pems_crawler
from traffic_density.deploy import analytics, local_db
from traffic_density.deploy.storage import commit_tick, previous_complete_ticks, rows_as_dict
from traffic_density.features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


class Collection:
    """In-memory test double for the two PyMongo operations used by analytics."""

    def __init__(self):
        self.docs = {}

    def replace_one(self, query, document, upsert):
        assert upsert
        self.docs[query["_id"]] = document.copy()

    def find_one(self, query, projection=None, sort=None):
        if sort:
            return self.docs[max(self.docs)] if self.docs else None
        return self.docs.get(query["_id"])


class P0Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.shared = Path(folder.name)

    def test_publication_retry_and_stream_deduplication(self):
        db = SimpleNamespace(manifests=Collection(), sensor_profiles=Collection(),
                             network_ticks=Collection())
        report = {"manifest": {"run_id": "a", "sensors": 2, "feature_rows": 8,
                               "feature_columns": list(FEATURE_NAMES), "split": "train"},
                  "profiles": [{"sensor_id": i, "rows": 4} for i in (5, 17)]}
        (self.shared / "features").mkdir()
        (self.shared / "features/report.json").write_text(json.dumps(report))
        (self.shared / "speed_output").mkdir()
        for batch in (1, 2):
            (self.shared / f"speed_output/batch_{batch:08d}.json").write_text(json.dumps(
                {"rows": [{"step": 45, "sensor_count": 2}, {"step": 46, "sensor_count": 307}]}))
        analytics.sync(db, self.shared, 2)
        analytics.sync(db, self.shared, 2)
        self.assertEqual(len(db.sensor_profiles.docs), 2)
        self.assertEqual(len(db.network_ticks.docs), 1)
        result = analytics.read_analytics(db, 17)
        self.assertEqual(result["sensor"]["sensor_id"], 17)
        self.assertEqual(result["latest_network"]["step"], 45)
        report["manifest"]["run_id"] = "b"
        report["profiles"].pop()
        with self.assertRaises(ValueError):
            analytics.publish_profiles(db, report, 2)
        self.assertEqual(analytics.read_analytics(db, 5)["manifest"]["run_id"], "a")

    def test_crawler_failure_propagates_and_recovers(self):
        status = self.shared / "status.json"
        args = ["--once", "--dry-run", "--status-file", str(status),
                "--log-file", str(self.shared / "test.log")]
        with patch.object(pems_crawler, "_configure_logging"), patch.object(
                pems_crawler, "run_cycle", side_effect=[URLError(socket.gaierror()), None]):
            with self.assertLogs("traffic_density.pems_crawler", "ERROR"):
                self.assertEqual(pems_crawler.main(args), 1)
            self.assertIn("DNS", json.loads(status.read_text())["last_error"])
            self.assertEqual(pems_crawler.main(args), 0)
            self.assertIsNone(json.loads(status.read_text())["last_error"])

    def test_direct_kafka_has_independent_checkpoint(self):
        db = SimpleNamespace(manifests=Collection(), sensor_profiles=Collection(),
                             network_ticks=Collection())
        db.manifests.docs["stream"] = {"filename": "batch_00005000.json"}
        output = self.shared / "kafka_speed_v1"
        output.mkdir()
        name = "batch_000000000001.json"
        (output / name).write_text(json.dumps({"rows": [{"step": 100, "sensor_count": 269}]}))
        with patch.dict("os.environ", SPEED_OUTPUT=str(output)):
            analytics.sync(db, self.shared)
        self.assertIn(100, db.network_ticks.docs)
        self.assertEqual(db.manifests.docs["stream:kafka_speed_v1"]["filename"], name)
        self.assertEqual(db.manifests.docs["stream"]["filename"], "batch_00005000.json")

    def test_local_database_history_idempotence_and_verification(self):
        path = self.shared / "test.db"
        local_db.initialize(path, ROOT / "stack/sql/001_schema.sql")
        with local_db.connect(path) as conn:
            for step in [10, 10, 11, 12, 13]:
                event = {"step": step, "timestamp": str(step), "source": "PEMS_D04",
                         "observations": [{"sensor_id": 0, "source_sensor_id": 19,
                                           "station_id": 401234}]}
                commit_tick(conn, event, np.array([[50., 0.1, 60.]]),
                            np.array([[12., 14., 16.]]), "STID Hybrid")
            self.assertEqual(len(previous_complete_ticks(conn, 14, 1, 4)), 4)
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS n, MAX(absolute_error) AS error FROM forecasts")
                self.assertEqual(rows_as_dict(cur), [{"n": 12, "error": 2.0}])
