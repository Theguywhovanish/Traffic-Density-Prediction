"""Use Spark's file source to exercise the same Kafka value decoding and state."""

from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stack"))
sys.path.insert(0, str(ROOT / "scripts"))
from verify_p0 import check_stream


class DeploymentChecks(unittest.TestCase):
    def test_live_workers_and_consistent_ticks_required(self):
        progress = {"master": "spark://spark-master:7077", "sources": ["KafkaV2[Subscribe]"],
                    "topic": "pems04.d04_live_ticks", "event_time": {"watermark": "2026-12-13T08:00:00Z"},
                    "reported_at": datetime.now(timezone.utc).isoformat(), "query_id": "abc",
                    "application_id": "app-1",
                    "checkpoint": "hdfs://namenode:8020/traffic/d04/checkpoints/kafka-speed-v1"}
        status = {"spark_stream": progress, "last_step": 7,
                  "spark_speed_latest": {"step": 7, "sensor_count": 269}}
        result = {"sensor": {"worst_horizon_min": 60}, "latest_network": {"step": 7}}
        workers = [{"id": str(i), "hostPort": f"worker-{i}:1000",
                    "isActive": True, "completedTasks": 1} for i in (1, 2)]
        with patch("verify_p0.compose", side_effect=["", json.dumps(workers)]):
            self.assertEqual(check_stream(status, result)["step"], 7)
        with patch("verify_p0.compose", side_effect=["", json.dumps(workers[:1])]):
            with self.assertRaisesRegex(RuntimeError, "both worker"):
                check_stream(status, result)
        result["latest_network"]["step"] = 6
        with self.assertRaisesRegex(RuntimeError, "agree"):
            check_stream(status, result)


def sample(index):
    stamp = datetime(2026, 12, 13, 8, tzinfo=timezone.utc) + timedelta(minutes=5 * index)
    return {"step": int(stamp.timestamp() // 300), "timestamp": stamp.isoformat(),
            "version": 2, "source": "PEMS_D04",
            "observations": [{"sensor_id": i, "station_id": 400010 + i, "source_sensor_id": 10 + i,
                              "flow": 30 + 10 * i, "speed": 60, "occupancy": .04}
                             for i in range(2)]}


@unittest.skipUnless(importlib.util.find_spec("pyspark"), "requires PySpark 3.5")
class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession
        cls.spark = (SparkSession.builder.master("local[2]").appName("P1-stream-test")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.session.timeZone", "UTC")
                     .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.addClassCleanup(cls.spark.stop)
        cls.ids = [(0, 10, 400010), (1, 11, 400011)]

    def test_decoding_and_validation(self):
        from spark_kafka import decode_ticks, load_identities
        self.assertEqual(len(load_identities(ROOT / "data/geo/d04_269_sensor_mapping.csv")), 269)
        events = [sample(i) for i in range(9)]
        events[0]["observations"].reverse()
        events[1]["observations"][0]["speed"] = 0
        events[2]["observations"][0]["station_id"] = 42
        events[3]["observations"].pop()
        events[4]["timestamp"] = events[0]["timestamp"]
        events[5]["observations"][0]["occupancy"] = None
        events[6]["observations"][0] = events[6]["observations"][1]
        events[7]["source"] = "PEMS04"
        events[8]["timestamp"] = "malformed"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "records.txt"
            path.write_text("invalid\n" + "\n".join(map(json.dumps, events)))
            rows = decode_ticks(self.spark.read.text(path.as_posix()), self.ids).collect()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].mean_density, 7.0)
        self.assertEqual(rows[0].max_density, 8.0)

    def test_full_d04_envelope(self):
        from spark_kafka import decode_ticks, load_identities
        from traffic_density.pems_ingest import D04Tick, load_sensor_mapping
        import numpy as np
        mapping = ROOT / "data/geo/d04_269_sensor_mapping.csv"
        sensors = load_sensor_mapping(mapping)
        with np.load(ROOT / "data/raw/pems04.npz") as data:
            readings = data["data"][0, [r.source_sensor_id for r in sensors], :]
        stamp = datetime.fromisoformat("2018-01-01T00:00:00-08:00")
        event = D04Tick(int(stamp.timestamp() // 300), stamp.isoformat(), "test.txt",
                        readings, sensors).event()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tick.txt"
            path.write_text(json.dumps(event))
            rows = decode_ticks(self.spark.read.text(path.as_posix()), load_identities(mapping)).collect()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].sensor_count, 269)
        self.assertAlmostEqual(rows[0].mean_speed, float(readings[:, 2].mean()), places=4)
        self.assertAlmostEqual(rows[0].mean_density,
                               float((12 * readings[:, 0] / readings[:, 2]).mean()), places=4)

    @unittest.skipIf(os.name == "nt" and not (os.getenv("HADOOP_HOME") or
                     os.getenv("TEST_SPARK_CHECKPOINTS")), "requires Hadoop local filesystem support")
    def test_watermark_and_checkpoint_restart(self):
        from spark_kafka import unique_ticks, start
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder, output = root / "input", root / "output"
            folder.mkdir()
            checkpoint = (root / "state").as_posix()

            def run(indices):
                if indices:
                    name = folder / f"input_{len(list(folder.glob('*.txt')))}.txt"
                    name.write_text("\n".join(json.dumps(sample(i)) for i in indices))
                source = self.spark.readStream.text(folder.as_posix())
                query = start(unique_ticks(source, self.ids), output, checkpoint, bounded=True)
                try:
                    self.assertTrue(query.awaitTermination(120))
                    return query.id
                finally:
                    query.stop()

            initial = run([0, 0, 1])
            self.assertEqual(initial, run([6]))
            # Watermark = step 3. Step 2 is too late, 4 is allowed, 6 is a
            # duplicate from before restart, 7 is new and repeated in this batch.
            self.assertEqual(initial, run([2, 4, 6, 7, 7]))
            self.assertEqual(initial, run([]))
            rows = [r["step"] for p in output.glob("batch_*.json")
                    for r in json.loads(p.read_text())["rows"]]
            self.assertEqual(sorted(rows), [sample(i)["step"] for i in (0, 1, 4, 6, 7)])
            self.assertEqual(json.loads((output / "latest.json").read_text())["step"], sample(7)["step"])

    def test_output_retry_and_late_arrival(self):
        from spark_kafka import publish
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            publish(out, 0, [{"step": 6}])
            publish(out, 0, [{"step": 6}])
            publish(out, 1, [{"step": 5}])
            publish(out, 2, [])
            self.assertEqual(len(list(out.glob("batch_*.json"))), 2)
            self.assertEqual(json.loads((out / "latest.json").read_text())["step"], 6)
