"""Focused checks for normalizing timestamped PeMS D04 aggregate files."""

import csv
from datetime import datetime, timedelta
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic_density.deploy.contracts import tick_to_array, validate_event_mapping
from traffic_density.deploy.ingest import send_available
from traffic_density.pems_ingest import SensorMap, parse_d04_file


class D04IngestTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.mapping = (
            SensorMap(0, 12, 400012, "high_confidence_historical_candidate"),
            SensorMap(1, 27, 400027, "forced_provisional_assignment"),
        )

    def tearDown(self):
        self.temporary.cleanup()

    def write_feed(self, rows):
        path = self.root / "5minagg_20261213055500.txt"
        with path.open("w", newline="", encoding="utf-8") as stream:
            stream.write("12/13/2026 05:55:00\n")
            writer = csv.writer(stream)
            writer.writerows(rows)
        return path

    def test_maps_station_rows_to_compact_model_order(self):
        path = self.write_feed([
            [400027, 25, ".02", 61.5, 1, 25],
            [900001, 12, ".01", 65, 1, 12],  # unrelated D04 station
            [400012, 40, ".04", 55, 2, 40],
        ])
        tick = parse_d04_file(path, self.mapping)
        np.testing.assert_allclose(tick.readings, [[40, .04, 55], [25, .02, 61.5]])
        event = tick.event()
        self.assertEqual(event["source"], "PEMS_D04")
        self.assertEqual([row["station_id"] for row in event["observations"]], [400012, 400027])
        self.assertEqual(tick.timestamp, "2026-12-13T05:55:00-08:00")
        mapping = [
            {"model_sensor_id": row.model_sensor_id,
             "source_sensor_id": row.source_sensor_id,
             "station_id": row.station_id}
            for row in self.mapping
        ]
        validate_event_mapping(event, mapping)
        np.testing.assert_allclose(tick_to_array(event, expected_sensors=2), tick.readings)

    def test_rejects_d04_event_with_wrong_source_identity_or_timestamp(self):
        path = self.write_feed([
            [400012, 40, ".04", 55],
            [400027, 25, ".02", 61.5],
        ])
        event = parse_d04_file(path, self.mapping).event()
        event["observations"][0]["source_sensor_id"] = 999
        model_mapping = [
            {"model_sensor_id": row.model_sensor_id,
             "source_sensor_id": row.source_sensor_id,
             "station_id": row.station_id}
            for row in self.mapping
        ]
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            validate_event_mapping(event, model_mapping)
        event = parse_d04_file(path, self.mapping).event()
        event["timestamp"] = "2026-12-13T06:00:00-08:00"
        with self.assertRaisesRegex(ValueError, "does not match"):
            tick_to_array(event, expected_sensors=2)

    def test_ingest_bootstraps_then_publishes_only_new_ticks(self):
        start = datetime(2026, 12, 13, 5, 0)
        for index in range(13):
            stamp = start + timedelta(minutes=5 * index)
            path = self.root / f"5minagg_{stamp:%Y%m%d%H%M%S}.txt"
            path.write_text(
                f"{stamp:%m/%d/%Y %H:%M:%S}\n400012,40,.04,55\n400027,25,.02,61.5\n",
                encoding="utf-8",
            )
        sent = []
        state = send_available(self.root, self.mapping, sent.append, {}, bootstrap_count=3)
        self.assertEqual([event["step"] for event in sent],
                         [parse_d04_file(self.root / f"5minagg_{(start + timedelta(minutes=5 * i)):%Y%m%d%H%M%S}.txt", self.mapping).step
                          for i in (10, 11, 12)])
        self.assertEqual(state["last_source_file"], "5minagg_20261213060000.txt")
        stamp = start + timedelta(minutes=65)
        path = self.root / f"5minagg_{stamp:%Y%m%d%H%M%S}.txt"
        path.write_text(
            f"{stamp:%m/%d/%Y %H:%M:%S}\n400012,40,.04,55\n400027,25,.02,61.5\n",
            encoding="utf-8",
        )
        send_available(self.root, self.mapping, sent.append, state, bootstrap_count=3)
        self.assertEqual(len(sent), 4)
        self.assertGreater(sent[-1]["step"], sent[-2]["step"])

    def test_cold_start_shows_partial_history_and_resets_on_gap(self):
        sent = []
        state = send_available(self.root, self.mapping, sent.append, {})
        self.assertEqual(sent, [])
        for minute in (0, 5, 15):
            stamp = datetime(2026, 12, 13, 5, minute)
            (self.root / f"5minagg_{stamp:%Y%m%d%H%M%S}.txt").write_text(
                f"{stamp:%m/%d/%Y %H:%M:%S}\n400012,40,.04,55\n400027,25,.02,61.5\n")
            if minute:
                send_available(self.root, self.mapping, sent.append, state)
                self.assertEqual(state["contiguous_ticks"], 2 if minute == 5 else 1)
        self.assertEqual(len(sent), 3)

    def test_rejects_incomplete_mapped_tick(self):
        path = self.write_feed([[400012, 40, ".04", 55]])
        with self.assertRaisesRegex(ValueError, "mapped stations missing"):
            parse_d04_file(path, self.mapping)

    def test_rejects_missing_station_measurement(self):
        path = self.write_feed([
            [400012, 40, ".04", 55],
            [400027, 25, "", 61.5],
        ])
        with self.assertRaisesRegex(ValueError, "Missing or invalid"):
            parse_d04_file(path, self.mapping)


if __name__ == "__main__":
    unittest.main()
