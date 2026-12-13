from __future__ import annotations

import unittest

import numpy as np

from traffic_density.cleaning import clean_tick, load_verified_topology
from traffic_density.data import TrafficData
from traffic_density.deploy.contracts import build_partial_tick, tick_to_array, tick_to_partial_array
from traffic_density.deploy.geography import coordinate_summary, load_sensor_coordinates


class PartialEventContractTests(unittest.TestCase):
    def test_v1_round_trip_is_unchanged(self):
        from traffic_density.deploy.contracts import build_tick

        raw = np.array([[0.0, 0.0, 40.0], [2.0, 0.1, 50.0]], dtype=np.float32)
        event = build_tick(raw, 20)
        np.testing.assert_array_equal(tick_to_array(event, 2), raw)

    def test_v2_encodes_missing_as_null_and_round_trips_mask(self):
        raw = np.array([[0.0, 0.0, 40.0], [np.nan, 0.2, 50.0]])
        event = build_partial_tick(raw, 20)
        self.assertIsNone(event["observations"][1]["flow"])
        values, mask = tick_to_partial_array(event, 2)
        self.assertTrue(mask[0, 0])  # observed zero is not missing
        self.assertFalse(mask[1, 0])
        self.assertTrue(np.isnan(values[1, 0]))
        with self.assertRaisesRegex(ValueError, "Incomplete sensor tick"):
            tick_to_array(event, 2)


class CausalCleanerTests(unittest.TestCase):
    def test_last_value_is_bounded_and_other_channels_stay_missing(self):
        raw = np.array([[np.nan, np.nan, np.nan], [0.0, 0.0, 40.0]])
        history = np.array([[12.0, 5.0], [14.0, 0.0]])
        result = clean_tick(raw, tick=12, history_flow=history,
                            history_steps=np.array([10, 11]), max_age_steps=3)
        self.assertEqual(result.values[0, 0], 14.0)
        self.assertTrue(np.isnan(result.values[0, 1]))
        self.assertTrue(np.isnan(result.values[0, 2]))
        self.assertTrue(result.observed_mask[1, 0])  # preserve real zero
        self.assertEqual(result.provenance[0]["method"], "causal_last_observation")
        self.assertIsNone(result.event_observations()[0]["occupancy"])

    def test_unverified_topology_is_rejected(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "topology.json"
            path.write_text(json.dumps({"verified": False, "junctions": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "verified=true"):
                load_verified_topology(path, 3)

    def test_multiple_missing_nodes_are_solved_together_from_verified_merge(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "topology.json"
            path.write_text(json.dumps({"verified": True, "source": "reviewed junction list",
                                        "junctions": [{"id": "J1", "incoming": [0, 1],
                                                       "outgoing": [2]}]}), encoding="utf-8")
            topology = load_verified_topology(path, 3)
        raw = np.array([[np.nan, 0.1, 50.0], [np.nan, 0.1, 50.0],
                        [10.0, 0.1, 50.0]])
        history = np.array([[3.0, 5.0, 8.0], [4.0, 6.0, 10.0]])
        result = clean_tick(raw, tick=2, history_flow=history,
                            history_steps=np.array([0, 1]), topology=topology)
        self.assertAlmostEqual(float(result.values[0, 0] + result.values[1, 0]), 10.0, places=3)
        self.assertTrue(all(row["method"] == "junction_constrained_nnls" for row in result.provenance))
        self.assertEqual(result.provenance[0]["junction_ids"], ["J1"])


class GeographicCrosswalkTests(unittest.TestCase):
    def test_estimates_are_separate_from_station_matches(self):
        import tempfile
        from pathlib import Path
        from traffic_density.deploy.geography import coordinate_summary, load_sensor_coordinates

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "locations.csv"
            header = "sensor_id,latitude,longitude,station_id,location_method,candidate_count\n"
            path.write_text(header + "0,37,-122,400031,exact_flow,1\n1,38,-122,,estimated,3\n")
            rows = load_sensor_coordinates(path, 2)
            self.assertNotIn("station_id", rows[1])
            summary = coordinate_summary(rows, 2)
            self.assertEqual(summary["estimated_locations"], 1)
            self.assertEqual(summary["unique_flow_matches"], 1)
            path.write_text(header + "0,37,-122,400031,estimated,3\n")
            with self.assertRaisesRegex(ValueError, "station ID"):
                load_sensor_coordinates(path, 2)

    def test_loads_coordinates_by_sensor_id_and_counts_exact_overlaps(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coordinates.csv"
            path.write_text(
                "sensor_id,station_id,latitude,longitude,match_correlation\n"
                "2,40002,37.5,-122.1,0.999\n"
                "0,40000,37.5,-122.1,0.998\n",
                encoding="utf-8",
            )
            coordinates = load_sensor_coordinates(path, sensor_count=3)
        self.assertEqual([row["sensor_id"] for row in coordinates], [2, 0])
        summary = coordinate_summary(coordinates, sensor_count=3)
        self.assertEqual(summary["mapped_sensors"], 2)
        self.assertEqual(summary["duplicate_coordinate_groups"], 1)
        self.assertEqual(summary["duplicate_coordinate_excess_sensors"], 1)
        self.assertEqual(summary["missing_coordinates"], 1)

    def test_rejects_duplicate_or_out_of_range_sensor_ids(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coordinates.csv"
            path.write_text(
                "sensor_id,latitude,longitude\n0,37.5,-122.1\n0,37.6,-122.2\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate sensor_id"):
                load_sensor_coordinates(path, sensor_count=3)
            path.write_text("sensor_id,latitude,longitude\n3,37.5,-122.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside 0..2"):
                load_sensor_coordinates(path, sensor_count=3)


if __name__ == "__main__":
    unittest.main()
