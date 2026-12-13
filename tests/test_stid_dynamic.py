"""Checks that STID trains and calendars work for non-307 sensor subsets."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Optional STID dependency is not installed")

from traffic_density.deploy.hybrid import HybridDensity
from traffic_density.stid import train_and_benchmark


class DynamicSTIDTest(unittest.TestCase):
    def test_training_metadata_tracks_subset_sensor_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = np.empty((260, 6, 3), dtype=np.float32)
            for step in range(raw.shape[0]):
                for sensor in range(raw.shape[1]):
                    raw[step, sensor] = [
                        100 + 20 * np.sin(step / 15) + sensor,
                        0.04 + 0.005 * sensor,
                        50 + 5 * np.cos(step / 20),
                    ]
            data_path = root / "subset.npz"
            np.savez_compressed(data_path, data=raw)
            graph_path = root / "graph.csv"
            graph_path.write_text("from,to,cost\n0,1,1\n1,2,1\n2,3,1\n3,4,1\n4,5,1\n")
            result = train_and_benchmark(
                data_path, graph_path, root / "model", max_train_origins=8,
                validation_origins=4, epochs=1, patience=1, batch_size=256,
                seed=7, torch_threads=1,
            )
            metadata = result["metadata"]
            self.assertEqual(metadata["dataset_shape"], [260, 6, 3])
            self.assertEqual(metadata["sensor_order"], list(range(6)))
            self.assertTrue((root / "model" / "stid_lite.pt").exists())

    def test_calendar_uses_local_weekday_and_rolls_into_next_week(self):
        monday_midnight = HybridDensity.calendar_indices("2026-12-14T00:00:00-08:00")
        sunday_last_slot = HybridDensity.calendar_indices("2026-12-20T23:55:00-08:00")
        np.testing.assert_array_equal(monday_midnight, [3, 6, 12])
        np.testing.assert_array_equal(sunday_last_slot, [2, 5, 11])


if __name__ == "__main__":
    unittest.main()
