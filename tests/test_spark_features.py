"""Check all Spark feature columns against the deployed NumPy contract."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stack"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_d04_269_subset import build_subset
from traffic_density.data import load_pems04
from traffic_density.deploy.prepare import export_batch_csv, export_neighbors
from traffic_density.features import FEATURE_NAMES, feature_matrix


@unittest.skipUnless(importlib.util.find_spec("pyspark"), "install PySpark to run Spark parity")
class SparkParity(unittest.TestCase):
    def test_real_data_parity_and_missing_interval(self):
        from pyspark.sql import SparkSession
        from spark_features import build_features, profile_rows, GRAPH, READINGS
        spark = (SparkSession.builder.master("local[2]").appName("D04-parity")
                 .config("spark.sql.shuffle.partitions", "2").config("spark.ui.enabled", "false")
                 .getOrCreate())
        self.addCleanup(spark.stop)
        spark.sparkContext.setLogLevel("ERROR")
        raw, graph = ROOT / "data/raw/pems04.npz", ROOT / "data/raw/distance.csv"
        data = load_pems04(raw, graph)
        with tempfile.TemporaryDirectory() as folder:
            history = Path(folder) / "history.csv"
            export_batch_csv(raw, graph, history, max_steps=28)
            readings = spark.read.schema(READINGS).option("header", True).csv(history.as_posix())
            edges = ",".join(f"({i},{i},'test',{slot},{int(n)})"
                             for i, row in enumerate(data.neighbors) for slot, n in enumerate(row))
            neighbors = spark.sql("SELECT * FROM VALUES " + edges +
                                  " AS g(sensor_id,station_id,mapping_evidence,slot,neighbor_id)")
            features = build_features(readings, neighbors)
            self.assertEqual(tuple(features.columns[-26:]), FEATURE_NAMES)
            results = features.orderBy("step", "sensor_id").collect()
            self.assertEqual(len(results), 16 * data.sensors)
            actual = np.array([row[-26:] for row in results])
            expected = np.vstack([feature_matrix(data, t) for t in range(12, 28)])
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
            gapped = build_features(readings.where("step != 7"), neighbors)
            self.assertEqual([r.step for r in gapped.select("step").distinct().orderBy("step").collect()],
                             list(range(20, 28)))

            directory = Path(folder)
            mapping = directory / "mapping.csv"
            build_subset(raw, graph, ROOT / "data/geo/d04_station_sensor_crosswalk.csv",
                         directory, mapping)
            subset_graph = directory / "distance_d04_subset.csv"
            export_neighbors(subset_graph, mapping, directory / "neighbors.csv")
            subset = load_pems04(directory / "pems04_d04_subset.npz", subset_graph)
            edges = (spark.read.schema(GRAPH).option("header", True)
                     .csv((directory / "neighbors.csv").as_posix()))
            table = build_features(readings, edges).cache()
            rows = table.orderBy("step", "sensor_id").collect()
            expected = np.vstack([feature_matrix(subset, t) for t in range(12, 28)])
            np.testing.assert_allclose([r[-26:] for r in rows], expected, rtol=2e-5, atol=2e-5)
            profiles = profile_rows(table).orderBy("sensor_id").collect()
            self.assertEqual(len(profiles), 269)
            density = subset.density[12:28].astype(np.float64)
            for lag in (3, 6, 12):
                expected = np.abs(density[lag:] - density[:-lag]).mean(axis=0)
                np.testing.assert_allclose([p[f"mae_{lag * 5}m"] for p in profiles],
                                           expected, atol=2e-5)
            for p in profiles:
                self.assertEqual(p.worst_horizon_min,
                                 max((15, 30, 60), key=lambda m: p[f"mae_{m}m"]))
            table.unpersist()
