"""Forecast from actual received ticks, without loading unreplayed future data."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import joblib
import numpy as np

from traffic_density.data import TrafficData, build_neighbor_index, estimate_density
from traffic_density.features import FEATURE_NAMES, HORIZONS, LOOKBACK, feature_matrix


class StatefulForecaster:
    def __init__(self, model_path: str | Path, distance_path: str | Path,
                 sensors: int | None = None):
        self.hybrid = Path(model_path).suffix == ".npz"
        if self.hybrid:
            from .hybrid import HybridDensity
            self.model = HybridDensity(model_path)
            self.metadata = self.model.metadata
        else:
            loaded = joblib.load(model_path)  # only load the trusted, bundled model
            self.model = loaded["estimator"]
            self.metadata = loaded["metadata"]
        model_sensors = int(self.metadata["dataset_shape"][1])
        if sensors is None:
            sensors = model_sensors
        if (self.metadata["feature_names"] != list(FEATURE_NAMES)
                or model_sensors != sensors
                or self.metadata["horizons_steps"] != list(HORIZONS)):
            raise ValueError("Pretrained model incompatible with this event stream")
        self.neighbors = build_neighbor_index(Path(distance_path), sensors)
        self.sensors = sensors
        self.sensor_mapping = self.metadata.get("sensor_mapping", [])
        if self.sensor_mapping and len(self.sensor_mapping) != sensors:
            raise ValueError("Checkpoint sensor mapping does not match its sensor count")
        self.history: deque[tuple[int, np.ndarray, str]] = deque(maxlen=LOOKBACK + 1)

    def seed(self, rows: list[tuple]) -> None:
        """Use prior persisted observations only when they are contiguous."""
        self.history.clear()
        for row in rows:
            if len(row) == 2:
                step, readings = row
                timestamp = None
            else:
                step, readings, timestamp = row[:3]
            self.accept(step, readings, timestamp)

    def accept(self, step: int, readings: np.ndarray,
               timestamp: str | None = None) -> np.ndarray | None:
        if readings.shape != (self.sensors, 3):
            raise ValueError("Sensor-tick shape mismatch")
        if self.history:
            previous = self.history[-1][0]
            if step <= previous:
                return None  # duplicate/replayed tick
            if step != previous + 1:
                self.history.clear()
        if timestamp is None:
            timestamp = TrafficData.timestamp(step)
        self.history.append((int(step), readings.copy(), str(timestamp)))
        if len(self.history) != LOOKBACK + 1:
            return None
        window = np.stack([v for _, v, _ in self.history], axis=0)
        density = estimate_density(window[:, :, 0], window[:, :, 2])
        sample = TrafficData(raw=window, density=density, neighbors=self.neighbors)
        X = feature_matrix(sample, LOOKBACK, time_step_override=step,
                           calendar_timestamp=self.history[-1][2])
        if self.hybrid:
            return self.model.predict(X, step, timestamp=self.history[-1][2])
        return np.maximum(self.model.predict(X), 0.0).astype(np.float32)
