"""CPU serving for the exported STID density blend. No training runtime required."""
import json
from datetime import datetime
import numpy as np

from traffic_density.features import HORIZONS
from traffic_density.density_blend import combine


class HybridDensity:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.weights = {k: archive[k] for k in archive.files if k != "metadata"}
            self.metadata = json.loads(archive["metadata"].item())
        if self.metadata["format"] not in ("stid-hybrid-1", "stid-hybrid-2"):
            raise ValueError("Unsupported density bundle")
        self.horizons = tuple(self.metadata["horizons_steps"])
        expected = HORIZONS if self.metadata["format"] == "stid-hybrid-1" else tuple(range(1, 13))
        if self.horizons != expected or len(self.metadata["rules"]) != len(expected):
            raise ValueError("Incompatible density horizons")

    @staticmethod
    def calendar_indices(timestamp: str, horizons=HORIZONS) -> np.ndarray:
        """Map target times to the Monday-based local calendar used in training."""
        local_time = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        slot_of_week = local_time.weekday() * 288 + local_time.hour * 12 + local_time.minute // 5
        return (slot_of_week + np.asarray(horizons, dtype=np.int64)) % (7 * 288)

    def predict(self, features, step, timestamp: str | None = None):
        return self.predict_metrics(features, step, timestamp)[..., 3]

    def predict_metrics(self, features, step, timestamp: str | None = None):
        w, meta = self.weights, self.metadata
        n, h = len(features), len(self.horizons)
        normalized = (features - w["mean"]) / w["scale"]
        if timestamp is None:
            times = (step + np.array(self.horizons)) % len(w["calendar"])
        else:
            times = self.calendar_indices(timestamp, self.horizons)
        x = np.concatenate([
            np.repeat(normalized, h, axis=0),
            np.repeat(w["sensor_embedding.weight"], h, axis=0),
            np.tile(w["horizon_embedding.weight"][np.array(self.horizons)-1], (n, 1)),
            np.tile(w["calendar"][times], (n, 1)),
        ], axis=1)

        def linear(x, key):
            return x @ w[key + ".weight"].T + w[key + ".bias"]

        x = np.maximum(0., linear(x, "network.0"))
        x = np.maximum(0., linear(x, "network.2"))
        raw = linear(x, "network.4") * w["target_scale"] + w["target_mean"]
        speed = (np.logaddexp(0., raw[:, 2]) + 1e-3).reshape(n, h)
        flow = np.logaddexp(0., raw[:, 0]).reshape(n, h)
        ratio = 12 * flow / np.maximum(speed, meta["floor_mph"])
        z = linear(np.maximum(0., linear(x, "head.0")), "head.2")
        direct = np.logaddexp(0., z).reshape(n, h) * meta["density_scale"]
        pred = np.column_stack([combine(ratio[:, j], direct[:, j], speed[:, j], rule)
                                for j, rule in enumerate(meta["rules"])])
        if pred.shape != (n, h) or not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError("Invalid STID forecast")
        occupancy = np.exp(-np.logaddexp(0., -raw[:, 1])).reshape(n, h)
        return np.stack((flow, occupancy, speed, pred), axis=-1).astype(np.float32)
