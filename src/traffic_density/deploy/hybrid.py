"""CPU serving for the exported STID density blend. No training runtime required."""
import json
import numpy as np

from traffic_density.features import HORIZONS
from traffic_density.density_blend import combine


class HybridDensity:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.weights = {k: archive[k] for k in archive.files if k != "metadata"}
            self.metadata = json.loads(archive["metadata"].item())
        if self.metadata["format"] != "stid-hybrid-1":
            raise ValueError("Unsupported density bundle")

    def predict(self, features, step):
        w, meta = self.weights, self.metadata
        n, h = len(features), len(HORIZONS)
        normalized = (features - w["mean"]) / w["scale"]
        times = (step + np.array(HORIZONS)) % len(w["calendar"])
        x = np.concatenate([
            np.repeat(normalized, h, axis=0),
            np.repeat(w["sensor_embedding.weight"], h, axis=0),
            np.tile(w["horizon_embedding.weight"][np.array(HORIZONS)-1], (n, 1)),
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
        return pred.astype(np.float32)
