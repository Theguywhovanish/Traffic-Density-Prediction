"""Combine density estimates using predicted speed and validation-only parameters."""
import numpy as np


def combine(ratio, direct, speed, rule):
    """Inputs are aligned predictions, with no observed future speeds."""
    weight = np.where(speed < rule["threshold_mph"], rule["low_weight"], rule["high_weight"])
    return ratio + weight * (direct - ratio)


def select_rule(ratio, direct, speed, truth):
    """Minimize validation RMSE without increasing MAE over the floored ratio."""
    if (ratio.ndim != 1 or not ratio.size or
            any(x.shape != ratio.shape or not np.isfinite(x).all()
                for x in (ratio, direct, speed, truth))):
        raise ValueError("Expected aligned, finite nonempty validation vectors")
    err = ratio.astype(np.float64) - truth
    limit = np.abs(err).mean()
    best = np.square(err).mean()
    chosen = {"threshold_mph": 0, "low_weight": 0., "high_weight": 0.}
    for threshold in (3, 5, 10, 15, 20, 25, 30, 40, 50, 60, 90):
        low = speed < threshold
        if not low.any():
            continue
        scores = {}
        for w in (0., .25, .5, .75, 1.):
            e = err + w * (direct - ratio)
            scores[w] = [(np.abs(part).sum(), np.square(part).sum()) for part in (e[low], e[~low])]
        for lo, (left, _) in scores.items():
            for hi, (_, right) in scores.items():
                if hi > lo or (left[0] + right[0]) / len(err) > limit:
                    continue
                mse = (left[1] + right[1]) / len(err)
                if mse < best:
                    best = mse
                    chosen = {"threshold_mph": threshold, "low_weight": lo, "high_weight": hi}
    return chosen
