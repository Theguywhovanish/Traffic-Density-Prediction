"""Screen historical D4 ramp candidates. Never create verified topology from proximity."""
from collections import Counter, defaultdict
import csv
import json
import numpy as np

from fetch_ramp_data import ROOT, inputs

OUT = ROOT / "artifacts/flow_audit"
DAY = 288
TRAIN = 21 * DAY
TEST = 26 * DAY


def match_tensor(flow, y, observed, ids):
    """Train-period Pearson scores with pairwise valid rows, no imputed input."""
    x = flow[:TRAIN].astype(np.float64)
    x -= x.mean(0)
    blocks = []
    for start in range(0, len(ids), 256):
        sl = slice(start, start + 256)
        m = observed[:TRAIN, sl].astype(np.float64)
        n = m.sum(0).clip(min=1)
        z = np.where(m, y[:TRAIN, sl], 0.).astype(np.float64)
        z -= m * (z.sum(0) / n)
        vx = (x*x).T @ m - (x.T @ m)**2 / n
        denom = np.sqrt(vx.clip(min=0) * (z*z).sum(0))
        blocks.append(np.divide(x.T @ z, denom, out=np.full_like(vx, -1.),
                                where=(denom > 0) & (n >= TRAIN * .8)))
    corr = np.concatenate(blocks, axis=1)
    best = corr.argmax(axis=1)
    counts = Counter(best)
    runner_up = np.partition(corr, -2, axis=1)[:, -2]
    return {int(ids[j]): {"tensor_index": i, "correlation": float(corr[i, j]),
                          "margin": float(corr[i, j] - runner_up[i])}
            for i, j in enumerate(best)
            if corr[i, j] >= .995 and corr[i, j] - runner_up[i] >= .005 and counts[j] == 1}


def triplets(stations):
    routes = defaultdict(list)
    for row in stations:
        routes[row["Fwy"], row["Dir"]].append(row)
    for (route, direction), group in routes.items():
        # Increasing absolute postmile is a candidate convention only.
        group.sort(key=lambda r: float(r["Abs_PM"]), reverse=direction in ("S", "W"))
        pm = [float(r["Abs_PM"]) for r in group]
        counts = Counter(pm)
        for i in range(1, len(group) - 1):
            up, ramp, down = group[i-1:i+2]
            if (ramp["Type"] not in ("OR", "FR") or up["Type"] != "ML" or down["Type"] != "ML"
                    or any(counts[x] != 1 for x in pm[i-1:i+2])
                    or abs(pm[i-1] - pm[i+1]) > .75):
                continue
            coord = "Latitude" if direction in ("N", "S") else "Longitude"
            if not up[coord] or not down[coord]:
                continue
            sign = 1 if direction in ("N", "E") else -1
            if sign * (float(down[coord]) - float(up[coord])) <= 0:
                continue
            yield up, ramp, down


def screen(y, good, ids, stations):
    index = {int(sid): i for i, sid in enumerate(ids)}
    rows = []
    candidates = list(triplets(stations))
    for up, ramp, down in candidates:
        sids = [int(r["ID"]) for r in (up, ramp, down)]
        if any(s not in index for s in sids):
            continue
        iu, ir, idn = [index[s] for s in sids]
        u, r, d = y[:, [iu, ir, idn]].astype(float).T
        valid = good[:, [iu, ir, idn]].all(1)
        # Keep real zeros. Reject dead stations using training rows only.
        if valid[:TRAIN].sum() < TRAIN * .5 or any(np.std(v[:TRAIN][valid[:TRAIN]]) < 1 for v in (u, r, d)):
            continue
        valid[1:] &= good[:-1, idn]
        mask = valid & (np.arange(len(valid)) >= TEST)
        validation = valid & (np.arange(len(valid)) >= TRAIN) & (np.arange(len(valid)) < TEST)
        if not mask.any() or validation.sum() < DAY:
            continue
        sign = 1 if ramp["Type"] == "OR" else -1
        balance = u + sign * r
        prior = np.roll(d, 1)
        def blend(candidate, weight):
            return np.maximum(0, prior + weight * (candidate - prior))
        def tune(candidate):
            return min(np.linspace(0, 1, 21), key=lambda w:
                       np.abs(blend(candidate, w)[validation] - d[validation]).mean())
        weight = tune(balance)
        copy_weight = tune(u)
        def mae(p):
            return float(np.abs(p[mask] - d[mask]).mean())
        rows.append(dict(route=up["Fwy"], direction=up["Dir"], ramp_type=ramp["Type"],
                         upstream=sids[0], ramp=sids[1], downstream=sids[2],
                         span_miles=round(abs(float(up["Abs_PM"])-float(down["Abs_PM"])), 4),
                         test_ticks=int(mask.sum()), prior_mae=mae(prior), copy_mae=mae(u),
                         balance_mae=mae(balance), weight=weight, copy_weight=copy_weight,
                         blend_mae=mae(blend(balance, weight)), copy_blend_mae=mae(blend(u, copy_weight))))
    return len(candidates), rows


def main():
    archive, snapshot = inputs()
    with snapshot.open(encoding="latin1") as stream:
        stations = list(csv.DictReader(stream, delimiter="\t"))
    with np.load(archive, allow_pickle=False) as data:
        ids = data["sensor_ids"].astype(int)
        y = data["y"]
        observed = data["observed"].astype(bool)
        pct = data["percent_observed"]
        times = data["timestamps"]
    if (y.shape != (31*DAY, len(ids)) or len(set(ids)) != len(ids)
            or not np.array_equal(times, 1514764800 + np.arange(31*DAY)*300)):
        raise ValueError("Unexpected monthly input")
    observed &= np.isfinite(y) & (y >= 0)
    good = observed & (pct == 100)
    with np.load(ROOT / "data/raw/pems04.npz", allow_pickle=False) as raw:
        matches = match_tensor(raw["data"][:, :, 0], y, observed, ids)
    candidates, rows = screen(y, good, ids, stations)
    report = dict(source="EvoXXLTraffic January 2018 District 4, provisional geometry only",
                  snapshot_counts=dict(Counter(r["Type"] for r in stations)),
                  timestamp_start=str(times[0]), timestamp_end=str(times[-1]),
                  candidates=candidates, scored=len(rows), test_ticks=sum(r["test_ticks"] for r in rows),
                  matches=len(matches), matched_types=dict(Counter(r["Type"] for r in stations if int(r["ID"]) in matches)),
                  both_mainlines_matched=sum(r["upstream"] in matches and r["downstream"] in matches for r in rows))
    if rows:
        for metric in ("prior_mae", "copy_mae", "balance_mae", "blend_mae", "copy_blend_mae"):
            report[metric] = float(np.mean([r[metric] for r in rows]))
        for metric in ("copy_mae", "prior_mae"):
            report["balance_beats_" + metric] = sum(r["balance_mae"] < r[metric] for r in rows)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "january_candidate_ids.json").write_text(json.dumps(matches, indent=2), encoding="utf-8")
    (OUT / "ramp_screen.json").write_text(json.dumps(dict(report, cases=rows), indent=2, allow_nan=False), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
