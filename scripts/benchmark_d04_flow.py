"""Offline January D4 flow forecasting with provisional ramp constraints.

All models predict 12 future five-minute counts per station in one pass.
Only fully observed origin/label pairs enter paired metrics. These triples
are exploratory hypotheses, never exported as verified road connectivity.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fetch_ramp_data import FILES, PRE_JANUARY, inputs
from screen_ramps import DAY, TRAIN, TEST, triplets
from traffic_density.stid import target_calendar

H = 12
BATCH = 16
WEIGHTS = (0., .01, .1, 1.)
SEEDS = (42, 43, 44)


def origins(start, stop):
    # History may cross the split boundary, but labels may not.
    return np.arange(max(H - 1, start), stop - H)


def candidates(y, valid, ids, stations):
    lookup = {int(sid): j for j, sid in enumerate(ids)}
    nodes, signs = [], []
    for up, ramp, down in triplets(stations):
        keys = [int(row["ID"]) for row in (up, ramp, down)]
        if not all(key in lookup for key in keys):
            continue
        ix = [lookup[k] for k in keys]
        together = valid[:TRAIN, ix].all(1)
        if together.mean() < .5 or (y[:TRAIN, ix][together].std(0) < 1).any():
            continue
        nodes.append(ix)
        signs.append(1 if ramp["Type"] == "OR" else -1)
    if not nodes:
        raise ValueError("No eligible historical triples")
    return np.array(nodes), np.array(signs, dtype=np.float32)


class FlowSTID(nn.Module):
    """Flow-only STID variant with station ID, temporal features and direct horizons."""
    def __init__(self, stations):
        super().__init__()
        self.station = nn.Embedding(stations, 16)
        self.network = nn.Sequential(nn.Linear(2*H + 16 + 4, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, H))

    def forward(self, history, mask, calendar):
        n, sensors, _ = history.shape
        x = torch.cat([history, mask, self.station.weight.expand(n, -1, -1),
                       calendar[:, None].expand(-1, sensors, -1)], dim=-1)
        # Predict deviations from the last measurement, in train-scaled units.
        return F.softplus(history[:, :, -1:] + self.network(x), beta=20)


def residual(flow, ix, sign):
    up, ramp, down = ix
    return flow[:, up] + sign[None, :, None] * flow[:, ramp] - flow[:, down]


def complete(mask, ix):
    up, ramp, down = ix
    return mask[:, up] & mask[:, ramp] & mask[:, down]


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def balance_penalty(p, y, mask, ix, sign, mode):
    """Observed differences are a supervised training label, never an input."""
    mismatch = residual(p, ix, sign)
    if mode == "observed":
        mismatch = mismatch - residual(y, ix, sign)
    elif mode != "zero":
        raise ValueError("Unknown balance target")
    return masked_mean(mismatch.abs(), complete(mask, ix))


class Dataset:
    def __init__(self, device):
        archive, snapshot = inputs(files={"caches/pems04/2018/data.npz": FILES["caches/pems04/2018/data.npz"],
                                          **PRE_JANUARY})
        with np.load(archive, allow_pickle=False) as d:
            y, ids, t = d["y"], d["sensor_ids"], d["timestamps"]
            valid = d["observed"].astype(bool) & (d["percent_observed"] == 100) & np.isfinite(y) & (y >= 0)
        if (y.shape != (31*DAY, len(ids)) or len(np.unique(ids)) != len(ids)
                or not np.array_equal(t, 1514764800 + np.arange(len(y))*300)):
            raise ValueError("Wrong shape, station IDs or timestamps")
        with snapshot.open(encoding="latin1") as stream:
            nodes, signs = candidates(y, valid, ids, list(csv.DictReader(stream, delimiter="\t")))
        self.train = origins(0, TRAIN)
        self.val = origins(TRAIN, TEST)
        self.test = origins(TEST, len(t))
        self.scale = float(y[:TRAIN][valid[:TRAIN]].std(dtype=np.float64))
        warm = valid[:TRAIN].any(0)
        self.info = dict(stations=len(ids), train_stations=int(warm.sum()), train_valid=int(valid[:TRAIN].sum()),
                         validation_origins=len(self.val), test_origins=len(self.test), train_origins=len(self.train),
                         triples=len(nodes), on_ramps=int((signs == 1).sum()), flow_scale=self.scale,
                         trained_station_ids=ids[warm].tolist(), sensor_ids=ids.tolist(),
                         candidate_ids=ids[nodes].tolist(), ramp_sign=signs.tolist(),
                         topology="2017-12-22 proximity candidates, unverified, zero storage assumed")
        valid &= warm
        pair = np.zeros(len(ids), bool)
        valid_triples = np.zeros(len(nodes), bool)
        for h in range(1, H+1):
            m = valid[self.test] & valid[self.test+h]
            pair |= m.any(0)
            valid_triples |= m[:, nodes].all(2).any(0)
        self.info.update(test_stations=int(pair.sum()), scored_triples=int(valid_triples.sum()))
        self.ix = torch.as_tensor(nodes.T.copy(), device=device)
        self.sign = torch.as_tensor(signs, device=device)
        self.valid = torch.as_tensor(valid, device=device)
        self.flow = torch.as_tensor(np.where(valid, y, 0.).astype(np.float32), device=device) / self.scale
        self.calendar = torch.as_tensor(target_calendar(len(t)), device=device)
        self.window = self.flow.unfold(0, 2*H, 1)
        self.masks = self.valid.unfold(0, 2*H, 1)
        self.device = device

    def batch(self, model, steps):
        starts = steps - (H-1)
        window, masks = self.window[starts], self.masks[starts]
        pred = model(window[:, :, :H], masks[:, :, :H].float(), self.calendar[steps])
        return (pred, window[:, :, H:], window[:, :, H-1:H],
                masks[:, :, H-1:H] & masks[:, :, H:])


@torch.no_grad()
def score(model, data, times):
    model.eval()
    sums = torch.zeros(11, H, dtype=torch.float64, device=data.device)
    for steps in torch.as_tensor(times, device=data.device).split(BATCH):
        p, y, last, m = data.batch(model, steps)
        full = complete(m, data.ix)
        err, base = p - y, last - y
        def total(x, mask):
            return (x * mask).sum((0, 1))
        def gap(x):
            return total(residual(x, data.ix, data.sign).abs(), full)
        down = data.ix[2]
        sums += torch.stack([m.sum((0, 1)), total(err.abs(), m), total(err.square(), m),
                             total(base.abs(), m), full.sum((0, 1)), gap(p), gap(y),
                             total(err[:, down].abs(), full), total(base[:, down].abs(), full),
                             gap(last), gap(err)])
    n, ae, se, pe, k, delta, actual, down_err, down_base, prev_delta, gap_err = sums.cpu().numpy()
    if min(n.min(), k.min()) <= 0:
        raise ValueError("No valid forecast pairs or triples")
    def row(idx):
        scale = data.scale
        def avg(x, count=n):
            return float(x[idx].sum() / count[idx].sum() * scale)
        return dict(n=int(n[idx].sum()), mae=avg(ae), rmse=float(np.sqrt(avg(se)*scale)),
                    persistence_mae=avg(pe), triples_n=int(k[idx].sum()),
                    predicted_gap=avg(delta, k), observed_gap=avg(actual, k), persistence_gap=avg(prev_delta, k),
                    gap_mae=avg(gap_err, k), downstream_mae=avg(down_err, k),
                    downstream_persistence_mae=avg(down_base, k))
    return {"all": row(slice(None)), **{str((i+1)*5): row(i) for i in range(H)}}


def fit(data, seed, weight, epochs, mode):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FlowSTID(data.flow.shape[1]).to(data.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    val = data.val[np.linspace(0, len(data.val)-1, 160, dtype=int)]
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        batch = rng.permutation(data.train)
        model.train()
        for steps in torch.as_tensor(batch, device=data.device).split(BATCH):
            p, y, last, mask = data.batch(model, steps)
            fit_loss = masked_mean(F.smooth_l1_loss(p, y, reduction="none", beta=.1), mask)
            penalty = balance_penalty(p, y, mask, data.ix, data.sign, mode)
            optimizer.zero_grad(set_to_none=True)
            (fit_loss + weight * penalty).backward()
            optimizer.step()
        stats = score(model, data, val)["all"]
        history.append(stats["mae"])
        if stats["mae"] < best:
            best, selected = stats["mae"], epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    validation = score(model, data, data.val)
    result = dict(seed=seed, weight=weight, mode=mode, selected_epoch=selected, sampled_val_mae=history,
                  validation=validation, test=score(model, data, data.test))
    return result, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/d04_forecast")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Skip completed runs with compatible checkpoints")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Dataset(device)
    print({k:v for k,v in data.info.items() if not isinstance(v, list)}, device, flush=True)
    report = dict(data=data.info, device=device, torch_version=str(torch.__version__),
                  epochs=args.epochs, batch=BATCH, validation_sample=160, runs=[])
    saved = args.output / "runs.json"
    done = set()
    if args.resume and saved.exists():
        previous = json.loads(saved.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in report.items() if k != "runs"):
            raise ValueError("Dataset or configuration changed. Choose a separate output directory.")
        for run in previous["runs"]:
            key = run["seed"], run["mode"], run["weight"]
            seed, mode, weight = key
            file = args.output / f"seed{seed}_{mode}_lambda{weight}.pt"
            if not file.exists():
                continue
            ckpt = torch.load(file, weights_only=True, map_location="cpu")
            if ((ckpt["seed"], ckpt["mode"], ckpt["weight"]) != key or key in done
                    or ckpt["metadata"] != report["data"]):
                raise ValueError(f"Conflicting checkpoint {key}")
            FlowSTID(data.flow.shape[1]).load_state_dict(ckpt["state_dict"])
            report["runs"].append(run)
            done.add(key)
    print(f"Reusing {len(done)} completed runs", flush=True)
    for seed in SEEDS:
        for mode, weight in [("zero", w) for w in WEIGHTS] + [("observed", .1)]:
            if (seed, mode, weight) in done:
                continue
            result, state = fit(data, seed, weight, args.epochs, mode)
            report["runs"].append(result)
            print(seed, mode, weight, result["selected_epoch"], result["validation"]["all"]["mae"],
                  result["test"]["all"], flush=True)
            torch.save(dict(state_dict=state, seed=seed, weight=weight, mode=mode, metadata=data.info),
                       args.output / f"seed{seed}_{mode}_lambda{weight}.pt")
            pending = saved.with_suffix(".tmp")
            pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(saved)


if __name__ == "__main__":
    main()
