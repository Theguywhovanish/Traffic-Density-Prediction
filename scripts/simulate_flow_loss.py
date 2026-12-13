"""Controlled STID-lite loss experiment on simulated junctions only. No PEMS04 IDs."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density.data import TrafficData, estimate_density
from traffic_density.pipeline import chronological_boundaries
from traffic_density.stid import STIDLite, HORIZONS, _valid_origins, _features_for_origins, target_calendar


# Two compact junctions with negligible storage. The common link is sensor 2.
INCIDENCE = torch.tensor([[1., 1., -1., 0., 0.], [0., 0., 1., -1., -1.]])
WEIGHTS = (0., .01, .1, 1.)


def fixture():
    rng = np.random.default_rng(123)
    t = np.arange(288 * 21)
    angle = 2 * np.pi * t / 288
    main = rng.poisson(170 + 70 * np.sin(angle - 2) + 35 * np.cos(2 * angle))
    ramp = rng.poisson(42 + 18 * np.sin(angle - 1))
    shared = main + ramp
    exit_flow = rng.binomial(shared, .24 + .1 * np.sin(angle))
    q = np.column_stack([main, ramp, shared, shared - exit_flow, exit_flow])
    speed = np.clip(68 - .07 * q + rng.normal(size=q.shape), 10, 80)
    raw = np.stack((q, q / 1500., speed), axis=2).astype(np.float32)
    neighbors = np.array([[2], [2], [0], [2], [2]])
    return TrafficData(raw, estimate_density(raw[:, :, 0], raw[:, :, 2]), neighbors)


def experiment(data, seed):
    a, b = chronological_boundaries(data.steps)
    rng = np.random.default_rng(seed)
    train = np.sort(rng.choice(_valid_origins(0, a), 512, replace=False))
    val = _valid_origins(a, b)
    val = val[np.linspace(0, len(val)-1, 128, dtype=int)]
    test = _valid_origins(b, data.steps)
    calendar = torch.from_numpy(target_calendar(data.steps))
    xt = torch.from_numpy(_features_for_origins(data, train))
    mu, sd = xt.mean((0, 1)), xt.std((0, 1)).clamp_min(1e-6)
    raw = torch.from_numpy(data.raw)
    mean, scale = raw[:a].mean((0, 1)), raw[:a].std((0, 1))
    reference = (raw[:a, :, 0] @ INCIDENCE.clamp_min(0).T).mean(0)
    assert (raw[:, :, 0] @ INCIDENCE.T).abs().max() == 0

    def groups(origins):
        # Group all sensors for the same forecast origin and horizon.
        x = torch.from_numpy(_features_for_origins(data, origins))
        x = ((x - mu) / sd).repeat_interleave(len(HORIZONS), dim=0)
        h = torch.arange(len(HORIZONS)).repeat(len(origins))
        target = torch.from_numpy(origins).long().repeat_interleave(len(HORIZONS)) + h + 1
        return x, h, calendar[target], raw[target]

    train_set, val_set, test_set = map(groups, (train, val, test))

    def evaluate(model, batch):
        x, h, cal, y = batch
        p = model(x.flatten(0, 1), torch.arange(data.sensors).repeat(len(h)),
                  h.repeat_interleave(data.sensors), cal.repeat_interleave(data.sensors, 0)).reshape_as(y)
        residual = p[:, :, 0] @ INCIDENCE.T
        return (F.smooth_l1_loss((p - y) / scale, torch.zeros_like(y)),
                (residual.abs() / reference).mean(),
                (p[:, :, 0] - y[:, :, 0]).abs().mean(), residual.abs().mean())

    results = []
    for weight in WEIGHTS:
        torch.manual_seed(seed)
        model = STIDLite(len(mu), data.sensors, mean, scale)
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        best = float("inf")
        for epoch in range(12):
            model.train()
            for ix in torch.randperm(len(train_set[0])).split(512):
                fit, balance, _, _ = evaluate(model, tuple(t[ix] for t in train_set))
                opt.zero_grad(set_to_none=True)
                (fit + weight * balance).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_mae = evaluate(model, val_set)[2].item()
                if val_mae < best:
                    best = val_mae
                    best_epoch = epoch + 1
                    state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        with torch.no_grad():
            _, _, mae, residual = evaluate(model, test_set)
        row = dict(seed=seed, weight=weight, epoch=best_epoch, validation_flow_mae=best,
                   test_flow_mae=mae.item(), test_mean_abs_imbalance=residual.item())
        print(row, flush=True)
        results.append(row)
    return results


def main():
    torch.set_num_threads(4)
    data = fixture()
    rows = [row for seed in (42, 43, 44) for row in experiment(data, seed)]
    averages = [{**{"weight": w}, **{key: float(np.mean([r[key] for r in rows if r["weight"] == w]))
                 for key in ("validation_flow_mae", "test_flow_mae", "test_mean_abs_imbalance")}}
                for w in WEIGHTS]
    report = dict(dataset="Simulated merge and split with exact zero storage, not PEMS04",
                  test_origins=len(_valid_origins(chronological_boundaries(data.steps)[1], data.steps)),
                  selected_weight=min(averages, key=lambda r: r["validation_flow_mae"])["weight"],
                  means=averages, runs=rows)
    out = ROOT / "artifacts/flow_audit/simulated_loss.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(averages)


if __name__ == "__main__":
    main()
