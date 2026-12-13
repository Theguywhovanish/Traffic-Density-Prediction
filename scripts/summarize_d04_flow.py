"""Summarize the paired January flow experiment and reject incomplete runs."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

FOLDER = Path(__file__).resolve().parents[1] / "artifacts/d04_forecast"
CONFIGS = [("zero", w) for w in (0., .01, .1, 1.)] + [("observed", .1)]
HORIZONS = ["all"] + [str(i) for i in range(5, 61, 5)]


def summarize(report):
    runs = report["runs"]
    expected = {(seed, mode, w) for seed in (42, 43, 44) for mode, w in CONFIGS}
    if len(runs) != len(expected) or {(r["seed"], r["mode"], r["weight"]) for r in runs} != expected:
        raise ValueError("Expected three distinct seeds for each of five configurations")
    rows = []
    for h in HORIZONS:
        for split in ("validation", "test"):
            for metric in ("n", "triples_n", "persistence_mae", "observed_gap", "downstream_persistence_mae"):
                if len({round(r[split][h][metric], 5) for r in runs}) != 1:
                    raise ValueError(f"Unpaired {metric} for {split} horizon {h}")
        for mode, w in CONFIGS:
            group = [r for r in runs if (r["mode"], r["weight"]) == (mode, w)]
            row = dict(horizon_minutes=h, target=mode if w else "none", weight=w,
                       validation_mae=mean(r["validation"][h]["mae"] for r in group))
            for k in group[0]["test"][h]:
                values = [r["test"][h][k] for r in group]
                row[k] = mean(values)
                if k in ("mae", "downstream_mae", "gap_mae"):
                    row[k + "_seed_sd"] = stdev(values)
            row["mae_gain_pct"] = 100*(1-row["mae"]/row["persistence_mae"])
            rows.append(row)
    return rows


def main():
    report = json.loads((FOLDER / "runs.json").read_text(encoding="utf-8"))
    rows = summarize(report)
    overall = [r for r in rows if r["horizon_minutes"] == "all"]
    best = min(overall, key=lambda r: r["validation_mae"])
    with (FOLDER / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in overall:
        print(r["target"], r["weight"], {k:round(r[k],5) for k in
              ("validation_mae","mae","mae_seed_sd","rmse","downstream_mae","predicted_gap","gap_mae","mae_gain_pct")})
    print("Selected by validation MAE", best["target"], best["weight"])
    for r in rows:
        if r["target"] == best["target"] and r["weight"] == best["weight"] and r["horizon_minutes"] in ("5","15","30","60"):
            print(r["horizon_minutes"], r["mae"], r["persistence_mae"], r["mae_gain_pct"])


if __name__ == "__main__":
    main()
