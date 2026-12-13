# CA-HIS 2017 forecasting scale benchmark

The HDF5 contains **8,600 unique station IDs**, not 10,000; all usable IDs (8,146) are included. The 70/30 chronological split trains through index 73,583 and tests from index 73,584 to 105,119.

The test set uses 64 evenly spaced forecast origins and horizons 15/30/60 minutes. Each model is scored on the same originally observed target cells (coverage 99.82% over active sensors).

## Performance

| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Observed samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Graph AR recursive (train-correlation graph) | 27.419 | 40.894 | 11.06% | 0.9464 | 520,394 |
| 15 min | Seasonal graph linear (direct) | 23.946 | 36.471 | 9.66% | 0.9573 | 520,394 |
| 15 min | STID-lite | 30.699 | 44.432 | 12.38% | 0.9367 | 520,394 |
| 15 min | LightGBM global shallow | 21.536 | 33.354 | 8.69% | 0.9643 | 520,394 |
| 15 min | Persistence | 24.688 | 37.757 | 9.96% | 0.9543 | 520,394 |
| 30 min | Graph AR recursive (train-correlation graph) | 35.692 | 51.293 | 14.40% | 0.9155 | 520,411 |
| 30 min | Seasonal graph linear (direct) | 30.166 | 45.090 | 12.17% | 0.9347 | 520,411 |
| 30 min | STID-lite | 31.694 | 46.905 | 12.79% | 0.9294 | 520,411 |
| 30 min | LightGBM global shallow | 24.887 | 38.354 | 10.04% | 0.9528 | 520,411 |
| 30 min | Persistence | 30.564 | 46.233 | 12.33% | 0.9314 | 520,411 |
| 60 min | Graph AR recursive (train-correlation graph) | 52.387 | 72.291 | 21.02% | 0.8332 | 520,397 |
| 60 min | Seasonal graph linear (direct) | 44.758 | 65.402 | 17.96% | 0.8635 | 520,397 |
| 60 min | STID-lite | 28.442 | 43.092 | 11.41% | 0.9407 | 520,397 |
| 60 min | LightGBM global shallow | 31.082 | 48.250 | 12.47% | 0.9257 | 520,397 |
| 60 min | Persistence | 45.258 | 67.565 | 18.16% | 0.8543 | 520,397 |

## Latency

Inference time includes feature preparation and model output for all active nodes at each origin; it excludes HDF5 loading and training. The 10,000-node column is a linear throughput projection from the measured CA-HIS run, not a 10,000-node measurement.

| Method | Setup (s; graph build included for graph models) | Inference / 64 origins (s) | ms/origin | × Graph AR | Projected / 10k sensors (s/origin) |
|---|---:|---:|---:|---:|---:|
| Graph AR recursive (train-correlation graph) | 23.01 | 3.263 | 50.99 | 1.00× | 0.06 |
| Seasonal graph linear (direct) | 70.04 | 0.492 | 7.68 | 0.15× | 0.01 |
| STID-lite | 50.79 | 0.273 | 4.27 | 0.08× | 0.01 |
| LightGBM global shallow | 54.59 | 1.391 | 21.74 | 0.43× | 0.03 |

## Data integrity and method notes

- CA-HIS time axis spans 2017 at 5-minute spacing. Train is `[0, 73584)`; test is `[73584, 105120)`. Train targets, normalization statistics, sampled fit origins, and graph correlations all end before the test split.
- Inputs replace missing flow with the latest earlier observation only. A missing target is not treated as truth: it is excluded from both fitting labels and test metrics. Zero flow remains a valid observed value.
- 454 station IDs with no observed value anywhere in the training split are excluded; their flow cannot be learned without past labels.
- The full CA-HIS file does not provide road coordinates/topology for all sensor IDs. Graph methods therefore use a directed top-k similarity graph from training-period correlations; it must not be interpreted as physical road connectivity.
- The test origins are spread across the held-out period rather than every 5-minute tick. Online inputs for each origin stop at that origin; graph AR rolls its own predictions forward.
- The table includes the current recursive Graph AR refit on the same CA data as the latency reference, plus the three requested alternatives. Chronos-2 was not re-run over 8,600 sensors.
