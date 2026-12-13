# CA-HIS 2017 forecasting scale benchmark

The HDF5 contains **8,600 unique station IDs**, not 10,000; all usable IDs (8,146) are included. The 70/30 chronological split trains through index 73,583 and tests from index 73,584 to 105,119.

The test set uses 64 forecast origins selected with the `hour-stratified` strategy and horizons 15/30/60 minutes. Each model is scored on the same originally observed target cells (coverage 99.82% over active sensors).

## Performance

| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Observed samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Graph AR recursive (train-correlation graph) | 28.856 | 43.275 | 11.57% | 0.9431 | 520,480 |
| 15 min | Seasonal graph linear (direct) | 25.246 | 39.212 | 10.12% | 0.9533 | 520,480 |
| 15 min | STID-lite | 28.923 | 43.351 | 11.60% | 0.9429 | 520,480 |
| 15 min | LightGBM global shallow | 22.540 | 35.213 | 9.04% | 0.9623 | 520,480 |
| 15 min | Persistence | 25.786 | 39.768 | 10.34% | 0.9520 | 520,480 |
| 30 min | Graph AR recursive (train-correlation graph) | 37.112 | 53.708 | 14.80% | 0.9126 | 520,473 |
| 30 min | Seasonal graph linear (direct) | 31.413 | 47.743 | 12.52% | 0.9309 | 520,473 |
| 30 min | STID-lite | 27.862 | 41.717 | 11.11% | 0.9473 | 520,473 |
| 30 min | LightGBM global shallow | 25.698 | 40.184 | 10.25% | 0.9511 | 520,473 |
| 30 min | Persistence | 31.420 | 48.292 | 12.53% | 0.9293 | 520,473 |
| 60 min | Graph AR recursive (train-correlation graph) | 53.820 | 74.975 | 21.15% | 0.8284 | 520,478 |
| 60 min | Seasonal graph linear (direct) | 47.057 | 68.767 | 18.49% | 0.8557 | 520,478 |
| 60 min | STID-lite | 29.948 | 44.817 | 11.77% | 0.9387 | 520,478 |
| 60 min | LightGBM global shallow | 32.115 | 49.639 | 12.62% | 0.9248 | 520,478 |
| 60 min | Persistence | 47.060 | 71.162 | 18.49% | 0.8454 | 520,478 |

## Latency

Inference time includes feature preparation and model output for all active nodes at each origin; it excludes HDF5 loading and training. The 10,000-node column is a linear throughput projection from the measured CA-HIS run, not a 10,000-node measurement.

| Method | Setup (s; graph build included for graph models) | Inference / test origins (s) | ms/origin | × Graph AR | Projected / 10k sensors (s/origin) |
|---|---:|---:|---:|---:|---:|
| Graph AR recursive (train-correlation graph) | 20.36 | 3.266 | 51.03 | 1.00× | 0.06 |
| Seasonal graph linear (direct) | 67.05 | 0.504 | 7.88 | 0.15× | 0.01 |
| STID-lite | 66.42 | 0.420 | 6.56 | 0.13× | 0.01 |
| LightGBM global shallow | 89.17 | 2.881 | 45.01 | 0.88× | 0.06 |

## Data integrity and method notes

- CA-HIS time axis spans 2017 at 5-minute spacing. Train is `[0, 73584)`; test is `[73584, 105120)`. Train targets, normalization statistics, sampled fit origins, and graph correlations all end before the test split.
- Inputs replace missing flow with the latest earlier observation only. A missing target is not treated as truth: it is excluded from both fitting labels and test metrics. Zero flow remains a valid observed value.
- 454 station IDs with no observed value anywhere in the training split are excluded; their flow cannot be learned without past labels.
- The full CA-HIS file does not provide road coordinates/topology for all sensor IDs. Graph methods therefore use a directed top-k similarity graph from training-period correlations; it must not be interpreted as physical road connectivity.
- Origin selection: hour-stratified; median gap 85 minutes and maximum gap 39,050 minutes (~27.1 days). The sample uses 2017-09-26, 2017-10-24, 2017-11-20, and 2017-12-18, with 16 origins per date and 2–3 origins in each hour-of-day bin. The maximum gap is between representative dates. This remains a sampled evaluation, not a full rolling replay. Online inputs for each origin stop at that origin; graph AR rolls its own predictions forward.
- The table includes the current recursive Graph AR refit on the same CA data as the latency reference, plus the three requested alternatives. Chronos-2 was not re-run over 8,600 sensors.
