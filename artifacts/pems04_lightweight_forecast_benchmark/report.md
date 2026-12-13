# Lightweight PEMS04 forecasting benchmark

307 sensors, chronological 70%/30% split; 64 sampled test origins and horizons 15/30/60 minutes. Every method is scored on the same 19,648 sensor-origin pairs per horizon.

New models are fitted on training indices only. Test-time features use observations at or before their forecast origin. The direct models predict 15/30/60-minute targets in one pass; Graph AR recursively rolls 12 five-minute steps.

## Forecast performance

| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Graph AR recursive baseline | 24.887 | 36.955 | 11.54% | 0.9466 | 19,648 |
| 15 min | Chronos-2 | 19.840 | 31.994 | 9.20% | 0.9600 | 19,648 |
| 15 min | Persistence | 24.282 | 38.270 | 11.26% | 0.9428 | 19,648 |
| 15 min | Seasonal graph linear (direct) | 22.041 | 33.905 | 10.22% | 0.9551 | 19,648 |
| 15 min | STID-lite MLP | 19.640 | 30.470 | 9.11% | 0.9637 | 19,648 |
| 15 min | LightGBM global, shallow | 20.010 | 31.638 | 9.28% | 0.9609 | 19,648 |
| 30 min | Graph AR recursive baseline | 32.987 | 47.022 | 15.27% | 0.9142 | 19,648 |
| 30 min | Chronos-2 | 23.000 | 37.078 | 10.65% | 0.9467 | 19,648 |
| 30 min | Persistence | 29.656 | 45.273 | 13.73% | 0.9205 | 19,648 |
| 30 min | Seasonal graph linear (direct) | 27.750 | 41.378 | 12.84% | 0.9336 | 19,648 |
| 30 min | STID-lite MLP | 21.421 | 33.321 | 9.91% | 0.9569 | 19,648 |
| 30 min | LightGBM global, shallow | 22.533 | 35.588 | 10.43% | 0.9509 | 19,648 |
| 60 min | Graph AR recursive baseline | 45.984 | 63.176 | 21.45% | 0.8419 | 19,648 |
| 60 min | Chronos-2 | 29.493 | 46.830 | 13.76% | 0.9131 | 19,648 |
| 60 min | Persistence | 41.532 | 60.718 | 19.37% | 0.8540 | 19,648 |
| 60 min | Seasonal graph linear (direct) | 39.491 | 56.326 | 18.42% | 0.8743 | 19,648 |
| 60 min | STID-lite MLP | 24.730 | 37.191 | 11.53% | 0.9452 | 19,648 |
| 60 min | LightGBM global, shallow | 26.356 | 41.059 | 12.29% | 0.9332 | 19,648 |

## Latency and fitting cost

Inference time covers 64 warmed-up forecast calls for all 307 sensors and all three requested horizons, including feature construction and output scaling, but excludes file I/O and model loading. The 20,000-sensor value is a linear throughput projection, not a measured deployment result.

| Method | Fit/load seconds | Inference seconds (64 origins) | ms/origin | × Graph AR | Projected seconds / 20k sensors |
|---|---:|---:|---:|---:|---:|
| Chronos-2 | 1.92 | 320.300 | 5004.69 | 240.70× | 326.04 |
| Graph AR recursive baseline | 6.65 | 1.331 | 20.79 | 1.00× | 1.35 |
| Seasonal graph linear (direct) | 28.90 | 1.736 | 27.12 | 1.30× | 1.77 |
| STID-lite MLP | 11.92 | 0.024 | 0.38 | 0.02× | 0.02 |
| LightGBM global, shallow | 6.00 | 0.753 | 11.76 | 0.57× | 0.77 |

All three candidates measured below 1.30× Graph AR, under the 10× latency cap.

## Model notes

- **Seasonal graph linear (direct):** separate nonnegative linear equations for each horizon, using 12 recent self lags, same-time previous-day and previous-week flow, and upstream-neighbor mean lags. It does not recursively feed predictions back into itself.
- **STID-lite:** a compact shared MLP with 12 recent readings, sensor identity, target time-of-day, weekday, and horizon embeddings. Sensor normalization statistics are fitted on training data.
- **LightGBM global, shallow:** one pooled model per horizon; inputs include normalized self/seasonal/upstream lags, sensor identity, and cyclic calendar features. It uses a bounded tree depth and leaf count.
- **Chronos-2 and Graph AR reference scores** are reused from the existing benchmark; Chronos inference timing is the recorded CPU time from that run. Candidate latency was timed in this run on CPU.
- The 20,000-sensor projection assumes similar average graph degree, batch efficiency, and hardware. Benchmark the production hardware before treating it as an SLA.
- STID-lite's learned sensor embedding and LightGBM's sensor categories were trained for these 307 PEMS04 sensors. A 20,000-sensor deployment needs retraining or a design that handles unseen sensor IDs; the projection is only a throughput estimate.
- PEMS04 has 307 nodes. This benchmark does not establish performance on an actual 20,000-node graph.
