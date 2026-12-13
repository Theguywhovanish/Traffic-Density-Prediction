# Online CA-HIS imputation with the PEMS04 graph

Compared 640 causal holdouts across 266 mapped sensors. Each prediction uses only values strictly earlier than the timestamp being imputed.

PEMS04 station-ID crosswalk: 267/307 nodes (249 high-confidence, 18 medium-confidence); 266 meet the CA-HIS coverage threshold. 40 node identities remain unresolved.

Calibration rolls over the trailing 28 days and ends immediately before each gap. Graph sensor inputs have lags of at least 1 five-minute step(s).

Holdouts cover 4 quarters, weekdays and weekends, and 5 time-of-day bins. There are 2 blocks in each gap/quarter/day-type/time-bin stratum.

Normalized MAE is mean absolute error divided by that event's mean target flow in its trailing calibration window. WAPE is total absolute error divided by total absolute observed flow among predictions with output.

## Overall

| Slice | Method | MAE | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| all | chronos2_forward_only | 65.75 | 29.33% | 30.39% | 100.0% | 100.0% | 0.00% |
| all | pems04_graph_neighbors_rolling | 35.75 | 15.95% | 17.16% | 100.0% | 99.1% | 0.88% |
| all | pems04_multinode_balance_rolling | 31.26 | 13.94% | 15.24% | 100.0% | 99.1% | 0.88% |

## By missing interval

| Slice | Method | MAE | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| 5min | chronos2_forward_only | 20.99 | 9.28% | 10.04% | 100.0% | 100.0% | 0.00% |
| 5min | pems04_graph_neighbors_rolling | 38.78 | 17.14% | 19.06% | 100.0% | 100.0% | 0.00% |
| 5min | pems04_multinode_balance_rolling | 32.47 | 14.36% | 16.51% | 100.0% | 100.0% | 0.00% |
| 10min | chronos2_forward_only | 23.15 | 9.87% | 10.34% | 100.0% | 100.0% | 0.00% |
| 10min | pems04_graph_neighbors_rolling | 33.77 | 14.40% | 14.80% | 100.0% | 98.8% | 1.25% |
| 10min | pems04_multinode_balance_rolling | 28.78 | 12.27% | 12.66% | 100.0% | 98.8% | 1.25% |
| 20min | chronos2_forward_only | 21.16 | 9.58% | 9.98% | 100.0% | 100.0% | 0.00% |
| 20min | pems04_graph_neighbors_rolling | 34.54 | 15.63% | 16.79% | 100.0% | 100.0% | 0.00% |
| 20min | pems04_multinode_balance_rolling | 31.90 | 14.43% | 15.90% | 100.0% | 100.0% | 0.00% |
| 45min | chronos2_forward_only | 24.81 | 10.74% | 11.31% | 100.0% | 100.0% | 0.00% |
| 45min | pems04_graph_neighbors_rolling | 35.32 | 15.29% | 15.77% | 100.0% | 100.0% | 0.00% |
| 45min | pems04_multinode_balance_rolling | 30.16 | 13.06% | 13.56% | 100.0% | 100.0% | 0.00% |
| 120min | chronos2_forward_only | 30.79 | 14.68% | 13.54% | 100.0% | 100.0% | 0.00% |
| 120min | pems04_graph_neighbors_rolling | 32.32 | 15.40% | 14.98% | 100.0% | 98.8% | 1.25% |
| 120min | pems04_multinode_balance_rolling | 26.78 | 12.76% | 12.69% | 100.0% | 98.8% | 1.25% |
| 360min | chronos2_forward_only | 50.93 | 22.36% | 22.70% | 100.0% | 100.0% | 0.00% |
| 360min | pems04_graph_neighbors_rolling | 36.26 | 15.93% | 16.67% | 100.0% | 100.0% | 0.00% |
| 360min | pems04_multinode_balance_rolling | 31.02 | 13.62% | 14.68% | 100.0% | 100.0% | 0.00% |
| 1440min | chronos2_forward_only | 57.11 | 25.40% | 25.84% | 100.0% | 100.0% | 0.00% |
| 1440min | pems04_graph_neighbors_rolling | 35.83 | 15.93% | 16.48% | 100.0% | 100.0% | 0.00% |
| 1440min | pems04_multinode_balance_rolling | 31.59 | 14.05% | 14.74% | 100.0% | 100.0% | 0.00% |
| 4320min | chronos2_forward_only | 71.62 | 31.98% | 33.38% | 100.0% | 100.0% | 0.00% |
| 4320min | pems04_graph_neighbors_rolling | 35.79 | 15.98% | 17.50% | 100.0% | 98.8% | 1.25% |
| 4320min | pems04_multinode_balance_rolling | 31.30 | 13.97% | 15.54% | 100.0% | 98.7% | 1.25% |

## By time of day

| Slice | Method | MAE | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| overnight_00_06 | chronos2_forward_only | 79.93 | 40.24% | 36.57% | 100.0% | 100.0% | 0.00% |
| overnight_00_06 | pems04_graph_neighbors_rolling | 31.36 | 15.79% | 17.65% | 100.0% | 95.7% | 4.27% |
| overnight_00_06 | pems04_multinode_balance_rolling | 26.45 | 13.32% | 15.30% | 100.0% | 95.7% | 4.28% |
| morning_peak_06_10 | chronos2_forward_only | 67.18 | 27.14% | 29.89% | 100.0% | 100.0% | 0.00% |
| morning_peak_06_10 | pems04_graph_neighbors_rolling | 35.57 | 14.37% | 16.08% | 100.0% | 99.9% | 0.12% |
| morning_peak_06_10 | pems04_multinode_balance_rolling | 31.51 | 12.73% | 14.40% | 100.0% | 99.9% | 0.12% |
| daytime_10_16 | chronos2_forward_only | 56.65 | 23.53% | 27.16% | 100.0% | 100.0% | 0.00% |
| daytime_10_16 | pems04_graph_neighbors_rolling | 45.52 | 18.90% | 20.41% | 100.0% | 100.0% | 0.00% |
| daytime_10_16 | pems04_multinode_balance_rolling | 39.98 | 16.60% | 17.89% | 100.0% | 100.0% | 0.00% |
| evening_peak_16_20 | chronos2_forward_only | 56.57 | 28.06% | 29.02% | 100.0% | 100.0% | 0.00% |
| evening_peak_16_20 | pems04_graph_neighbors_rolling | 31.31 | 15.53% | 16.29% | 100.0% | 100.0% | 0.00% |
| evening_peak_16_20 | pems04_multinode_balance_rolling | 28.60 | 14.18% | 15.15% | 100.0% | 100.0% | 0.00% |
| night_20_24 | chronos2_forward_only | 68.42 | 29.44% | 29.31% | 100.0% | 100.0% | 0.00% |
| night_20_24 | pems04_graph_neighbors_rolling | 35.00 | 15.06% | 15.35% | 100.0% | 100.0% | 0.01% |
| night_20_24 | pems04_multinode_balance_rolling | 29.75 | 12.80% | 13.45% | 100.0% | 100.0% | 0.01% |

## By weekday/weekend

| Slice | Method | MAE | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| weekday | chronos2_forward_only | 60.07 | 26.31% | 29.40% | 100.0% | 100.0% | 0.00% |
| weekday | pems04_graph_neighbors_rolling | 36.43 | 15.95% | 17.38% | 100.0% | 100.0% | 0.05% |
| weekday | pems04_multinode_balance_rolling | 32.13 | 14.07% | 15.74% | 100.0% | 100.0% | 0.05% |
| weekend | chronos2_forward_only | 71.44 | 32.46% | 31.38% | 100.0% | 100.0% | 0.00% |
| weekend | pems04_graph_neighbors_rolling | 35.07 | 15.94% | 16.93% | 100.0% | 98.3% | 1.71% |
| weekend | pems04_multinode_balance_rolling | 30.39 | 13.81% | 14.74% | 100.0% | 98.3% | 1.71% |

## By quarter

| Slice | Method | MAE | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | chronos2_forward_only | 66.08 | 33.89% | 34.78% | 100.0% | 100.0% | 0.00% |
| Q1 | pems04_graph_neighbors_rolling | 32.55 | 16.69% | 18.17% | 100.0% | 100.0% | 0.00% |
| Q1 | pems04_multinode_balance_rolling | 29.05 | 14.90% | 16.27% | 100.0% | 100.0% | 0.00% |
| Q2 | chronos2_forward_only | 72.61 | 28.82% | 29.92% | 100.0% | 100.0% | 0.00% |
| Q2 | pems04_graph_neighbors_rolling | 38.72 | 15.37% | 17.07% | 100.0% | 96.6% | 3.43% |
| Q2 | pems04_multinode_balance_rolling | 32.41 | 12.86% | 14.71% | 100.0% | 96.6% | 3.43% |
| Q3 | chronos2_forward_only | 59.98 | 26.19% | 28.27% | 100.0% | 100.0% | 0.00% |
| Q3 | pems04_graph_neighbors_rolling | 37.54 | 16.39% | 17.49% | 100.0% | 99.9% | 0.09% |
| Q3 | pems04_multinode_balance_rolling | 33.17 | 14.48% | 15.67% | 100.0% | 99.9% | 0.09% |
| Q4 | chronos2_forward_only | 64.34 | 29.14% | 28.60% | 100.0% | 100.0% | 0.00% |
| Q4 | pems04_graph_neighbors_rolling | 34.18 | 15.48% | 15.90% | 100.0% | 100.0% | 0.00% |
| Q4 | pems04_multinode_balance_rolling | 30.40 | 13.77% | 14.30% | 100.0% | 100.0% | 0.00% |

## Causality and limitations

- Chronos-2 receives only the 24 hours before the gap; no right context is submitted.
- Both graph imputers read mapped neighboring sensors at time t-lag, with lag >= 1. They never read a sensor at t or later for a prediction at t.
- The graph includes mapped sensors one or two edges away in the symmetrized PEMS04 topology, including paths through PEMS04 nodes whose station identity is not mapped to CA-HIS.
- Graph calibration is a rolling, target-specific affine relation; the multi-node method fits nonnegative link weights on the same trailing history.
- If a graph estimate is unavailable, the online pipeline carries the last observed/imputed target value forward. The report separates model coverage from fallback share.
- This is an approximate data-calibrated flow model. distance.csv lacks turn ratios, lane counts, and ramp flows, so it does not enforce exact physical conservation.
- Events use observed target truth only as hidden labels for scoring. The target context, calibration history, and graph predictor inputs end before each imputed timestamp.
- Natural nulls are concentrated in one low-coverage sensor, excluded by the configured coverage threshold; this masked holdout evaluates the other mapped sensors.

Full metrics: summary.csv; evaluated windows: event_manifest.csv; station mapping: pems04_to_ca_mapping.csv; full settings and metadata: benchmark.json.
