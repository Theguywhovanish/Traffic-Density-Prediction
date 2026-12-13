# Online CA-HIS imputation with the PEMS04 graph

Compared 640 causal holdouts across 266 mapped sensors. Each prediction uses only values strictly earlier than the timestamp being imputed.

PEMS04 station-ID crosswalk: 267/307 nodes; 266 meet the CA-HIS coverage threshold. 40 node identities remain unresolved.

Calibration rolls over the trailing 28 days and ends immediately before each gap. Graph sensor inputs have lags of at least 1 five-minute step(s).

Holdouts cover 4 quarters, weekdays and weekends, and 5 time-of-day bins. There are 2 blocks in each gap/quarter/day-type/time-bin stratum.

Normalized MAE is mean absolute error divided by that event's mean target flow in its trailing calibration window. WAPE is total absolute error divided by total absolute observed flow among predictions with output.

## Overall

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| all | chronos2_forward_only | 65.75 | 29.33% | 30.39% | 100.0% |
| all | pems04_multinode_balance_rolling | 37.70 | 16.25% | 16.80% | 88.8% |
| all | pems04_upstream_graph_rolling | 40.41 | 17.42% | 17.84% | 88.8% |

## By missing interval

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| 5min | chronos2_forward_only | 20.99 | 9.28% | 10.04% | 100.0% |
| 5min | pems04_multinode_balance_rolling | 40.85 | 16.74% | 18.93% | 90.0% |
| 5min | pems04_upstream_graph_rolling | 44.24 | 18.14% | 20.41% | 90.0% |
| 10min | chronos2_forward_only | 23.15 | 9.87% | 10.34% | 100.0% |
| 10min | pems04_multinode_balance_rolling | 36.90 | 15.59% | 15.86% | 92.5% |
| 10min | pems04_upstream_graph_rolling | 39.71 | 16.77% | 16.96% | 92.5% |
| 20min | chronos2_forward_only | 21.16 | 9.58% | 9.98% | 100.0% |
| 20min | pems04_multinode_balance_rolling | 39.07 | 17.30% | 18.06% | 90.0% |
| 20min | pems04_upstream_graph_rolling | 45.61 | 20.20% | 20.88% | 90.0% |
| 45min | chronos2_forward_only | 24.81 | 10.74% | 11.31% | 100.0% |
| 45min | pems04_multinode_balance_rolling | 35.72 | 15.01% | 15.41% | 91.2% |
| 45min | pems04_upstream_graph_rolling | 38.72 | 16.27% | 16.84% | 91.2% |
| 120min | chronos2_forward_only | 30.79 | 14.68% | 13.54% | 100.0% |
| 120min | pems04_multinode_balance_rolling | 31.79 | 14.91% | 14.65% | 88.8% |
| 120min | pems04_upstream_graph_rolling | 36.88 | 17.30% | 16.67% | 88.8% |
| 360min | chronos2_forward_only | 50.93 | 22.36% | 22.70% | 100.0% |
| 360min | pems04_multinode_balance_rolling | 36.71 | 15.91% | 16.50% | 90.0% |
| 360min | pems04_upstream_graph_rolling | 39.33 | 17.05% | 17.37% | 90.0% |
| 1440min | chronos2_forward_only | 57.11 | 25.40% | 25.84% | 100.0% |
| 1440min | pems04_multinode_balance_rolling | 38.56 | 16.95% | 16.98% | 92.5% |
| 1440min | pems04_upstream_graph_rolling | 40.05 | 17.61% | 17.55% | 92.5% |
| 4320min | chronos2_forward_only | 71.62 | 31.98% | 33.38% | 100.0% |
| 4320min | pems04_multinode_balance_rolling | 37.66 | 16.08% | 16.83% | 87.5% |
| 4320min | pems04_upstream_graph_rolling | 40.71 | 17.39% | 18.01% | 87.5% |

## By time of day

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| overnight_00_06 | chronos2_forward_only | 79.93 | 40.24% | 36.57% | 100.0% |
| overnight_00_06 | pems04_multinode_balance_rolling | 29.99 | 14.63% | 14.12% | 80.0% |
| overnight_00_06 | pems04_upstream_graph_rolling | 33.30 | 16.24% | 15.72% | 80.0% |
| morning_peak_06_10 | chronos2_forward_only | 67.18 | 27.14% | 29.89% | 100.0% |
| morning_peak_06_10 | pems04_multinode_balance_rolling | 38.87 | 14.54% | 15.57% | 87.5% |
| morning_peak_06_10 | pems04_upstream_graph_rolling | 41.42 | 15.50% | 16.37% | 87.5% |
| daytime_10_16 | chronos2_forward_only | 56.65 | 23.53% | 27.16% | 100.0% |
| daytime_10_16 | pems04_multinode_balance_rolling | 48.28 | 19.49% | 20.86% | 90.2% |
| daytime_10_16 | pems04_upstream_graph_rolling | 52.34 | 21.13% | 22.32% | 90.2% |
| evening_peak_16_20 | chronos2_forward_only | 56.57 | 28.06% | 29.02% | 100.0% |
| evening_peak_16_20 | pems04_multinode_balance_rolling | 32.90 | 16.52% | 17.22% | 91.5% |
| evening_peak_16_20 | pems04_upstream_graph_rolling | 34.87 | 17.50% | 18.03% | 91.5% |
| night_20_24 | chronos2_forward_only | 68.42 | 29.44% | 29.31% | 100.0% |
| night_20_24 | pems04_multinode_balance_rolling | 37.67 | 15.77% | 15.91% | 95.0% |
| night_20_24 | pems04_upstream_graph_rolling | 39.46 | 16.52% | 16.56% | 95.0% |

## By weekday/weekend

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| weekday | chronos2_forward_only | 60.07 | 26.31% | 29.40% | 100.0% |
| weekday | pems04_multinode_balance_rolling | 38.07 | 16.09% | 17.58% | 88.8% |
| weekday | pems04_upstream_graph_rolling | 41.30 | 17.45% | 18.58% | 88.8% |
| weekend | chronos2_forward_only | 71.44 | 32.46% | 31.38% | 100.0% |
| weekend | pems04_multinode_balance_rolling | 37.32 | 16.41% | 16.02% | 88.9% |
| weekend | pems04_upstream_graph_rolling | 39.52 | 17.38% | 17.11% | 88.9% |

## By quarter

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| Q1 | chronos2_forward_only | 66.08 | 33.89% | 34.78% | 100.0% |
| Q1 | pems04_multinode_balance_rolling | 33.05 | 16.75% | 17.59% | 96.9% |
| Q1 | pems04_upstream_graph_rolling | 35.52 | 18.00% | 18.59% | 96.9% |
| Q2 | chronos2_forward_only | 72.61 | 28.82% | 29.92% | 100.0% |
| Q2 | pems04_multinode_balance_rolling | 40.09 | 15.45% | 15.39% | 87.2% |
| Q2 | pems04_upstream_graph_rolling | 43.93 | 16.94% | 16.91% | 87.2% |
| Q3 | chronos2_forward_only | 59.98 | 26.19% | 28.27% | 100.0% |
| Q3 | pems04_multinode_balance_rolling | 41.61 | 16.81% | 17.36% | 80.0% |
| Q3 | pems04_upstream_graph_rolling | 44.10 | 17.82% | 18.29% | 80.0% |
| Q4 | chronos2_forward_only | 64.34 | 29.14% | 28.60% | 100.0% |
| Q4 | pems04_multinode_balance_rolling | 36.91 | 16.12% | 16.81% | 91.3% |
| Q4 | pems04_upstream_graph_rolling | 38.99 | 17.03% | 17.55% | 91.3% |

## Causality and limitations

- Chronos-2 receives only the 24 hours before the gap; no right context is submitted.
- Both graph imputers read mapped upstream sensors at time t-lag, with lag >= 1. They never read a sensor at t or later for a prediction at t.
- The graph includes mapped upstream sensors one or two directed edges away, including paths through PEMS04 nodes whose station identity is not mapped to CA-HIS.
- Graph calibration is a rolling, target-specific affine relation; the multi-node method fits nonnegative link weights on the same trailing history.
- This is an approximate data-calibrated flow model. distance.csv lacks turn ratios, lane counts, and ramp flows, so it does not enforce exact physical conservation.
- Events use observed target truth only as hidden labels for scoring. The target context, calibration history, and graph predictor inputs end before each imputed timestamp.
- Natural nulls are concentrated in one low-coverage sensor, excluded by the configured coverage threshold; this masked holdout evaluates the other mapped sensors.

Full metrics: summary.csv; evaluated windows: event_manifest.csv; station mapping: pems04_to_ca_mapping.csv; full settings and metadata: benchmark.json.
