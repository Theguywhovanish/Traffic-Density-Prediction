# Online CA-HIS imputation with the PEMS04 graph

Compared 640 causal holdouts across 266 mapped sensors. Each prediction uses only values strictly earlier than the timestamp being imputed.

PEMS04 station-ID crosswalk: 267/307 nodes (249 high-confidence, 18 medium-confidence); 266 meet the CA-HIS coverage threshold. 40 node identities remain unresolved.

Calibration rolls over the trailing 28 days and ends immediately before each gap. Graph sensor inputs have lags of at least 1 five-minute step(s).

Holdouts cover 4 quarters, weekdays and weekends, and 5 time-of-day bins. There are 2 blocks in each gap/quarter/day-type/time-bin stratum.

Normalized MAE is mean absolute error divided by that event's mean target flow in its trailing calibration window. WAPE is total absolute error divided by total absolute observed flow among predictions with output.

## Overall

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| all | chronos2_forward_only | 65.75 | 29.33% | 30.39% | 100.0% |
| all | pems04_graph_neighbors_rolling | 35.77 | 15.84% | 16.64% | 99.1% |
| all | pems04_multinode_balance_rolling | 31.24 | 13.83% | 14.70% | 99.1% |

## By missing interval

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| 5min | chronos2_forward_only | 20.99 | 9.28% | 10.04% | 100.0% |
| 5min | pems04_graph_neighbors_rolling | 38.78 | 17.14% | 19.06% | 100.0% |
| 5min | pems04_multinode_balance_rolling | 32.47 | 14.36% | 16.51% | 100.0% |
| 10min | chronos2_forward_only | 23.15 | 9.87% | 10.34% | 100.0% |
| 10min | pems04_graph_neighbors_rolling | 34.12 | 14.39% | 14.83% | 98.8% |
| 10min | pems04_multinode_balance_rolling | 29.07 | 12.25% | 12.66% | 98.8% |
| 20min | chronos2_forward_only | 21.16 | 9.58% | 9.98% | 100.0% |
| 20min | pems04_graph_neighbors_rolling | 34.54 | 15.63% | 16.79% | 100.0% |
| 20min | pems04_multinode_balance_rolling | 31.90 | 14.43% | 15.90% | 100.0% |
| 45min | chronos2_forward_only | 24.81 | 10.74% | 11.31% | 100.0% |
| 45min | pems04_graph_neighbors_rolling | 35.32 | 15.29% | 15.77% | 100.0% |
| 45min | pems04_multinode_balance_rolling | 30.16 | 13.06% | 13.56% | 100.0% |
| 120min | chronos2_forward_only | 30.79 | 14.68% | 13.54% | 100.0% |
| 120min | pems04_graph_neighbors_rolling | 32.62 | 15.40% | 14.95% | 98.8% |
| 120min | pems04_multinode_balance_rolling | 27.02 | 12.76% | 12.64% | 98.8% |
| 360min | chronos2_forward_only | 50.93 | 22.36% | 22.70% | 100.0% |
| 360min | pems04_graph_neighbors_rolling | 36.26 | 15.93% | 16.67% | 100.0% |
| 360min | pems04_multinode_balance_rolling | 31.02 | 13.62% | 14.68% | 100.0% |
| 1440min | chronos2_forward_only | 57.11 | 25.40% | 25.84% | 100.0% |
| 1440min | pems04_graph_neighbors_rolling | 35.83 | 15.93% | 16.48% | 100.0% |
| 1440min | pems04_multinode_balance_rolling | 31.59 | 14.05% | 14.74% | 100.0% |
| 4320min | chronos2_forward_only | 71.62 | 31.98% | 33.38% | 100.0% |
| 4320min | pems04_graph_neighbors_rolling | 35.81 | 15.83% | 16.75% | 98.8% |
| 4320min | pems04_multinode_balance_rolling | 31.27 | 13.82% | 14.76% | 98.7% |

## By time of day

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| overnight_00_06 | chronos2_forward_only | 79.93 | 40.24% | 36.57% | 100.0% |
| overnight_00_06 | pems04_graph_neighbors_rolling | 31.23 | 15.20% | 14.99% | 95.7% |
| overnight_00_06 | pems04_multinode_balance_rolling | 26.10 | 12.70% | 12.54% | 95.7% |
| morning_peak_06_10 | chronos2_forward_only | 67.18 | 27.14% | 29.89% | 100.0% |
| morning_peak_06_10 | pems04_graph_neighbors_rolling | 35.60 | 14.37% | 16.08% | 99.9% |
| morning_peak_06_10 | pems04_multinode_balance_rolling | 31.53 | 12.73% | 14.39% | 99.9% |
| daytime_10_16 | chronos2_forward_only | 56.65 | 23.53% | 27.16% | 100.0% |
| daytime_10_16 | pems04_graph_neighbors_rolling | 45.52 | 18.90% | 20.41% | 100.0% |
| daytime_10_16 | pems04_multinode_balance_rolling | 39.98 | 16.60% | 17.89% | 100.0% |
| evening_peak_16_20 | chronos2_forward_only | 56.57 | 28.06% | 29.02% | 100.0% |
| evening_peak_16_20 | pems04_graph_neighbors_rolling | 31.31 | 15.53% | 16.29% | 100.0% |
| evening_peak_16_20 | pems04_multinode_balance_rolling | 28.60 | 14.18% | 15.15% | 100.0% |
| night_20_24 | chronos2_forward_only | 68.42 | 29.44% | 29.31% | 100.0% |
| night_20_24 | pems04_graph_neighbors_rolling | 35.00 | 15.06% | 15.35% | 100.0% |
| night_20_24 | pems04_multinode_balance_rolling | 29.75 | 12.80% | 13.45% | 100.0% |

## By weekday/weekend

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| weekday | chronos2_forward_only | 60.07 | 26.31% | 29.40% | 100.0% |
| weekday | pems04_graph_neighbors_rolling | 36.44 | 15.95% | 17.38% | 100.0% |
| weekday | pems04_multinode_balance_rolling | 32.14 | 14.07% | 15.74% | 100.0% |
| weekend | chronos2_forward_only | 71.44 | 32.46% | 31.38% | 100.0% |
| weekend | pems04_graph_neighbors_rolling | 35.09 | 15.73% | 15.88% | 98.3% |
| weekend | pems04_multinode_balance_rolling | 30.32 | 13.59% | 13.65% | 98.3% |

## By quarter

| Slice | Method | MAE | WAPE | Normalized MAE | Coverage |
|---|---|---:|---:|---:|---:|
| Q1 | chronos2_forward_only | 66.08 | 33.89% | 34.78% | 100.0% |
| Q1 | pems04_graph_neighbors_rolling | 32.55 | 16.69% | 18.17% | 100.0% |
| Q1 | pems04_multinode_balance_rolling | 29.05 | 14.90% | 16.27% | 100.0% |
| Q2 | chronos2_forward_only | 72.61 | 28.82% | 29.92% | 100.0% |
| Q2 | pems04_graph_neighbors_rolling | 38.88 | 15.00% | 14.94% | 96.6% |
| Q2 | pems04_multinode_balance_rolling | 32.34 | 12.47% | 12.49% | 96.6% |
| Q3 | chronos2_forward_only | 59.98 | 26.19% | 28.27% | 100.0% |
| Q3 | pems04_graph_neighbors_rolling | 37.57 | 16.40% | 17.49% | 99.9% |
| Q3 | pems04_multinode_balance_rolling | 33.19 | 14.48% | 15.67% | 99.9% |
| Q4 | chronos2_forward_only | 64.34 | 29.14% | 28.60% | 100.0% |
| Q4 | pems04_graph_neighbors_rolling | 34.18 | 15.48% | 15.90% | 100.0% |
| Q4 | pems04_multinode_balance_rolling | 30.40 | 13.77% | 14.30% | 100.0% |

## Causality and limitations

- Chronos-2 receives only the 24 hours before the gap; no right context is submitted.
- Both graph imputers read mapped neighboring sensors at time t-lag, with lag >= 1. They never read a sensor at t or later for a prediction at t.
- The graph includes mapped sensors one or two edges away in the symmetrized PEMS04 topology, including paths through PEMS04 nodes whose station identity is not mapped to CA-HIS.
- Graph calibration is a rolling, target-specific affine relation; the multi-node method fits nonnegative link weights on the same trailing history.
- This is an approximate data-calibrated flow model. distance.csv lacks turn ratios, lane counts, and ramp flows, so it does not enforce exact physical conservation.
- Events use observed target truth only as hidden labels for scoring. The target context, calibration history, and graph predictor inputs end before each imputed timestamp.
- Natural nulls are concentrated in one low-coverage sensor, excluded by the configured coverage threshold; this masked holdout evaluates the other mapped sensors.

Full metrics: summary.csv; evaluated windows: event_manifest.csv; station mapping: pems04_to_ca_mapping.csv; full settings and metadata: benchmark.json.
