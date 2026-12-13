# Online CA-HIS imputation with the PEMS04 graph

Compared 640 causal holdouts across 266 mapped sensors. Each prediction uses only values strictly earlier than the timestamp being imputed.

PEMS04 station-ID crosswalk: 267/307 nodes (249 high-confidence, 18 medium-confidence); 266 meet the CA-HIS coverage threshold. 40 node identities remain unresolved.

Calibration rolls over the trailing 28 days and ends immediately before each gap. Graph sensor inputs have lags of at least 1 five-minute step(s).

Holdouts cover 4 quarters, weekdays and weekends, and 5 time-of-day bins. There are 2 blocks in each gap/quarter/day-type/time-bin stratum.

Graph variants use the same event manifest and the same Chronos forecasts. The OSM-gated graph removes only edges with a confident sensor-to-road snap that is disconnected or has an implausibly long road route; uncertain edges remain.

Normalized MAE is mean absolute error divided by that event's mean target flow in its trailing calibration window. WAPE is total absolute error divided by total absolute observed flow among predictions with output. R² is pooled over all scored points in each slice: 1 − residual sum of squares / total sum of squares; negative values mean the predictions lose to a constant slice-mean estimate.

## Overall

| Graph | Slice | Method | MAE | R² | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| distance_csv | all | chronos2_forward_only | 65.75 | 0.6206 | 29.33% | 30.39% | 100.0% | 100.0% | 0.00% |
| distance_csv | all | pems04_graph_neighbors_rolling | 35.75 | 0.9025 | 15.95% | 17.16% | 100.0% | 99.1% | 0.88% |
| distance_csv | all | pems04_multinode_balance_rolling | 31.26 | 0.9209 | 13.94% | 15.24% | 100.0% | 99.1% | 0.88% |
| osm_gated | all | pems04_graph_neighbors_rolling | 35.75 | 0.9025 | 15.95% | 17.16% | 100.0% | 99.1% | 0.91% |
| osm_gated | all | pems04_multinode_balance_rolling | 31.26 | 0.9209 | 13.94% | 15.24% | 100.0% | 99.1% | 0.91% |

## OSM-gating comparison

Deltas are OSM-gated minus original; WAPE and normalized-MAE deltas are percentage points.

| Method | Baseline MAE | OSM MAE | Δ MAE | Baseline WAPE | OSM WAPE | Δ WAPE | Baseline model coverage | OSM model coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pems04_graph_neighbors_rolling | 35.750 | 35.748 | -0.002 | 15.946% | 15.945% | -0.001 pp | 99.12% | 99.09% |
| pems04_multinode_balance_rolling | 31.257 | 31.259 | +0.002 | 13.942% | 13.943% | +0.001 pp | 99.12% | 99.09% |

The effects are mixed and very small; this run does not show a meaningful accuracy gain from map gating. Use it as a conservative topology check, not as an accuracy improvement claim.

## By missing interval

| Graph | Slice | Method | MAE | R² | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| distance_csv | 5min | chronos2_forward_only | 20.99 | 0.9582 | 9.28% | 10.04% | 100.0% | 100.0% | 0.00% |
| distance_csv | 5min | pems04_graph_neighbors_rolling | 38.78 | 0.8919 | 17.14% | 19.06% | 100.0% | 100.0% | 0.00% |
| distance_csv | 5min | pems04_multinode_balance_rolling | 32.47 | 0.9097 | 14.36% | 16.51% | 100.0% | 100.0% | 0.00% |
| osm_gated | 5min | pems04_graph_neighbors_rolling | 38.79 | 0.8921 | 17.15% | 19.09% | 100.0% | 98.8% | 1.25% |
| osm_gated | 5min | pems04_multinode_balance_rolling | 32.84 | 0.9092 | 14.52% | 16.69% | 100.0% | 98.8% | 1.25% |
| distance_csv | 10min | chronos2_forward_only | 23.15 | 0.9508 | 9.87% | 10.34% | 100.0% | 100.0% | 0.00% |
| distance_csv | 10min | pems04_graph_neighbors_rolling | 33.77 | 0.9139 | 14.40% | 14.80% | 100.0% | 98.8% | 1.25% |
| distance_csv | 10min | pems04_multinode_balance_rolling | 28.78 | 0.9278 | 12.27% | 12.66% | 100.0% | 98.8% | 1.25% |
| osm_gated | 10min | pems04_graph_neighbors_rolling | 33.40 | 0.9147 | 14.24% | 14.64% | 100.0% | 97.5% | 2.50% |
| osm_gated | 10min | pems04_multinode_balance_rolling | 28.86 | 0.9280 | 12.31% | 12.70% | 100.0% | 97.5% | 2.50% |
| distance_csv | 20min | chronos2_forward_only | 21.16 | 0.9567 | 9.58% | 9.98% | 100.0% | 100.0% | 0.00% |
| distance_csv | 20min | pems04_graph_neighbors_rolling | 34.54 | 0.9042 | 15.63% | 16.79% | 100.0% | 100.0% | 0.00% |
| distance_csv | 20min | pems04_multinode_balance_rolling | 31.90 | 0.9186 | 14.43% | 15.90% | 100.0% | 100.0% | 0.00% |
| osm_gated | 20min | pems04_graph_neighbors_rolling | 34.57 | 0.9040 | 15.64% | 16.80% | 100.0% | 100.0% | 0.00% |
| osm_gated | 20min | pems04_multinode_balance_rolling | 31.92 | 0.9184 | 14.44% | 15.90% | 100.0% | 100.0% | 0.00% |
| distance_csv | 45min | chronos2_forward_only | 24.81 | 0.9343 | 10.74% | 11.31% | 100.0% | 100.0% | 0.00% |
| distance_csv | 45min | pems04_graph_neighbors_rolling | 35.32 | 0.8916 | 15.29% | 15.77% | 100.0% | 100.0% | 0.00% |
| distance_csv | 45min | pems04_multinode_balance_rolling | 30.16 | 0.9153 | 13.06% | 13.56% | 100.0% | 100.0% | 0.00% |
| osm_gated | 45min | pems04_graph_neighbors_rolling | 35.32 | 0.8916 | 15.29% | 15.77% | 100.0% | 100.0% | 0.00% |
| osm_gated | 45min | pems04_multinode_balance_rolling | 30.16 | 0.9153 | 13.06% | 13.56% | 100.0% | 100.0% | 0.00% |
| distance_csv | 120min | chronos2_forward_only | 30.79 | 0.8344 | 14.68% | 13.54% | 100.0% | 100.0% | 0.00% |
| distance_csv | 120min | pems04_graph_neighbors_rolling | 32.32 | 0.9088 | 15.40% | 14.98% | 100.0% | 98.8% | 1.25% |
| distance_csv | 120min | pems04_multinode_balance_rolling | 26.78 | 0.9350 | 12.76% | 12.69% | 100.0% | 98.8% | 1.25% |
| osm_gated | 120min | pems04_graph_neighbors_rolling | 32.18 | 0.9092 | 15.34% | 14.93% | 100.0% | 97.5% | 2.50% |
| osm_gated | 120min | pems04_multinode_balance_rolling | 26.68 | 0.9353 | 12.71% | 12.66% | 100.0% | 97.5% | 2.50% |
| distance_csv | 360min | chronos2_forward_only | 50.93 | 0.7683 | 22.36% | 22.70% | 100.0% | 100.0% | 0.00% |
| distance_csv | 360min | pems04_graph_neighbors_rolling | 36.26 | 0.9060 | 15.93% | 16.67% | 100.0% | 100.0% | 0.00% |
| distance_csv | 360min | pems04_multinode_balance_rolling | 31.02 | 0.9310 | 13.62% | 14.68% | 100.0% | 100.0% | 0.00% |
| osm_gated | 360min | pems04_graph_neighbors_rolling | 36.30 | 0.9059 | 15.94% | 16.69% | 100.0% | 100.0% | 0.00% |
| osm_gated | 360min | pems04_multinode_balance_rolling | 31.07 | 0.9308 | 13.64% | 14.70% | 100.0% | 100.0% | 0.00% |
| distance_csv | 1440min | chronos2_forward_only | 57.11 | 0.6798 | 25.40% | 25.84% | 100.0% | 100.0% | 0.00% |
| distance_csv | 1440min | pems04_graph_neighbors_rolling | 35.83 | 0.8949 | 15.93% | 16.48% | 100.0% | 100.0% | 0.00% |
| distance_csv | 1440min | pems04_multinode_balance_rolling | 31.59 | 0.9132 | 14.05% | 14.74% | 100.0% | 100.0% | 0.00% |
| osm_gated | 1440min | pems04_graph_neighbors_rolling | 35.82 | 0.8949 | 15.93% | 16.48% | 100.0% | 100.0% | 0.00% |
| osm_gated | 1440min | pems04_multinode_balance_rolling | 31.59 | 0.9132 | 14.05% | 14.74% | 100.0% | 100.0% | 0.00% |
| distance_csv | 4320min | chronos2_forward_only | 71.62 | 0.5798 | 31.98% | 33.38% | 100.0% | 100.0% | 0.00% |
| distance_csv | 4320min | pems04_graph_neighbors_rolling | 35.79 | 0.9044 | 15.98% | 17.50% | 100.0% | 98.8% | 1.25% |
| distance_csv | 4320min | pems04_multinode_balance_rolling | 31.30 | 0.9221 | 13.97% | 15.54% | 100.0% | 98.7% | 1.25% |
| osm_gated | 4320min | pems04_graph_neighbors_rolling | 35.79 | 0.9044 | 15.98% | 17.50% | 100.0% | 98.8% | 1.25% |
| osm_gated | 4320min | pems04_multinode_balance_rolling | 31.30 | 0.9221 | 13.97% | 15.54% | 100.0% | 98.7% | 1.25% |

## By time of day

| Graph | Slice | Method | MAE | R² | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| distance_csv | overnight_00_06 | chronos2_forward_only | 79.93 | 0.3709 | 40.24% | 36.57% | 100.0% | 100.0% | 0.00% |
| distance_csv | overnight_00_06 | pems04_graph_neighbors_rolling | 31.36 | 0.9239 | 15.79% | 17.65% | 100.0% | 95.7% | 4.27% |
| distance_csv | overnight_00_06 | pems04_multinode_balance_rolling | 26.45 | 0.9409 | 13.32% | 15.30% | 100.0% | 95.7% | 4.28% |
| osm_gated | overnight_00_06 | pems04_graph_neighbors_rolling | 31.37 | 0.9239 | 15.79% | 17.66% | 100.0% | 95.7% | 4.27% |
| osm_gated | overnight_00_06 | pems04_multinode_balance_rolling | 26.46 | 0.9409 | 13.32% | 15.30% | 100.0% | 95.7% | 4.28% |
| distance_csv | morning_peak_06_10 | chronos2_forward_only | 67.18 | 0.6552 | 27.14% | 29.89% | 100.0% | 100.0% | 0.00% |
| distance_csv | morning_peak_06_10 | pems04_graph_neighbors_rolling | 35.57 | 0.9111 | 14.37% | 16.08% | 100.0% | 99.9% | 0.12% |
| distance_csv | morning_peak_06_10 | pems04_multinode_balance_rolling | 31.51 | 0.9284 | 12.73% | 14.40% | 100.0% | 99.9% | 0.12% |
| osm_gated | morning_peak_06_10 | pems04_graph_neighbors_rolling | 35.56 | 0.9111 | 14.37% | 16.08% | 100.0% | 99.9% | 0.12% |
| osm_gated | morning_peak_06_10 | pems04_multinode_balance_rolling | 31.51 | 0.9284 | 12.73% | 14.40% | 100.0% | 99.9% | 0.12% |
| distance_csv | daytime_10_16 | chronos2_forward_only | 56.65 | 0.7652 | 23.53% | 27.16% | 100.0% | 100.0% | 0.00% |
| distance_csv | daytime_10_16 | pems04_graph_neighbors_rolling | 45.52 | 0.8645 | 18.90% | 20.41% | 100.0% | 100.0% | 0.00% |
| distance_csv | daytime_10_16 | pems04_multinode_balance_rolling | 39.98 | 0.8875 | 16.60% | 17.89% | 100.0% | 100.0% | 0.00% |
| osm_gated | daytime_10_16 | pems04_graph_neighbors_rolling | 45.51 | 0.8645 | 18.90% | 20.41% | 100.0% | 100.0% | 0.01% |
| osm_gated | daytime_10_16 | pems04_multinode_balance_rolling | 39.98 | 0.8875 | 16.60% | 17.89% | 100.0% | 100.0% | 0.01% |
| distance_csv | evening_peak_16_20 | chronos2_forward_only | 56.57 | 0.6303 | 28.06% | 29.02% | 100.0% | 100.0% | 0.00% |
| distance_csv | evening_peak_16_20 | pems04_graph_neighbors_rolling | 31.31 | 0.8967 | 15.53% | 16.29% | 100.0% | 100.0% | 0.00% |
| distance_csv | evening_peak_16_20 | pems04_multinode_balance_rolling | 28.60 | 0.9104 | 14.18% | 15.15% | 100.0% | 100.0% | 0.00% |
| osm_gated | evening_peak_16_20 | pems04_graph_neighbors_rolling | 31.31 | 0.8967 | 15.53% | 16.29% | 100.0% | 100.0% | 0.00% |
| osm_gated | evening_peak_16_20 | pems04_multinode_balance_rolling | 28.60 | 0.9104 | 14.19% | 15.15% | 100.0% | 100.0% | 0.00% |
| distance_csv | night_20_24 | chronos2_forward_only | 68.42 | 0.6215 | 29.44% | 29.31% | 100.0% | 100.0% | 0.00% |
| distance_csv | night_20_24 | pems04_graph_neighbors_rolling | 35.00 | 0.9127 | 15.06% | 15.35% | 100.0% | 100.0% | 0.01% |
| distance_csv | night_20_24 | pems04_multinode_balance_rolling | 29.75 | 0.9327 | 12.80% | 13.45% | 100.0% | 100.0% | 0.01% |
| osm_gated | night_20_24 | pems04_graph_neighbors_rolling | 34.99 | 0.9127 | 15.05% | 15.34% | 100.0% | 99.9% | 0.13% |
| osm_gated | night_20_24 | pems04_multinode_balance_rolling | 29.74 | 0.9327 | 12.80% | 13.45% | 100.0% | 99.9% | 0.13% |

## By weekday/weekend

| Graph | Slice | Method | MAE | R² | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| distance_csv | weekday | chronos2_forward_only | 60.07 | 0.6961 | 26.31% | 29.40% | 100.0% | 100.0% | 0.00% |
| distance_csv | weekday | pems04_graph_neighbors_rolling | 36.43 | 0.9027 | 15.95% | 17.38% | 100.0% | 100.0% | 0.05% |
| distance_csv | weekday | pems04_multinode_balance_rolling | 32.13 | 0.9195 | 14.07% | 15.74% | 100.0% | 100.0% | 0.05% |
| osm_gated | weekday | pems04_graph_neighbors_rolling | 36.43 | 0.9027 | 15.95% | 17.38% | 100.0% | 99.9% | 0.05% |
| osm_gated | weekday | pems04_multinode_balance_rolling | 32.13 | 0.9195 | 14.07% | 15.74% | 100.0% | 99.9% | 0.05% |
| distance_csv | weekend | chronos2_forward_only | 71.44 | 0.5416 | 32.46% | 31.38% | 100.0% | 100.0% | 0.00% |
| distance_csv | weekend | pems04_graph_neighbors_rolling | 35.07 | 0.9022 | 15.94% | 16.93% | 100.0% | 98.3% | 1.71% |
| distance_csv | weekend | pems04_multinode_balance_rolling | 30.39 | 0.9223 | 13.81% | 14.74% | 100.0% | 98.3% | 1.71% |
| osm_gated | weekend | pems04_graph_neighbors_rolling | 35.07 | 0.9022 | 15.94% | 16.93% | 100.0% | 98.2% | 1.76% |
| osm_gated | weekend | pems04_multinode_balance_rolling | 30.39 | 0.9223 | 13.81% | 14.74% | 100.0% | 98.2% | 1.76% |

## By quarter

| Graph | Slice | Method | MAE | R² | WAPE | Normalized MAE | Final coverage | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| distance_csv | Q1 | chronos2_forward_only | 66.08 | 0.5296 | 33.89% | 34.78% | 100.0% | 100.0% | 0.00% |
| distance_csv | Q1 | pems04_graph_neighbors_rolling | 32.55 | 0.9028 | 16.69% | 18.17% | 100.0% | 100.0% | 0.00% |
| distance_csv | Q1 | pems04_multinode_balance_rolling | 29.05 | 0.9183 | 14.90% | 16.27% | 100.0% | 100.0% | 0.00% |
| osm_gated | Q1 | pems04_graph_neighbors_rolling | 32.55 | 0.9028 | 16.69% | 18.17% | 100.0% | 100.0% | 0.01% |
| osm_gated | Q1 | pems04_multinode_balance_rolling | 29.05 | 0.9183 | 14.90% | 16.27% | 100.0% | 100.0% | 0.01% |
| distance_csv | Q2 | chronos2_forward_only | 72.61 | 0.5897 | 28.82% | 29.92% | 100.0% | 100.0% | 0.00% |
| distance_csv | Q2 | pems04_graph_neighbors_rolling | 38.72 | 0.9039 | 15.37% | 17.07% | 100.0% | 96.6% | 3.43% |
| distance_csv | Q2 | pems04_multinode_balance_rolling | 32.41 | 0.9269 | 12.86% | 14.71% | 100.0% | 96.6% | 3.43% |
| osm_gated | Q2 | pems04_graph_neighbors_rolling | 38.73 | 0.9038 | 15.37% | 17.07% | 100.0% | 96.6% | 3.43% |
| osm_gated | Q2 | pems04_multinode_balance_rolling | 32.42 | 0.9269 | 12.87% | 14.71% | 100.0% | 96.6% | 3.43% |
| distance_csv | Q3 | chronos2_forward_only | 59.98 | 0.7157 | 26.19% | 28.27% | 100.0% | 100.0% | 0.00% |
| distance_csv | Q3 | pems04_graph_neighbors_rolling | 37.54 | 0.8904 | 16.39% | 17.49% | 100.0% | 99.9% | 0.09% |
| distance_csv | Q3 | pems04_multinode_balance_rolling | 33.17 | 0.9123 | 14.48% | 15.67% | 100.0% | 99.9% | 0.09% |
| osm_gated | Q3 | pems04_graph_neighbors_rolling | 37.53 | 0.8904 | 16.39% | 17.48% | 100.0% | 99.8% | 0.19% |
| osm_gated | Q3 | pems04_multinode_balance_rolling | 33.16 | 0.9123 | 14.48% | 15.67% | 100.0% | 99.8% | 0.19% |
| distance_csv | Q4 | chronos2_forward_only | 64.34 | 0.6119 | 29.14% | 28.60% | 100.0% | 100.0% | 0.00% |
| distance_csv | Q4 | pems04_graph_neighbors_rolling | 34.18 | 0.9074 | 15.48% | 15.90% | 100.0% | 100.0% | 0.00% |
| distance_csv | Q4 | pems04_multinode_balance_rolling | 30.40 | 0.9206 | 13.77% | 14.30% | 100.0% | 100.0% | 0.00% |
| osm_gated | Q4 | pems04_graph_neighbors_rolling | 34.18 | 0.9074 | 15.48% | 15.90% | 100.0% | 100.0% | 0.00% |
| osm_gated | Q4 | pems04_multinode_balance_rolling | 30.40 | 0.9206 | 13.77% | 14.30% | 100.0% | 100.0% | 0.00% |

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
