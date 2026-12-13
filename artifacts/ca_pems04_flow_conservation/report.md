# OSM lane flow-conservation benchmark

Evaluated 640 masked events and 101,120 missing observations on the same holdout set used by the previous CA-HIS/PEMS04 comparison.

The map has directed routes for 263 targets; 841 routes connect sensors with reliable CA-HIS data. Lane shares are explicitly known for 722 mapped routes (85.9%).

## Model

Two causal formulations are evaluated. The level form is `max(0, Σ_i s_ij Q_i(t − lag_i) + R̂_j(hour, day type))`. Each upstream route i contributes its measured flow multiplied by the OSM lane-share prior at the last mapped split within 5 km of j; routes without a nearby split use share 1. The directed lag is selected from 1–6 five-minute steps using only the preceding 28 days.

`R̂` is a past-only net-flow closure term: the median difference between the target flow and lane-weighted upstream sum in the rolling window, calibrated by hour and weekday/weekend with shrinkage to the window-wide median. It represents unobserved ramps, exits, queues/storage changes, and imperfect lane priors. This makes the equation conservation-like with an explicit residual; it is not an exact closed-network conservation law because the map and sensor set do not cover every road entrance or exit.

The incremental form starts from the last observed target value and adds the change in the lane-weighted upstream sum since that baseline, plus a past-only median correction for changes in net inflow. It is intended to reduce sensitivity to static offsets and overlapping routes while retaining the map-derived split shares.

All upstream sensor values used for prediction are at least one five-minute step older than the imputed timestamp. If a required upstream series is unavailable, the score uses recursive persistence and reports that share as fallback.

## Overall comparison

The first three methods are copied from the previous benchmark summary; the new topology method is evaluated on its exact `distance_csv` event manifest.

Compared with previous rolling multi-node balance, level conservation changes MAE by +13.648 and WAPE by +6.088 percentage points.
Compared with previous rolling multi-node balance, incremental conservation changes MAE by +76.969 and WAPE by +34.331 percentage points.
The level-conservation formulation does not beat the previous multi-node baseline on MAE in this run; its map-based route priors need better turn ratios or route de-duplication.
The incremental form accumulates upstream-change error over longer gaps in this run; the gap table shows where it stops helping.

## Overall

| Graph | Slice | Method | MAE | WAPE | Normalized MAE | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|
| distance_csv | all | chronos2_forward_only | 65.75 | 29.33% | 30.39% | 100.00% | 0.00% |
| osm_flow_topology | all | osm_lane_flow_conservation_rolling | 44.90 | 20.03% | 22.35% | 97.87% | 2.13% |
| osm_flow_topology | all | osm_lane_incremental_conservation | 108.23 | 48.27% | 54.11% | 97.87% | 2.13% |
| distance_csv | all | pems04_graph_neighbors_rolling | 35.75 | 15.95% | 17.16% | 99.12% | 0.88% |
| distance_csv | all | pems04_multinode_balance_rolling | 31.26 | 13.94% | 15.24% | 99.12% | 0.88% |

## By missing interval

| Graph | Slice | Method | MAE | WAPE | Normalized MAE | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|
| distance_csv | 5min | chronos2_forward_only | 20.99 | 9.28% | 10.04% | 100.00% | 0.00% |
| osm_flow_topology | 5min | osm_lane_flow_conservation_rolling | 35.10 | 15.52% | 16.68% | 100.00% | 0.00% |
| osm_flow_topology | 5min | osm_lane_incremental_conservation | 33.21 | 14.68% | 18.23% | 100.00% | 0.00% |
| distance_csv | 5min | pems04_graph_neighbors_rolling | 38.78 | 17.14% | 19.06% | 100.00% | 0.00% |
| distance_csv | 5min | pems04_multinode_balance_rolling | 32.47 | 14.36% | 16.51% | 100.00% | 0.00% |
| distance_csv | 10min | chronos2_forward_only | 23.15 | 9.87% | 10.34% | 100.00% | 0.00% |
| osm_flow_topology | 10min | osm_lane_flow_conservation_rolling | 46.50 | 19.83% | 22.02% | 100.00% | 0.00% |
| osm_flow_topology | 10min | osm_lane_incremental_conservation | 44.42 | 18.94% | 20.60% | 100.00% | 0.00% |
| distance_csv | 10min | pems04_graph_neighbors_rolling | 33.77 | 14.40% | 14.80% | 98.75% | 1.25% |
| distance_csv | 10min | pems04_multinode_balance_rolling | 28.78 | 12.27% | 12.66% | 98.75% | 1.25% |
| distance_csv | 20min | chronos2_forward_only | 21.16 | 9.58% | 9.98% | 100.00% | 0.00% |
| osm_flow_topology | 20min | osm_lane_flow_conservation_rolling | 50.28 | 22.75% | 24.97% | 100.00% | 0.00% |
| osm_flow_topology | 20min | osm_lane_incremental_conservation | 41.49 | 18.77% | 21.06% | 100.00% | 0.00% |
| distance_csv | 20min | pems04_graph_neighbors_rolling | 34.54 | 15.63% | 16.79% | 100.00% | 0.00% |
| distance_csv | 20min | pems04_multinode_balance_rolling | 31.90 | 14.43% | 15.90% | 100.00% | 0.00% |
| distance_csv | 45min | chronos2_forward_only | 24.81 | 10.74% | 11.31% | 100.00% | 0.00% |
| osm_flow_topology | 45min | osm_lane_flow_conservation_rolling | 49.80 | 21.56% | 24.39% | 98.75% | 1.25% |
| osm_flow_topology | 45min | osm_lane_incremental_conservation | 44.97 | 19.47% | 23.12% | 98.75% | 1.25% |
| distance_csv | 45min | pems04_graph_neighbors_rolling | 35.32 | 15.29% | 15.77% | 100.00% | 0.00% |
| distance_csv | 45min | pems04_multinode_balance_rolling | 30.16 | 13.06% | 13.56% | 100.00% | 0.00% |
| distance_csv | 120min | chronos2_forward_only | 30.79 | 14.68% | 13.54% | 100.00% | 0.00% |
| osm_flow_topology | 120min | osm_lane_flow_conservation_rolling | 45.71 | 21.78% | 21.44% | 97.50% | 2.50% |
| osm_flow_topology | 120min | osm_lane_incremental_conservation | 54.13 | 25.80% | 26.17% | 97.50% | 2.50% |
| distance_csv | 120min | pems04_graph_neighbors_rolling | 32.32 | 15.40% | 14.98% | 98.75% | 1.25% |
| distance_csv | 120min | pems04_multinode_balance_rolling | 26.78 | 12.76% | 12.69% | 98.75% | 1.25% |
| distance_csv | 360min | chronos2_forward_only | 50.93 | 22.36% | 22.70% | 100.00% | 0.00% |
| osm_flow_topology | 360min | osm_lane_flow_conservation_rolling | 44.75 | 19.65% | 20.39% | 98.75% | 1.25% |
| osm_flow_topology | 360min | osm_lane_incremental_conservation | 77.70 | 34.12% | 34.94% | 98.75% | 1.25% |
| distance_csv | 360min | pems04_graph_neighbors_rolling | 36.26 | 15.93% | 16.67% | 100.00% | 0.00% |
| distance_csv | 360min | pems04_multinode_balance_rolling | 31.02 | 13.62% | 14.68% | 100.00% | 0.00% |
| distance_csv | 1440min | chronos2_forward_only | 57.11 | 25.40% | 25.84% | 100.00% | 0.00% |
| osm_flow_topology | 1440min | osm_lane_flow_conservation_rolling | 40.77 | 18.13% | 20.73% | 98.75% | 1.25% |
| osm_flow_topology | 1440min | osm_lane_incremental_conservation | 113.22 | 50.35% | 54.40% | 98.75% | 1.25% |
| distance_csv | 1440min | pems04_graph_neighbors_rolling | 35.83 | 15.93% | 16.48% | 100.00% | 0.00% |
| distance_csv | 1440min | pems04_multinode_balance_rolling | 31.59 | 14.05% | 14.74% | 100.00% | 0.00% |
| distance_csv | 4320min | chronos2_forward_only | 71.62 | 31.98% | 33.38% | 100.00% | 0.00% |
| osm_flow_topology | 4320min | osm_lane_flow_conservation_rolling | 46.21 | 20.63% | 23.05% | 97.49% | 2.51% |
| osm_flow_topology | 4320min | osm_lane_incremental_conservation | 111.81 | 49.92% | 56.99% | 97.49% | 2.51% |
| distance_csv | 4320min | pems04_graph_neighbors_rolling | 35.79 | 15.98% | 17.50% | 98.75% | 1.25% |
| distance_csv | 4320min | pems04_multinode_balance_rolling | 31.30 | 13.97% | 15.54% | 98.75% | 1.25% |

## By time of day

| Graph | Slice | Method | MAE | WAPE | Normalized MAE | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|
| distance_csv | overnight_00_06 | chronos2_forward_only | 79.93 | 40.24% | 36.57% | 100.00% | 0.00% |
| osm_flow_topology | overnight_00_06 | osm_lane_flow_conservation_rolling | 36.03 | 18.14% | 19.79% | 95.71% | 4.29% |
| osm_flow_topology | overnight_00_06 | osm_lane_incremental_conservation | 129.63 | 65.26% | 67.83% | 95.71% | 4.29% |
| distance_csv | overnight_00_06 | pems04_graph_neighbors_rolling | 31.36 | 15.79% | 17.65% | 95.73% | 4.27% |
| distance_csv | overnight_00_06 | pems04_multinode_balance_rolling | 26.45 | 13.32% | 15.30% | 95.72% | 4.28% |
| distance_csv | morning_peak_06_10 | chronos2_forward_only | 67.18 | 27.14% | 29.89% | 100.00% | 0.00% |
| osm_flow_topology | morning_peak_06_10 | osm_lane_flow_conservation_rolling | 54.41 | 21.98% | 25.49% | 98.41% | 1.59% |
| osm_flow_topology | morning_peak_06_10 | osm_lane_incremental_conservation | 127.98 | 51.70% | 65.52% | 98.41% | 1.59% |
| distance_csv | morning_peak_06_10 | pems04_graph_neighbors_rolling | 35.57 | 14.37% | 16.08% | 99.88% | 0.12% |
| distance_csv | morning_peak_06_10 | pems04_multinode_balance_rolling | 31.51 | 12.73% | 14.40% | 99.88% | 0.12% |
| distance_csv | daytime_10_16 | chronos2_forward_only | 56.65 | 23.53% | 27.16% | 100.00% | 0.00% |
| osm_flow_topology | daytime_10_16 | osm_lane_flow_conservation_rolling | 49.51 | 20.56% | 23.76% | 99.88% | 0.12% |
| osm_flow_topology | daytime_10_16 | osm_lane_incremental_conservation | 85.36 | 35.45% | 42.63% | 99.88% | 0.12% |
| distance_csv | daytime_10_16 | pems04_graph_neighbors_rolling | 45.52 | 18.90% | 20.41% | 100.00% | 0.00% |
| distance_csv | daytime_10_16 | pems04_multinode_balance_rolling | 39.98 | 16.60% | 17.89% | 100.00% | 0.00% |
| distance_csv | evening_peak_16_20 | chronos2_forward_only | 56.57 | 28.06% | 29.02% | 100.00% | 0.00% |
| osm_flow_topology | evening_peak_16_20 | osm_lane_flow_conservation_rolling | 46.23 | 22.93% | 25.10% | 95.36% | 4.64% |
| osm_flow_topology | evening_peak_16_20 | osm_lane_incremental_conservation | 86.57 | 42.94% | 46.32% | 95.36% | 4.64% |
| distance_csv | evening_peak_16_20 | pems04_graph_neighbors_rolling | 31.31 | 15.53% | 16.29% | 100.00% | 0.00% |
| distance_csv | evening_peak_16_20 | pems04_multinode_balance_rolling | 28.60 | 14.18% | 15.15% | 100.00% | 0.00% |
| distance_csv | night_20_24 | chronos2_forward_only | 68.42 | 29.44% | 29.31% | 100.00% | 0.00% |
| osm_flow_topology | night_20_24 | osm_lane_flow_conservation_rolling | 38.35 | 16.50% | 17.58% | 100.00% | 0.00% |
| osm_flow_topology | night_20_24 | osm_lane_incremental_conservation | 111.59 | 48.01% | 48.27% | 100.00% | 0.00% |
| distance_csv | night_20_24 | pems04_graph_neighbors_rolling | 35.00 | 15.06% | 15.35% | 99.99% | 0.01% |
| distance_csv | night_20_24 | pems04_multinode_balance_rolling | 29.75 | 12.80% | 13.45% | 99.99% | 0.01% |

## By weekday/weekend

| Graph | Slice | Method | MAE | WAPE | Normalized MAE | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|
| distance_csv | weekday | chronos2_forward_only | 60.07 | 26.31% | 29.40% | 100.00% | 0.00% |
| osm_flow_topology | weekday | osm_lane_flow_conservation_rolling | 47.32 | 20.73% | 23.64% | 98.08% | 1.92% |
| osm_flow_topology | weekday | osm_lane_incremental_conservation | 113.59 | 49.75% | 54.83% | 98.08% | 1.92% |
| distance_csv | weekday | pems04_graph_neighbors_rolling | 36.43 | 15.95% | 17.38% | 99.95% | 0.05% |
| distance_csv | weekday | pems04_multinode_balance_rolling | 32.13 | 14.07% | 15.74% | 99.95% | 0.05% |
| distance_csv | weekend | chronos2_forward_only | 71.44 | 32.46% | 31.38% | 100.00% | 0.00% |
| osm_flow_topology | weekend | osm_lane_flow_conservation_rolling | 42.49 | 19.31% | 21.05% | 97.66% | 2.34% |
| osm_flow_topology | weekend | osm_lane_incremental_conservation | 102.86 | 46.74% | 53.40% | 97.66% | 2.34% |
| distance_csv | weekend | pems04_graph_neighbors_rolling | 35.07 | 15.94% | 16.93% | 98.29% | 1.71% |
| distance_csv | weekend | pems04_multinode_balance_rolling | 30.39 | 13.81% | 14.74% | 98.29% | 1.71% |

## By quarter

| Graph | Slice | Method | MAE | WAPE | Normalized MAE | Model coverage | Fallback |
|---|---|---|---:|---:|---:|---:|---:|
| distance_csv | Q1 | chronos2_forward_only | 66.08 | 33.89% | 34.78% | 100.00% | 0.00% |
| osm_flow_topology | Q1 | osm_lane_flow_conservation_rolling | 42.93 | 22.01% | 26.80% | 95.44% | 4.56% |
| osm_flow_topology | Q1 | osm_lane_incremental_conservation | 96.43 | 49.45% | 59.84% | 95.44% | 4.56% |
| distance_csv | Q1 | pems04_graph_neighbors_rolling | 32.55 | 16.69% | 18.17% | 100.00% | 0.00% |
| distance_csv | Q1 | pems04_multinode_balance_rolling | 29.05 | 14.90% | 16.27% | 100.00% | 0.00% |
| distance_csv | Q2 | chronos2_forward_only | 72.61 | 28.82% | 29.92% | 100.00% | 0.00% |
| osm_flow_topology | Q2 | osm_lane_flow_conservation_rolling | 44.49 | 17.66% | 18.44% | 99.58% | 0.42% |
| osm_flow_topology | Q2 | osm_lane_incremental_conservation | 108.84 | 43.20% | 44.51% | 99.58% | 0.42% |
| distance_csv | Q2 | pems04_graph_neighbors_rolling | 38.72 | 15.37% | 17.07% | 96.57% | 3.43% |
| distance_csv | Q2 | pems04_multinode_balance_rolling | 32.41 | 12.86% | 14.71% | 96.57% | 3.43% |
| distance_csv | Q3 | chronos2_forward_only | 59.98 | 26.19% | 28.27% | 100.00% | 0.00% |
| osm_flow_topology | Q3 | osm_lane_flow_conservation_rolling | 44.02 | 19.22% | 21.80% | 96.58% | 3.42% |
| osm_flow_topology | Q3 | osm_lane_incremental_conservation | 111.74 | 48.79% | 58.69% | 96.58% | 3.42% |
| distance_csv | Q3 | pems04_graph_neighbors_rolling | 37.54 | 16.39% | 17.49% | 99.91% | 0.09% |
| distance_csv | Q3 | pems04_multinode_balance_rolling | 33.17 | 14.48% | 15.67% | 99.91% | 0.09% |
| distance_csv | Q4 | chronos2_forward_only | 64.34 | 29.14% | 28.60% | 100.00% | 0.00% |
| osm_flow_topology | Q4 | osm_lane_flow_conservation_rolling | 48.18 | 21.82% | 22.34% | 99.87% | 0.13% |
| osm_flow_topology | Q4 | osm_lane_incremental_conservation | 115.89 | 52.48% | 53.42% | 99.87% | 0.13% |
| distance_csv | Q4 | pems04_graph_neighbors_rolling | 34.18 | 15.48% | 15.90% | 100.00% | 0.00% |
| distance_csv | Q4 | pems04_multinode_balance_rolling | 30.40 | 13.77% | 14.30% | 100.00% | 0.00% |

## Reproducibility and limits

- Topology inputs: `D:\bigdata\Traffic-Density-Prediction\Traffic-Density-Prediction\data\geo\pems04_flow_topology_edges.csv` and `D:\bigdata\Traffic-Density-Prediction\Traffic-Density-Prediction\data\geo\pems04_flow_topology_summary.json`.
- Holdouts: `D:\bigdata\Traffic-Density-Prediction\Traffic-Density-Prediction\artifacts\ca_pems04_osm_graph_comparison\event_manifest.csv` (only `distance_csv` events are used).
- Calibration: trailing 28 days; no target values at or after the gap start are used.
- OSM lane tags can be incomplete or describe current roads rather than the 2017 collection period. Unknown split shares fall back to 1.
- Route flow sensors are not guaranteed to be independent; overlapping routes and missing ramps can make a literal sum inaccurate. The residual closes the past-window mean/median balance but cannot recover unobserved instantaneous flows.
- This is a masked imputation test on reliable mapped nodes, not evidence that the flow equation forecasts unmasked network conditions without calibration.
