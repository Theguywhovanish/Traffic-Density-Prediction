# CA-HIS imputation using the PEMS04 307-node graph

Evaluated 266 mapped, reliable PEMS04 sensors in the 2017 CA-HIS table. Each target has one synthetic masked interval; lower MAE is better.

Station-ID crosswalk: 267/307 nodes. 266 meet the 99.900% native coverage threshold. 40 nodes have no unique crosswalk in the current repository.

## Results by gap

| Gap | Chronos-2 two-sided MAE | PEMS04 graph-neighbor MAE / coverage | Multi-node flow-balance MAE / coverage |
|---|---:|---:|---:|
| 5 min | 14.83 | 46.11 / 100.0% | 50.20 / 100.0% |
| 10 min | 17.92 | 42.70 / 94.1% | 36.95 / 94.1% |
| 20 min | 12.36 | 31.24 / 100.0% | 32.23 / 100.0% |
| 45 min | 16.46 | 36.94 / 100.0% | 34.27 / 100.0% |
| 120 min | 31.04 | 58.95 / 100.0% | 60.42 / 100.0% |
| 360 min | 36.75 | 45.82 / 97.0% | 38.42 / 97.0% |
| 1440 min | 75.83 | 38.82 / 93.9% | 35.23 / 93.9% |
| 4320 min | 53.59 | 50.15 / 100.0% | 48.98 / 97.0% |

## Pooled results

| Method | MAE | RMSE | WAPE | Coverage |
|---|---:|---:|---:|---:|
| chronos2_two_sided | 56.79 | 94.58 | 25.12% | 100.0% |
| pems04_graph_neighbor_calibrated | 47.44 | 72.45 | 20.98% | 98.4% |
| pems04_multinode_flow_balance | 45.36 | 70.89 | 19.78% | 96.4% |

## Method and data notes

- Node identities come from the existing high-confidence PEMS04-to-PeMS station-ID crosswalk; no nearest-coordinate guesses are assigned to the 40 unmapped nodes.
- The PEMS04 graph is induced on mapped sensors that meet the native CA-HIS coverage threshold. Neighbor consensus uses direct graph neighbors, inverse road-distance weighting, and per-neighbor affine calibration fitted on the first 14 days.
- Multi-node flow balance uses directed incoming/outgoing links, 0–3 step lags, and nonnegative link contributions fitted on the first 14 days. It is a data-calibrated estimate, not strict physical conservation because the graph lacks turn ratios, lane counts, and ramp flows.
- Chronos-2 two-sided imputation uses 24 hours of observed context on both sides of the gap. It is an offline result; it can use observations after the hidden interval.
- PEMS04 and CA-HIS both use five-minute samples here. Only intervals with complete target truth and context are evaluated; these scores approximate masked-cell imputation, not quality on naturally missing cells.
- The mapped CA-HIS columns contain 56,565 natural nonfinite cells (0.202%); one mapped sensor falls below the coverage threshold and is excluded.
- CA-HIS zeros are retained as observed values; only nonfinite HDF5 values count as missing.

Detailed metrics: summary.csv; full mapping: pems04_to_ca_mapping.csv; metadata: benchmark.json.
