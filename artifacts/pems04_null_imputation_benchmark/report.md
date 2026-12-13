# PEMS04 flow-preserving imputation benchmark

Tested all 307 sensor indices with one hidden flow interval each (307 blocks total). MAE uses the dataset's five-minute flow units; lower is better.

## Isolated sensor gaps

| Hidden gap | Best method | MAE | Multi-node conservation (offline): MAE / coverage | Multi-node conservation (causal): MAE / coverage | Chronos-2 two-sided MAE |
|---|---|---:|---|---|---:|
| 5 min | chronos2_two_sided | 23.60 | 33.25 / 100.0% | 41.17 / 87.2% | 23.60 |
| 10 min | chronos2_two_sided | 13.02 | 35.99 / 100.0% | 36.15 / 92.3% | 13.02 |
| 20 min | chronos2_two_sided | 17.10 | 30.22 / 100.0% | 39.51 / 94.9% | 17.10 |
| 45 min | chronos2_two_sided | 17.01 | 36.75 / 100.0% | 43.44 / 89.5% | 17.01 |
| 120 min | chronos2_two_sided | 21.44 | 32.45 / 100.0% | 39.42 / 94.7% | 21.44 |
| 360 min | graph_calibrated | 37.01 | 37.96 / 100.0% | 43.50 / 92.1% | 38.63 |
| 1440 min | flow_conservation_multinode | 37.79 | 37.79 / 100.0% | 51.02 / 89.5% | 63.86 |
| 4320 min | flow_conservation_multinode | 31.50 | 31.50 / 100.0% | 36.75 / 94.7% | 47.42 |

## Neighbor outage stress test

This hides the two closest direct graph neighbors during the target gap. Graph MAE is conditional on the values it could estimate; coverage is shown so partial results are not mistaken for complete predictions.

| Hidden gap | Multi-node conservation: MAE / coverage | Calibrated graph: MAE / coverage | Chronos-2 two-sided MAE / coverage |
|---|---|---|---|
| 5 min | 27.07 / 17.9% | 46.83 / 33.3% | 23.60 / 100.0% |
| 10 min | 51.81 / 7.7% | 38.94 / 23.1% | 13.02 / 100.0% |
| 20 min | 36.32 / 10.3% | 34.19 / 17.9% | 17.10 / 100.0% |
| 45 min | 52.63 / 7.9% | 34.84 / 15.8% | 17.01 / 100.0% |
| 120 min | 35.22 / 10.5% | 22.34 / 15.8% | 21.44 / 100.0% |
| 360 min | 76.90 / 15.8% | 58.27 / 21.1% | 38.63 / 100.0% |
| 1440 min | 82.02 / 2.6% | 37.23 / 10.5% | 63.86 / 100.0% |
| 4320 min | 28.02 / 5.3% | 45.93 / 26.3% | 47.42 / 100.0% |

## Pooled metrics

- Multi-node flow conservation, offline: MAE 33.36, WAPE 17.30%, coverage 100.0%.
- Multi-node flow conservation, causal/upstream-only: MAE 40.35, WAPE 20.56%, coverage 93.3%.
- Calibrated single-neighbor consensus: MAE 35.82, WAPE 18.57%, coverage 100.0%.
- Two-sided Chronos-2: MAE 49.78, WAPE 25.81%, coverage 100.0%.
- With two nearest neighbors unavailable, multi-node conservation MAE is 42.75 on 5.4% of hidden values; calibrated graph is 45.24 / 22.1% coverage; two-sided Chronos-2 is 49.78 / 100.0%.
- Pooled MAE is dominated by the 24- and 72-hour windows because MAE is computed per hidden value. Use the duration rows when choosing a method.

## Setup

- NPZ shape: `[16992, 307, 3]` (time, sensor, channel); channels: flow, occupancy, speed.
- All 307 nodes (0–306) exist in the PEMS04 road-distance graph; 267 have a station-ID coordinate match in `pems04_sensor_locations.csv`.
- Graph has 340 directed rows; neighbor baselines symmetrize them. Unique neighbor degree: min 1, median 2.0, max 7.
- Each sensor contributed one hidden interval. Gap lengths are balanced across sensors: [5, 10, 20, 45, 120, 360, 1440, 4320] minutes.
- Context on each side: 288 steps (24 hours); graph calibration uses the first 14 days.
- The regional-outage case hides the two nearest direct graph neighbors during the target gap.
- Flow conservation sums calibrated contributions from all incoming and outgoing directed links. Edge delays (0–3 five-minute steps) and nonnegative link weights are fitted on the first 14 days. The causal form uses incoming links only.
- This is a data-calibrated flow-balance estimate, not a guaranteed physical conservation equation: `distance.csv` does not include turning ratios, lane counts, or ramp flows.
- PEMS04 contains no natural nulls. These are synthetic masked holdouts; all original data remains unchanged.
- The graph benchmark uses the complete 307-node `distance.csv` topology, not the partially coordinate-matched map subset.
- Chronos-2 two-sided filling uses readings after the gap; use forward-only results for causal live imputation.

## Reproduce

```powershell
python -m pip install -r requirements-imputation.txt
python scripts/benchmark_pems04_imputation.py
```

Detailed per-method metrics are in `summary.csv`; benchmark metadata is in `benchmark.json`.
