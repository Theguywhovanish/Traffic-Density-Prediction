# Null imputation benchmark

## Result

The test used 80 masked windows from 48 coordinate-matched sensors in the 2017
CA-HIS file. Ten windows were tested at each duration. MAE is in the original
five-minute traffic-flow units; lower is better.

| Hidden interval | Best method in this sample | MAE |
|---|---|---:|
| 5 minutes | Chronos-2, two-sided | 28.40 |
| 10 minutes | Linear interpolation | 15.48 |
| 20 minutes | Chronos-2, two-sided | 22.89 |
| 45 minutes | Chronos-2, two-sided | 20.96 |
| 2 hours | Chronos-2, two-sided | 14.30 |
| 6 hours | Calibrated graph neighbors | 44.15 |
| 24 hours | Calibrated graph neighbors | 41.84 |
| 72 hours | Calibrated graph neighbors | 44.23 |

For the regional-outage check, the two closest graph neighbors were withheld
during each target gap. The calibrated graph method using the remaining three
neighbors had MAE 39.28 at 6 hours, 41.49 at 24 hours, and 38.00 at 72 hours.
Chronos-2 was unchanged because it only uses the target sensor's time series.

Across all hidden values, pooled MAE was 43.64 for the calibrated graph and
59.59 for two-sided Chronos-2. Treat this pooled figure as a long-gap stress
score: each duration had the same number of test windows, so 24- and 72-hour
windows contribute most of the scored points. Per-duration results above are
more useful for selecting a method.

## Method

- Target data: `ca_his_raw_2017.h5`, 105,120 five-minute rows and 8,600 sensors.
- Coordinates matched 2,253 sensors; 2,249 of those had at least 99.9% observed
  readings. The 48 target sensors were sampled from this high-coverage group.
- Each hidden interval had 24 hours of complete observed context on both sides.
- Chronos-2 was tested as a forward forecaster and as a two-sided imputer. The
  latter blends a forecast from before the gap with a forecast from reversed
  context after the gap.
- The graph connects each target to its five closest matched sensors by
  great-circle distance (median edge length: 0.466 km). Graph estimates use
  inverse-distance weights. The calibrated variant first learns a linear
  neighbor-to-target scale from the first 14 days.
- Linear interpolation is included as a simple baseline.
- Errors were calculated only on values masked from the originally observed
  series. No natural null values were filled or scored.

## Interpretation and limits

For gaps up to two hours, Chronos-2 or linear interpolation performed best in
this sample. For six-hour to three-day gaps, the calibrated graph performed
best. The graph needs enough target history to calibrate its neighbors and
working neighboring sensors. A sensor missing for the full year has no target
history for this calibration.

This is a synthetic holdout evaluation, not a direct accuracy measurement on
the existing null cells, since their true values are unknown. It uses only 48
targets from the 2,253 sensors matched to the available coordinate file; the
other 6,347 HDF5 sensors are not covered by this graph. The graph is a spatial
nearest-neighbor approximation, not a verified directed road-flow graph. The
duration groups are balanced for comparison and do not reproduce the dataset's
natural gap frequency. Results should guide further validation, not be treated
as production accuracy.

The benchmark ran Chronos-2 on CPU because the repository `.venv` had CPU-only
PyTorch installed. The tested maximum forecast horizon was 864 five-minute
steps (72 hours), within the model's 1,024-step limit.

## Reproduce

Install the optional dependencies, extract `ca_his_raw_2017.h5` from its ZIP,
then run from the repository root:

```powershell
python -m pip install -r requirements-imputation.txt
python scripts/benchmark_null_imputation.py `
  --input-h5 C:\data\ca_his_raw_2017.h5
```

The first run downloads the `amazon/chronos-2` checkpoint. Detailed metrics
are in `summary.csv`; run configuration and all grouped metrics are in
`benchmark.json`.
