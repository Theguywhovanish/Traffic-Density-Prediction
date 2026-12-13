# PEMS04 forecasting: Chronos-2 and graph AR

Flow forecast over 307 PEMS04 sensors, with a chronological 70%/30% split (11,894 train ticks, 5,098 test ticks).

All four methods are evaluated on the same 64 sampled test origins, covering 307 sensors at 15, 30, and 60 minutes. That is 19,648 sensor-origin pairs per horizon.

## Methods

- **Chronos-2 zero-shot:** pretrained `amazon/chronos-2`; receives a 24-hour observed context and forecasts 12 steps directly.
- **Graph AR (fixed):** one-step nonnegative per-node regression on the node's own and directed parents' recent flow; trained once on the 70% training split, then recursively forecasts using its own predictions.
- **Graph AR (drift-adaptive):** starts from the same fixed model and replays the test period one step at a time. It scores the next-step forecast before revealing that reading to the model. Drift is flagged after two consecutive 6-hour WAPE bins exceed 1.20x the training baseline. Candidates use 7-day, 14-day past training windows, are anchored toward a long-term/current model, and are validated on the latest 2-day observed window. A candidate is accepted only if mean WAPE improves at least 2.0% and no horizon regresses more than 5.0%; accepted fits change the champion by only 10%. A one-day cooldown limits repeated fitting.
- **Persistence:** repeats the last observed flow at the origin.

The directed `distance.csv` graph contains sensor adjacency and distance, not lane counts, turn ratios, or complete road link flows. Graph AR is a data-fitted, graph-constrained model rather than exact physical conservation at junctions.

## Results

Flow is vehicles per five-minute interval. R² is pooled across sensors and origins at each horizon.

| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Chronos-2 zero-shot | 19.840 | 31.994 | 9.20% | 0.9600 | 19,648 |
| 15 min | Graph AR (fixed) | 24.887 | 36.955 | 11.54% | 0.9466 | 19,648 |
| 15 min | Graph AR (drift-adaptive) | 24.887 | 36.955 | 11.54% | 0.9466 | 19,648 |
| 15 min | Persistence | 24.282 | 38.270 | 11.26% | 0.9428 | 19,648 |
| 30 min | Chronos-2 zero-shot | 23.000 | 37.078 | 10.65% | 0.9467 | 19,648 |
| 30 min | Graph AR (fixed) | 32.987 | 47.022 | 15.27% | 0.9142 | 19,648 |
| 30 min | Graph AR (drift-adaptive) | 32.987 | 47.022 | 15.27% | 0.9142 | 19,648 |
| 30 min | Persistence | 29.656 | 45.273 | 13.73% | 0.9205 | 19,648 |
| 60 min | Chronos-2 zero-shot | 29.493 | 46.830 | 13.76% | 0.9131 | 19,648 |
| 60 min | Graph AR (fixed) | 45.984 | 63.176 | 21.45% | 0.8419 | 19,648 |
| 60 min | Graph AR (drift-adaptive) | 45.984 | 63.176 | 21.45% | 0.8419 | 19,648 |
| 60 min | Persistence | 41.532 | 60.718 | 19.37% | 0.8540 | 19,648 |

## Drift replay

Training-period one-step baseline WAPE: **9.30%**. The replay generated 1 drift-triggered adaptation attempts; 0 candidates were accepted and 1 rejected.
The best validated candidate improved mean WAPE by 1.22%, below the 2.0% acceptance threshold; the champion was therefore kept.
Detailed triggers, candidate windows, validation scores, and decisions are in `drift_events.csv`.

## Online and leakage controls

- Every one-step monitoring prediction is made from data through the preceding tick; the score is recorded before the target is revealed.
- Drift bins and validation targets use only observations already revealed by the adaptation time.
- Each candidate's fitting interval ends before its validation interval. After model selection, all multi-step test forecasts roll forward model predictions only.
- Candidate coefficients are nonnegative and capped by the same 0.98 recursive gain bound; the conservative convex update preserves that cap.
- Chronos and fixed Graph AR forecasts are reused from the original benchmark; their origins, actual values, and predictions are unchanged.
- This is a sampled rolling-origin comparison, not an evaluation of every five-minute forecast origin. Chronos is zero-shot; it is not fine-tuned on this split.
