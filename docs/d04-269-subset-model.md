# D04 269-sensor subset model

The local crawl snapshot selected 269 unique D04 station IDs from the 307-sensor
PEMS04 mapping. The subset includes 218 high-confidence historical candidates
and 51 forced provisional assignments, as requested. The source PEMS04 tensor
and distance graph were projected into this sensor order before training.

## Rebuild and train

Run from the repository root after the crosswalk audit has been refreshed:

```powershell
python scripts/audit_d04_station_sensor_map.py
python scripts/build_d04_269_subset.py
python scripts/train_d04_269_model.py
```

The subset builder uses the source tensor in `data/raw/pems04.npz`, preserves
the selected source sensor IDs in model order, and remaps both endpoints of each
retained distance edge to the compact 0–268 model IDs. It writes:

- `data/geo/d04_269_sensor_mapping.csv`: compact model ID, original PEMS04 sensor
  ID, D04 station ID, and mapping evidence.
- `data/processed/d04_sensor_subset_269/pems04_d04_subset.npz`: shape
  `[16992, 269, 3]`.
- `data/processed/d04_sensor_subset_269/distance_d04_subset.csv`: 261 retained
  directed edges from the original 340-edge graph.
- `artifacts/d04_269/model.joblib` and `metrics.json`: separate trained model,
  chronological validation/test metrics, and all 269 mapping rows in metadata.

Five subset sensors have no retained graph edge and use the existing self-neighbor
fallback. The distance file is a proximity graph, not verified road topology.

## Training results

This reuses the existing 26-feature, multi-output `StandardScaler + Ridge`
predictor and retrains its weights on the subset of the historical PEMS04 tensor.
It predicts estimated density at +15, +30, and +60 minutes. The held-out 2018
test results are:

| Horizon | Model MAE | Persistence MAE | Improvement |
|---|---:|---:|---:|
| +15 min | 5.4814 | 5.9901 | 8.49% |
| +30 min | 7.1188 | 7.8852 | 9.72% |
| +60 min | 9.9389 | 11.8107 | 15.85% |

The crawler feed selected the sensor list; these metrics are **not** a backtest
on current crawled readings. The 51 provisional station assignments are included
in training and can affect results if any station-to-sensor pair is wrong.

This checkpoint is separate from the existing 307-sensor deployment. The Kafka
event parser and `StatefulForecaster` still require the 307-sensor event contract;
serving this subset model on live events needs a follow-up change to map incoming
station IDs to the compact 269 model IDs and preserve original sensor IDs in
storage and API responses.
