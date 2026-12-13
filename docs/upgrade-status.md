# Upgrade status and verified local inputs

## Preserved running crawler

The running crawler's source file, SQLite database, downloaded files, and log were not edited, deleted, migrated, or opened for writes during this upgrade. This work did not run Docker Compose or a model benchmark. One h5py wheel was placed in a temporary directory only to inspect HDF5 metadata; the crawler/project Python environment was not modified. The crawler continues to write its existing output independently.

## Input check in this workspace

`python scripts/check_inputs.py` was run read-only against the checked-in PEMS04 tensor and graph:

- Tensor: `data/raw/pems04.npz`, key `data`, shape `[16992, 307, 3]`, channels `[flow, occupancy, speed]`.
- Observed ranges: flow 0–919, occupancy 0–0.7716, speed 3–85.2; no non-finite values were found by the input loader.
- Graph: `data/raw/distance.csv`, 340 valid in-range edges with `from,to,cost` columns.
- The NPZ does not contain an explicit timestamp vector. The project indexes it as five-minute data from 2018-01-01; regularity cannot be independently checked from this file alone.
- No verified junction topology is available. `distance.csv` remains a sensor-neighbor graph and is not used for flow conservation or road drawing.
- User-provided LargeST assets are now present at `data/geo/large_st/sensors.zip` (734,063 bytes) and `data/geo/large_st/2018/data.h5` (1,199,931,509 bytes). `sensors.zip` contains `metadata.csv` with 8,600 unique station IDs and lat/lng plus `adj.npz`; District 4 contains 2,352 metadata stations. HDF5 metadata has `readings/axis0` with 8,600 station IDs and `readings/axis1` with 105,120 five-minute timestamps from 2018-01-01 through 2018-12-31. The first 16,992 ticks align to the PEMS04 tensor's assumed 2018 Jan-Feb interval.

## Implemented without changing the serving model

- `scripts/check_inputs.py` validates the raw tensor, graph and an optional coordinate CSV.
- `src/traffic_density/cleaning.py` provides causal flow-only imputation. It preserves true zero observations, imposes an age limit on last-value fallback, supports simultaneous regularized NNLS constraints only from an explicitly verified junction file, and leaves speed/occupancy missing. Internal missing values are serialized as JSON `null`.
- `src/traffic_density/stid.py` and `scripts/train_stid.py` provide a separate shared STID-lite model for the existing causal feature contract. It has 307 sensor embeddings, 12 horizon embeddings, target-time calendar features, three bounded raw outputs, train-only scaling, chronological train/validation/test boundaries, and per-metric/per-horizon reports with persistence baselines and model-forward latency.
- `scripts/build_pems04_crosswalk.py` can compare aligned flow time series to produce a confidence-scored sensor/station/coordinate candidate crosswalk. It uses strict correlation, margin and unique-winner checks; ambiguous nodes remain unmapped.
- The crosswalk was run after the user authorized it alongside the crawler. It matched 248 of 307 PEMS04 sensors to unique LargeST D4 stations; 59 are unresolved. Of 2,352 D4 candidates, 336 had missing values in the overlap and were excluded. The 248 accepted matches have minimum correlation 0.999945 and minimum top-vs-runner-up margin 0.00520. These are strong automated candidates, not independently verified ground truth.
- Generated files: `data/geo/sensor_coordinates.csv`, `data/geo/pems04_large_st_match_candidates.csv`, and `data/geo/crosswalk_match_report.json`. The data directory is ignored by Git; rerun the crosswalk on a clean clone if those local assets are not supplied.
- `src/traffic_density/deploy/geography.py` validates the sensor-ID join and counts exact coordinate overlaps. The API exposes `/api/geo/network`; the existing Docker dashboard now has a Leaflet/OpenStreetMap map, flow/occupancy/speed/density observation coloring, exact-coordinate stacking, telemetry/staleness counts and a density-forecast horizon selector. Forecast capability is still the deployed density model's 15/30/60-minute horizons only. The map labels the coordinate matches as candidates and does not draw unverified road edges.
- The current density `model.joblib`, PostgreSQL schema and producer/predictor event path remain unchanged. Production still emits complete v1 events; the contracts module additionally has opt-in helpers for nullable v2 events. No STID model is selected automatically.

## Required files before geographic map or verified conservation

Provide these inputs under `data/geo/` or pass paths explicitly:

1. For a provisional map, the generated `sensor_coordinates.csv` has 248 ID-keyed candidate matches. Independently validate the remaining candidate set and add reviewed IDs before calling the crosswalk fully verified. Never infer this mapping by row order or nearest-neighbor guessing.
2. `junction_topology.json`, only if flow-conservation cleaning is desired. It must declare `verified: true`, cite its source, and list explicit incoming/outgoing PEMS04 sensor indices at each junction. `distance.csv` is not a substitute.
3. To connect the crawler's D4 station-ID TXT records to the 307 tensor sensors, a separately verified station-ID-to-tensor-index crosswalk is needed. The current crawler archives all selected public district files as-is and does not feed the prediction stream.

The supplied LargeST files are present. The Hugging Face repository labels the collection license `other`; its files may retain underlying dataset terms, so this project does not claim a single license covers the coordinates or readings. The dashboard identifies LargeST as the coordinate source and marks its generated crosswalk as provisional. Review the source dataset terms before redistribution or public deployment. OpenStreetMap tiles include visible attribution; see the tile policy at https://operations.osmfoundation.org/policies/tiles/.

## VDS XML and flow-conservation topology

The supplied PeMS VDS configuration was parsed read-only. District 4 contains 3,905 VDS records with station ID, freeway ID/direction, detector type, postmile and coordinates. Of the 248 LargeST-to-PEMS04 station candidates, 218 IDs are present in this XML; 30 are absent. All 218 joined records have type `ML`; none is an `OR` on-ramp or `FR` off-ramp detector. The LargeST metadata also describes mainline detectors, so this tensor/crosswalk does not provide ramp flow readings for merge/diverge conservation equations.

`ca_rn_adj.npy` is the 8,600-node weighted sensor graph derived from road-network distances. Its induced subgraph over the 218 joined stations has 338 directed nonzero arcs, but these weights are proximity/forecast graph links, not explicit junction connections. The XML has no junction ID or connected-VDS list. For the five `OR` and five `FR` records whose nearest lower- and higher-postmile mainline VDS both happened to join a PEMS04 sensor, there was no direct nonzero adjacency edge between that mainline pair. This does not establish that the roads are disconnected; it shows the files do not provide a direct, verified junction-to-sensor incidence map.

For safety, no `junction_topology.json` marked `verified: true` was produced. The XML can label direction and ramp candidates, but flow-conservation cleaning still needs verified connectivity and flow observations for every branch used in a constraint. The current crawler/prediction stream has not been changed to supply those ramp readings.

## Offline follow-up on main (3ec4ea6 plus local changes)

The earlier LargeST and VDS inventory describes the previous workspace. This checkout has the two PEMS04 input files only. No verified junction file or ramp readings were available. The offline benchmark completed without changing the deployed model, Docker services or crawler.

Run from the repository root after installing the base requirements and PyTorch.

```powershell
python scripts/check_inputs.py
python scripts/train_stid.py
python scripts/compare_stid_density.py
python scripts/audit_flow.py
python scripts/run_tests.py
```

### Forecast benchmark

STID-lite used 1,000 sampled training origins, 256 validation origins and every valid test origin (2,537). The chronological split was 70/15/15. Seed 42, CPU, four Torch threads, batch size 8,192. Epoch 11 of 12 minimized scaled validation MSE. The training objective was scaled smooth L1. Forward latency averaged 2.959 ms (p95 3.466 ms) per 307 sensors and 12 horizons, excluding features and serving. See `artifacts/stid_lite/benchmark.json` for the curve and 36 comparisons. Relative to persistence, the reduction in mean MAE across horizons was 26.23% for flow, 18.93% for occupancy and 14.73% for speed. Persistence still won for occupancy and speed at five minutes.

Density is estimated as 12 times the five-minute count divided by speed in mph. The comparison script reloads the checkpoint and fits a separate Ridge reference with the same sampled training and test origins. Values in vehicles per mile refer to the derived target, not an independent density measurement.

| Horizon | STID-lite MAE | Ridge MAE | Persistence MAE | STID-lite RMSE | Ridge RMSE |
|---|---:|---:|---:|---:|---:|
| 15 min | 5.61 | 5.73 | 6.27 | 17.67 | 11.71 |
| 30 min | 6.43 | 7.36 | 8.20 | 15.61 | 15.57 |
| 60 min | 7.69 | 10.11 | 11.95 | 17.55 | 20.35 |

At 15 minutes, just 30 out of 778,859 speed predictions fell below the training minimum of 3 mph. These accounted for 50.99% of squared density error. The lowest prediction was 0.078 mph. The raw benchmark does not clip these speeds. Before deployment, compare a direct density output against the ratio on validation data, especially during congestion.

### Flow conservation and missing readings

For five-minute vehicle counts over a bounded road segment, use
`upstream + on-ramp - downstream - off-ramp = change in stored vehicles`.
For a compact junction with negligible storage this reduces to incoming minus outgoing equals zero. A queue building between two distant detectors violates the zero-storage assumption even with perfect measurements.

The default audit hides one destination reading at a time on each distance edge. It uses the actual previous reading and the current neighbor reading, so this is a single-tick imputation experiment, not a forecast or a continuous outage test. The 340 cases cover 282 distinct destination sensors, each case scored on 2,549 test ticks. MAE is averaged over edges, so repeated destinations have more weight. Copying a neighbor gave 90.32 vehicles per five minutes versus 21.97 for the previous reading, winning on only 16 edges. Selecting a neighbor weight per edge on validation (0 to 1 in increments of 0.05) gave 21.34. These results do not verify any junction.

For a pilot, review a single merge or split against the road layout, direction, station IDs and intervening ramps. Align all branch counts to the same interval and units. If ramp observations are external to the 307 sensors, first join them to a new aligned flow table and extend the audit input accordingly. Never assign an external station an existing sensor index. For a complete junction already measured in the tensor, run:

```powershell
python scripts/audit_flow.py --topology data/geo/junction_topology.json
```

The audit masks each branch separately and compares the last observation, nonnegative balance estimate and validation-weighted blend. Check the fraction of negative implied counts before clipping. This is a diagnostic, separate from the multi-missing solver. For multiple missing branches the cleaner solves nonnegative least squares using available causal priors, preserving observed values. It leaves ambiguous values missing without enough independent information.

For future STID training, group all branch predictions by origin and horizon. Add a soft penalty on the absolute difference between predicted net inflow and independently estimated storage change, scaled by typical junction flow from training. Use only reviewed, fully covered junctions. Skip cases without a defensible storage estimate unless storage is negligible. Tune the penalty on validation, include zero as a choice, and compare forecast MAE, RMSE and balance residuals on untouched data. No such penalty was used in this benchmark.

### Follow-up experiments

Run `python scripts/benchmark_density_head.py` after training STID-lite. It freezes the checkpoint and trains a separate nonnegative head on the final hidden representation for 15, 30 and 60 minutes. Epoch 12 had the lowest pooled validation RMSE. The speed-floor comparison only changes the denominator when deriving density from predicted values. It uses the minimum speed seen in training (3 mph). Both experiments use the same 2,537 test origins. Each cell reports MAE / RMSE in vehicles per mile.

| PEMS04 density estimate | 15 min | 30 min | 60 min |
|---|---:|---:|---:|
| Original ratio | 5.609 / 17.674 | 6.433 / 15.614 | 7.689 / 17.548 |
| Ratio with 3 mph floor | 5.576 / 12.595 | 6.423 / 14.666 | 7.682 / 17.173 |
| Separate density head | 5.727 / 11.429 | 6.551 / 13.897 | 7.816 / 16.402 |

The separate head reduces large errors at the cost of slightly higher MAE. These are exploratory comparisons on a previously inspected test period. Confirm the preferred method on a new time span before switching the deployed model. The files `artifacts/stid_lite/density_head.pt` and `density_head.json` include the base checkpoint hash.

Run `python scripts/simulate_flow_loss.py` for a separate controlled simulation with five sensors, one merge and one split. The generated counts satisfy exact conservation with zero accumulation. The loss adds the mean absolute flow imbalance divided by each junction's mean training inflow, weighted by lambda. The simulation uses one fixed 21-day series, 512 training origins, 128 validation origins and all valid test origins. Results average three training seeds (42, 43 and 44) over all 12 horizons. Each checkpoint minimizes validation flow MAE within a 12-epoch budget.

| Lambda | Validation flow MAE | Test flow MAE | Mean absolute imbalance |
|---:|---:|---:|---:|
| 0 | 10.321 | 10.029 | 4.707 |
| 0.01 | 10.236 | 10.014 | 4.077 |
| 0.1 | 10.266 | 10.065 | 3.103 |
| 1 | 12.647 | 12.349 | 6.395 |

The validation choice (0.01) reduced imbalance by 13.4% while flow MAE changed by less than 0.2%. The effect on MAE varied across seeds. A weight of 0.1 reduced imbalance by 34.1% with a small increase in MAE. See `artifacts/flow_audit/simulated_loss.json` for per-seed results. This exercise tests implementation behavior only. It cannot establish a suitable weight for real PEMS04 junctions.

### Validation-calibrated density blend

Run `python scripts/benchmark_density_blend.py` after the density-head benchmark. The script checks the paired checkpoints and fits one rule per horizon using all valid validation origins. It minimizes RMSE subject to validation MAE no higher than the floored ratio. Each weight is the fraction assigned to the direct head, with the remainder assigned to the ratio using a 3 mph floor. The gate uses predicted speed. Both individual test baselines reproduced the earlier results. The same previously inspected period was used for testing, so these comparisons remain exploratory.

| Horizon | Speed threshold | Head weight below / at or above | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|
| 15 min | 10 mph | 1 / 0.50 | 5.4412 | 11.2643 |
| 30 min | 60 mph | 1 / 0.25 | 6.3143 | 13.8515 |
| 60 min | 60 mph | 1 / 0.50 | 7.5820 | 16.3648 |

The weights and metrics are in `artifacts/stid_lite/density_blend.json`. Serving still uses the original configuration.

### January 2018 ramp audit on separate historical counts

Run `python scripts/fetch_ramp_data.py` to fetch and checksum the [EvoXXLTraffic](https://huggingface.co/datasets/yind7/EvoXXLTraffic) District 4 January 2018 cache and January 26 station snapshot. Downloads total about 548 MB under the ignored data/processed directory. Then run `python scripts/screen_ramps.py`. This is a retrospective analysis using the dated snapshot, with no production topology changes.

The archive has 8,928 five-minute intervals and 3,835 stations. The script uses raw y, observed masks and fully observed counts for the audit. It checks same-freeway, same-direction triples with unique postmiles, at most 0.75 miles between consecutive mainline detectors, one ramp between them and compatible coordinates. These provisional associations can miss uninstrumented ramps, storage changes or other branches.

Of 140 candidates, 52 had enough data for scoring (28 entrances, 24 exits). January 1–21 was used for screening, January 22–26 for weight selection and January 27–31 for evaluation. Each test case hides one downstream reading and requires all three current measurements and a valid preceding downstream reading. The 73,149 cases include overlapping times. MAE below is averaged equally over triples, in vehicles per five minutes.

| Downstream imputation method | MAE |
|---|---:|
| Last downstream observation | 26.70 |
| Current upstream alone | 34.89 |
| Upstream plus entering or minus exiting vehicles | 34.31 |
| Last downstream combined with current upstream | 21.52 |
| Last downstream combined with ramp-adjusted upstream | 20.90 |

The two blends select their weights independently per triple on validation. Adding ramp counts reduced mean error by 2.86% versus the comparable two-sensor blend and improved 26 of 52 triples. This is single-tick reconstruction using concurrent readings, not a future forecast.

The separate candidate join uses pairwise Pearson correlations over the first 21 days with at least 80% finite accepted rows, minimum correlation 0.995, margin 0.005 and a unique winner. Of 307 tensor nodes, 259 had candidate IDs (258 ML and 1 HV). No scored triple matched both mainline stations. See `artifacts/flow_audit/january_candidate_ids.json` and `artifacts/flow_audit/ramp_screen.json`. Do not apply these triples as verified physical constraints on the STID checkpoint.

### January D4 flow forecast with provisional ramp constraints

This follow-up forecasts flow only on the separate EvoXXLTraffic archive. The model uses 12 past five-minute counts, observation masks, station embeddings and calendar features to predict 12 future counts. It does not consume future branch readings at inference. The 307-sensor density predictor and deployment remain unchanged.

Use the base requirements plus PyTorch. The download script checks SHA256 digests and reuses existing files.

```powershell
python scripts/fetch_ramp_data.py
python scripts/benchmark_d04_flow.py --resume
python scripts/summarize_d04_flow.py
python scripts/run_tests.py
```

The December 22, 2017 snapshot predates all forecasts. Screening uses training observations alone. Of 3,835 station IDs, 2,550 have at least one fully observed training count. At test time 2,460 contribute valid pairs. Each pair requires complete observations at its origin and target. A missing history value has its own mask. Training covers January 1–21, validation January 22–26 and testing January 27–31. Across 1,428 test origins there are 40,769,260 valid station-horizon pairs per run. Of 53 candidate triples selected during training, 52 contribute 870,144 complete triple-horizon pairs during testing. These are repeated observations of the same sites.

Each configuration ran three full epochs for seeds 42, 43 and 44. Within each run, the epoch with lowest MAE on 160 validation origins was retained. Configuration selection used mean MAE over all 1,428 validation origins. Each reported score is a mean of three run scores, in vehicles per five minutes. Earlier single-pass pilot runs under d04_flow are excluded.

| Penalty target | Weight | Validation MAE | Test MAE ± seed SD | Test RMSE | Downstream MAE | Mean absolute predicted gap | Gap MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 0 | 19.750 | 18.637 ± 0.145 | 33.164 | 26.977 | 28.698 | 22.331 |
| Zero | 0.01 | 19.845 | 18.710 ± 0.195 | 33.252 | 27.928 | 18.778 | 26.443 |
| Zero | 0.1 | 20.592 | 19.280 ± 0.390 | 34.099 | 31.515 | 11.783 | 33.739 |
| Zero | 1 | 22.643 | 21.089 ± 0.169 | 37.961 | 55.808 | 6.761 | 34.193 |
| Observed | 0.1 | 19.974 | 18.733 ± 0.251 | 33.279 | 27.570 | 27.877 | 21.677 |

The signed gap is upstream flow plus entering or minus exiting ramp flow, less downstream flow. The mean absolute measured gap was 34.264. Gap MAE measures the difference between predicted and measured signed gaps. The observed-gap loss uses future measured differences as training labels only. It improves gap MAE by 2.93% relative to the unpenalized model but slightly increases forecast MAE. The unpenalized model achieved the lowest validation MAE and reduced overall test MAE by 26.82% relative to persistence (25.466). The physical connections and storage changes remain unverified. Do not interpret a smaller predicted gap alone as higher accuracy.

The full results are in `artifacts/d04_forecast/runs.json` with one checkpoint per seed and configuration. The 65-row `summary.csv` covers 12 horizons and a pooled row for each configuration. The script checks identical evaluation counts and reference metrics before averaging.
