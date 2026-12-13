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

## Not run

STID has not been trained, and no Docker image/container or database migration has been run. Benchmark training and Compose rebuild/restart were held to avoid affecting the active crawler or running dashboard stack. The geographic map source is implemented but is not active in an already-running API container until the user chooses to rebuild/restart the Compose API service. The crawler's downloaded TXT files still do not feed the prediction stream; integrating them requires parsing/normalizing the station records and validating a complete station-ID-to-tensor mapping. No crawler source, process, database, downloads, or log was modified by this upgrade.
