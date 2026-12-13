# PEMS04 Traffic-Density Prediction

## Project tree

```text
.
├── artifacts/                 # Trained model and metrics
├── data/raw/                  # PEMS04 tensor and sensor-distance graph
├── logs/                      # CLI replay output (created when run)
├── notebooks/
│   └── 01_pems04_data_exploration.ipynb
├── scripts/
│   ├── crawl_pems.py
│   ├── check_inputs.py
│   ├── train_stid.py
│   ├── build_pems04_crosswalk.py
│   ├── inspect_data.py
│   ├── run_all.py
│   ├── run_demo.py
│   ├── run_tests.py
│   ├── train_model.py
│   └── verify_stack.py
├── src/traffic_density/
│   ├── cli.py, data.py, demo.py, features.py, pipeline.py
│   └── deploy/                # Kafka, predictor, API, and storage services
├── stack/
│   ├── dashboard.html
│   ├── spark_batch.py
│   ├── spark_speed.py
│   └── sql/
├── tests/
├── run_all.bat, run_all.sh
├── run_demo.bat, run_demo.sh
├── run_stack.bat, run_stack.sh
├── train_model.bat, train_model.sh
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-notebook.txt
└── requirements-stack.txt
```

## Setup guide

Requirements: Python 3.10 or newer for local scripts. Docker Desktop with Compose v2 is required for the full stack.

Create and activate a virtual environment from the repository root:

```powershell
# Windows PowerShell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux, macOS, or WSL
python3 -m venv .venv
source .venv/bin/activate
```

Install the local package and its dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Optional notebook dependencies:

```bash
python -m pip install -r requirements-notebook.txt
```

The included dataset files are `data/raw/pems04.npz` and `data/raw/distance.csv`. The Docker image installs the stack dependencies from `requirements-stack.txt` during its build.

## Crawl public PeMS updates

The crawler reads the public `Recent files` links on [PeMS](https://pems.dot.ca.gov/#data-formats), filters for timestamped 5-minute aggregate TXT files, preserves each original file, and stores downloaded files under `data/raw/pems_realtime/D04/`. It defaults to District 4 to match this PEMS04 project. SQLite state is kept in `data/pems_crawler.sqlite3`; logs are written to `logs/pems_crawler.log`.

First inspect the candidates without downloading:

```powershell
python scripts/crawl_pems.py --once --dry-run
```

Download the currently listed files and continue polling every 300 seconds (stop with Ctrl+C):

```powershell
python scripts/crawl_pems.py
```

Run just one download cycle:

```powershell
python scripts/crawl_pems.py --once
```

Select more districts from those currently exposed by the PeMS page:

```powershell
python scripts/crawl_pems.py --districts 3,4,5
```

The crawler follows only `Recent files` links whose landing-page row is labeled `5-minute aggregate`. It ignores the changing `5minagg_latest.txt` alias, retries unsuccessful files on later cycles, records successful URLs and SHA-256 checksums in SQLite, and rejects empty files or responses that do not look like PeMS TXT data. If PeMS changes the page or file format, the cycle logs an error and does not treat the feed as empty. Inspection details are in [docs/site-inspection.md](docs/site-inspection.md).

## Option 4 trên Kubernetes

Xem [hướng dẫn K3s, replay offline và batch](k8s/option4/README.md) cho phiên bản dùng HDFS, MongoDB, causal cleaner và STID 12 horizon. Khi áp manifest, crawler PeMS mặc định có 0 replica.

## Run live predictions for the 269 mapped D04 sensors

The live stack reads `data/raw/pems_realtime/D04/`. Run one crawler per archive. Keep your host crawler running or add `--profile crawl` before `up` to run the crawler in Compose. A failed one-shot poll exits with code 1. Continuous polling retries after a failure.

The predictor needs `data/geo/d04_269_sensor_mapping.csv`, `data/processed/d04_sensor_subset_269/distance_d04_subset.csv`, and `artifacts/d04_269/stid/stid_hybrid.npz`. On a fresh clone build the missing subset with `python scripts/build_d04_269_subset.py --mapping-output data/processed/d04_sensor_subset_269/derived_mapping.csv`, then run the STID training and export commands below. This preserves the checked-in mapping.

From the repository root, run:

```powershell
docker compose up --build -d
python scripts/verify_stack.py --wait-seconds 240 --require-events
```

Ingest publishes up to 13 contiguous complete ticks at startup and polls every 15 seconds. The dashboard at [http://localhost:8000](http://localhost:8000) shows readings during warm-up. Forecasts at +15, +30 and +60 minutes need 13 consecutive ticks. A gap resets the history. On a cold start the event check may need longer than 240 seconds.

### Distributed analytics with Spark, HDFS and MongoDB

The [distributed deployment guide](docs/distributed-analytics.md) covers the feature schema, stores, and verification. The overlay adds a Spark standalone master and two workers, a NameNode and two DataNodes, and a MongoDB service. The command below uses the container crawler. Omit `--profile crawl` if you already run the host crawler.

```powershell
docker compose -f docker-compose.yml -f docker-compose.p0.yml --profile crawl up --build -d
python scripts/verify_p0.py
```

### P1 direct Kafka streaming

Use the P1 overlay to run the seasonal batch job and the direct Kafka stream on the same two-worker Spark cluster as the feature job. This deployment needs Docker Compose 2.24.4 or later and Maven access on the first launch for the Spark Kafka connector. The [deployment guide](docs/distributed-analytics.md#p1-direct-kafka-stream) describes the watermark, checkpoint and recovery tests.

```powershell
docker compose -f docker-compose.yml -f docker-compose.p0.yml -f docker-compose.p1.yml --profile crawl up --build -d
python scripts/verify_p0.py --p1 --wait-seconds 900
```

Omit `--profile crawl` if a host crawler is already running. If switching from a running P0 deployment, first stop the old bridge and speed job with `docker compose -f docker-compose.yml -f docker-compose.p0.yml stop bridge spark-speed`. Keep the base Compose configuration for the bridge-backed deployment.

### Local live dashboard without Docker

Install the base package, FastAPI, Uvicorn and tzdata. Run `python scripts/run_local_live.py` or add `--external-crawler` to watch files supplied by another crawler. This mode serves the same mapped STID model on loopback and stores observations in `data/processed/d04_local/serving.sqlite3`. It has no Kafka, Spark, HDFS or MongoDB services. It stays empty when the archive is empty and fetching PeMS fails. Use `--port 8001` if another dashboard occupies port 8000.

Check service progress with `docker compose logs -f ingest predictor bridge spark-speed api`. `/api/status` reports the latest feed time, sensor count, provisional mapping count, and ingest errors. An incomplete or malformed tick is skipped and reported in the ingest status. The 269 station crosswalk contains 51 provisional assignments; those are labeled in sensor inspection.

## Input validation and optional STID-lite benchmark

Check the local training inputs before training:

```powershell
python scripts/check_inputs.py
```

The PEMS04 NPZ stores row order rather than an explicit timestamp vector; the checker reports this limitation and uses the dataset's documented five-minute index assumption. `distance.csv` is a 340-edge neighbor graph, not verified road or junction topology.

The live D04 stack now uses a 269-sensor STID-lite model with a validation-calibrated density head. Its raw STID checkpoint predicts flow, occupancy, and speed at 12 horizons; the exported NumPy bundle serves estimated density at +15 / +30 / +60 minutes. PyTorch is only needed for training, not for the live predictor container.

Install the CPU-only PyTorch dependency and train the D04 subset model plus density head:

```powershell
python -m pip install -r requirements-stid.txt
python scripts/train_stid.py --data data/processed/d04_sensor_subset_269/pems04_d04_subset.npz --graph data/processed/d04_sensor_subset_269/distance_d04_subset.csv --output artifacts/d04_269/stid --max-train-origins 1000 --validation-origins 256 --epochs 12 --patience 3 --batch-size 8192 --threads 4 --seed 42
python scripts/benchmark_density_head.py --data data/processed/d04_sensor_subset_269/pems04_d04_subset.npz --graph data/processed/d04_sensor_subset_269/distance_d04_subset.csv --output-dir artifacts/d04_269/stid
python scripts/benchmark_density_blend.py --data data/processed/d04_sensor_subset_269/pems04_d04_subset.npz --graph data/processed/d04_sensor_subset_269/distance_d04_subset.csv --output-dir artifacts/d04_269/stid
python scripts/export_stid_hybrid.py --output-dir artifacts/d04_269/stid --output artifacts/d04_269/stid/stid_hybrid.npz --mapping data/geo/d04_269_sensor_mapping.csv
```

The STID checkpoint, density head, calibration and deploy bundle are saved under `artifacts/d04_269/stid/`. The test benchmark uses all 2,537 holdout origins and reports MAE improvements over persistence of 11.26%, 22.09%, and 36.78% at +15, +30, and +60 minutes. Recreate the predictor after retraining so it loads the new bundle. The separate default command `python scripts/train_stid.py` still uses the original 307-sensor PEMS04 tensor.

The causal cleaner module is `src/traffic_density/cleaning.py`. It preserves observed zero flow, leaves missing occupancy/speed missing, and serializes missing values as `null`. It only uses a junction solver when given a topology file marked verified and with a cited source; the supplied `distance.csv` is deliberately not treated as road topology. The live path currently requires a complete 269-sensor tick; incomplete ticks are reported and held out of prediction.

See [docs/upgrade-status.md](docs/upgrade-status.md) for the wider project status. The dashboard filters the geographic crosswalk to the 269 active source sensors; coordinate candidates remain separate from the station mapping and should be treated as provisional. Coordinate and LargeST assets are ignored by Git and must be supplied or generated on a clean machine.

### Build the PEMS04-to-LargeST coordinate crosswalk

Place the downloaded files at `data/geo/large_st/sensors.zip` and `data/geo/large_st/2018/data.h5`. The HDF5 slice is large, and matching reads historical series and uses CPU. To keep the crawler's Python environment unchanged, create a separate environment and run this only when you can tolerate the disk/CPU load:

```powershell
py -3 -m venv .venv-map
.\.venv-map\Scripts\python.exe -m pip install -r requirements-map.txt
.\.venv-map\Scripts\python.exe scripts/build_pems04_crosswalk.py
```

The script aligns 2018 timestamps and compares each PEMS04 flow series with District 4 LargeST stations. It writes candidate coordinates to `data/geo/sensor_coordinates.csv`, plus a complete candidate report. It does not use tensor row order or nearest-coordinate guesses. Review the confidence report and run `python scripts/check_inputs.py --coordinates data/geo/sensor_coordinates.csv`. The live dashboard joins coordinates by source sensor ID and filters them to the active 269-sensor D04 model; coordinate matches remain candidates.

The geographic map runs inside the API/dashboard and uses Leaflet plus OpenStreetMap tiles. It refreshes every three seconds and marks feed data older than 15 minutes; exact duplicate coordinates are grouped at the original coordinate, without jitter. Select flow, occupancy, speed, or estimated density for marker colors. The horizon selector displays the active model's density forecast where available; the serving model has +15, +30, and +60 minute density forecasts. It does not forecast flow, occupancy, or speed. The original crawl TXT files retain lane-level fields; the predictor uses station-level flow, occupancy, and speed. OpenStreetMap attribution is visible on the map; see its [tile usage policy](https://operations.osmfoundation.org/policies/tiles/). The LargeST repository labels the dataset license `other`; check the source dataset terms before redistribution.

After updating the coordinate CSV, recreate the API container:

```powershell
docker compose up --build -d --no-deps api
```

This restarts the API container and briefly interrupts dashboard requests; it does not restart the independent PeMS crawler.

## Run script guide

Run these commands from the repository root with `.venv` activated.
The separate 269-sensor D04 subset workflow and its historical validation metrics
are documented in [docs/d04-269-subset-model.md](docs/d04-269-subset-model.md).

| Command | Purpose |
|---|---|
| `python scripts/inspect_data.py` | Print dataset dimensions, time range, and measurement summaries |
| `python scripts/crawl_pems.py --once --dry-run` | List current public PeMS 5-minute aggregate files without downloading |
| `python scripts/crawl_pems.py` | Download recent District 4 files, then poll every 5 minutes |
| `python scripts/train_model.py --train-ticks 500 --eval-ticks 200` | Train and save a model and metrics under `artifacts/` |
| `python scripts/run_demo.py --ticks 24 --delay 0.2` | Replay readings and write forecasts and logs under `logs/` |
| `python scripts/run_all.py --train-ticks 500 --eval-ticks 200 --ticks 24 --delay 0.2` | Train a model, then run the replay demo |
| `python scripts/run_tests.py` | Run the project test suite |

Start the Docker dashboard stack:

```powershell
# Windows
.\run_stack.bat
```

```bash
# Linux, macOS, or WSL
bash run_stack.sh
```

Or run the equivalent Compose commands directly:

```bash
docker compose up --build -d
python scripts/verify_stack.py --wait-seconds 240 --require-events
```

Open [http://localhost:8000](http://localhost:8000) for the D04 live dashboard. The historical producer is disabled in the default Compose profile so its 307-sensor messages cannot mix with the 269-sensor live stream. Stop live ingestion with `docker compose stop ingest`.

Run the exploration notebook:

```bash
jupyter lab notebooks/01_pems04_data_exploration.ipynb
```
