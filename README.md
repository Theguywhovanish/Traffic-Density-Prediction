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

## Input validation and optional STID-lite benchmark

Check the local training inputs before training:

```powershell
python scripts/check_inputs.py
```

The PEMS04 NPZ stores row order rather than an explicit timestamp vector; the checker reports this limitation and uses the dataset's documented five-minute index assumption. `distance.csv` is a 340-edge neighbor graph, not verified road or junction topology.

The optional STID-lite predictor is versioned separately from the existing density model. It predicts raw flow, occupancy, and speed for all 12 horizons (5 through 60 minutes), and writes `stid_lite.pt`, `benchmark.csv`, `benchmark.json`, and `benchmark.md` under `artifacts/stid_lite/`. It does not replace the model used by the existing dashboard or producer.

Install the CPU-only PyTorch dependency and run the offline benchmark:

```powershell
python -m pip install -r requirements-stid.txt
python scripts/train_stid.py
```

Training and scoring the full test span can use substantial CPU and memory. Run it when the PeMS crawler is stopped or on another machine so it does not delay crawler polling. This benchmark uses the bundled historical PEMS04 tensor; it does not turn the current replay dashboard into live PeMS telemetry.

The causal cleaner module is `src/traffic_density/cleaning.py`. It preserves observed zero flow, leaves missing occupancy/speed missing, and serializes missing values as `null`. It only uses a junction solver when given a topology file marked verified and with a cited source; the supplied `distance.csv` is deliberately not treated as road topology. Current deployment events are complete replay ticks, so the cleaner and STID model are not switched into the serving path by default.

See [docs/upgrade-status.md](docs/upgrade-status.md) for current data and deployment blockers. The dashboard has a geographic map that joins coordinates by `sensor_id`; this workspace currently has 248 automated LargeST candidates for 307 PEMS04 sensors, so 59 nodes are intentionally unmapped. These temporal matches still need review before operational use. Coordinates and LargeST assets are ignored by Git and must be supplied or generated on a clean machine.

### Build the PEMS04-to-LargeST coordinate crosswalk

Place the downloaded files at `data/geo/large_st/sensors.zip` and `data/geo/large_st/2018/data.h5`. The HDF5 slice is large, and matching reads historical series and uses CPU. To keep the crawler's Python environment unchanged, create a separate environment and run this only when you can tolerate the disk/CPU load:

```powershell
py -3 -m venv .venv-map
.\.venv-map\Scripts\python.exe -m pip install -r requirements-map.txt
.\.venv-map\Scripts\python.exe scripts/build_pems04_crosswalk.py
```

The script aligns 2018 timestamps and compares each PEMS04 flow series with District 4 LargeST stations. It writes high-confidence, unique candidates only to `data/geo/sensor_coordinates.csv`, plus a complete candidate report. It does not use tensor row order or nearest-coordinate guesses. In this workspace it mapped 248/307 sensors; 59 remain unresolved. Review the confidence report and run `python scripts/check_inputs.py --coordinates data/geo/sensor_coordinates.csv`. The dashboard uses these points as provisional candidates until the mapping is independently reviewed.

The geographic map runs inside the existing API/dashboard and uses Leaflet plus OpenStreetMap tiles. It refreshes every three seconds and marks stale telemetry; exact duplicate coordinates are grouped at the original coordinate, without jitter. Select flow, occupancy, speed, or estimated density for marker colors. The horizon selector displays the active model's density forecast where available; the current serving model has only +15, +30, and +60 minute density forecasts. It does not forecast flow, occupancy, or speed. The current v1 stream has no missing/imputed/fallback provenance, so the popup reports that limitation. OpenStreetMap attribution is visible on the map; see its [tile usage policy](https://operations.osmfoundation.org/policies/tiles/). The LargeST repository labels the dataset license `other`; check the source dataset terms before redistribution.

To activate map changes in the Docker stack, rebuild/recreate the API after confirming the coordinate CSV is present:

```powershell
docker compose up --build -d --no-deps api
```

This restarts the API container and briefly interrupts dashboard requests; it does not restart the independent PeMS crawler. The project changes are not active in an already-running API container until this step is performed.

## Run script guide

Run these commands from the repository root with `.venv` activated.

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

Open [http://localhost:8000](http://localhost:8000) for the dashboard. It replays historical PEMS04 data, not current roadway telemetry. The Docker producer loops by default and resumes from the latest step saved in PostgreSQL after a container restart. Use the dashboard's replay-pace slider to set the interval per five-minute data tick; a dashboard notification appears when playback wraps to the start of the dataset. Stop replay with `docker compose stop producer`.

Run the exploration notebook:

```bash
jupyter lab notebooks/01_pems04_data_exploration.ipynb
```
