# Distributed D04 analytics

## Start and verify

Run these commands at the repository root with Docker Compose v2 after building the subset graph and STID bundle as described in the [README](../README.md). The optional crawler uses the same archive as the host crawler. Use only one writer.

```powershell
docker compose -f docker-compose.yml -f docker-compose.p0.yml --profile crawl config --quiet
docker compose -f docker-compose.yml -f docker-compose.p0.yml --profile crawl up --build -d
python scripts/verify_p0.py --wait-seconds 900
```

The historical job can finish without the live feed. The verifier checks the Spark job exit status, the current run ID against the MongoDB-backed API, two live DataNodes, all three HDFS success markers, 269 sensor documents and the expected row and feature counts. To check Kafka, Spark Streaming and forecasts separately, run `python scripts/verify_stack.py --require-events --wait-seconds 4200`. The first forecast needs 13 consecutive complete five-minute observations.

To inspect the deployment or stop it while retaining the named volumes, use the matching Compose files and profile.

```powershell
docker compose -f docker-compose.yml -f docker-compose.p0.yml --profile crawl logs --tail 80 spark-features analytics namenode
docker compose -f docker-compose.yml -f docker-compose.p0.yml --profile crawl exec namenode hdfs fsck /traffic/d04/train -files -blocks -locations
docker compose -f docker-compose.yml -f docker-compose.p0.yml --profile crawl down
```

## Historical feature table

The existing batch export reads only the chronological training partition of PEMS04. The preparation service exports the four neighbor slots for each D04 sensor using the same compact graph as the predictor. It translates the endpoints back to original sensor IDs. Repeated slots and self-neighbors preserve the model's weighting.

The feature job runs on two Spark standalone workers. It broadcasts the small sensor and neighbor tables, joins readings at matching steps and computes the 26 inputs in the order used by `feature_matrix`. Lag offsets are five-minute steps. The rolling mean and population standard deviation cover the current and previous 11 ticks. The 12-step lag requires one more historical reading. The job excludes windows spanning a gap. Only data available at or before the prediction time enter the features.

The full export should contain 11,894 training steps per sensor. Removing the first 12 gives 11,882 rows per sensor and 3,196,258 rows across 269 sensors. The historical timestamps use the project's assumed five-minute index beginning January 1, 2018.

| HDFS path under `/traffic/d04/train/<run_id>/` | Contents |
|---|---|
| `graph/` | Source ID, station ID, mapping evidence, slot, neighbor ID |
| `readings/event_date=…/` | Mapped training measurements in Parquet |
| `features/event_date=…/` | Keys, timestamp and 26 causal features in Parquet |

Each run gets a new directory. HDFS requests two replicas across separate DataNode volumes on the same Docker host. This provides no protection against loss of that host. Previous runs remain until explicitly removed. The existing seasonal and streaming jobs still run in local Spark mode. STID training and online inference retain their existing NumPy feature path.

## Application integration

The Spark driver reads the saved table back and atomically publishes a small training report on the shared volume. The analytics process upserts the 269 profiles into MongoDB, then switches the active manifest. It also consumes the existing Spark speed-layer JSON batches, upserts 269-sensor summaries keyed by step and checkpoints completed batch filenames. PostgreSQL continues to serve individual observations and forecasts.

| MongoDB collection | Document key |
|---|---|
| `sensor_profiles` | Run ID and original sensor ID |
| `manifests` | Active training run or stream checkpoint |
| `network_ticks` | Five-minute event step |

Open [the dashboard](http://127.0.0.1:8000) and select a sensor to see its training profile. [The sensor 0 endpoint](http://127.0.0.1:8000/api/analytics/0) returns the active manifest, profile and latest available network summary. The latest summary may be null during feed warm-up. MongoDB has no published host port. This configuration is intended for a local classroom deployment.

## Local tests

With Java and PySpark 3.5.9 available, run `python scripts/run_tests.py`. Spark parity checks run against the real 307-sensor tensor and the projected D04 data. Without PySpark, the parity test is skipped. The MongoDB unit test uses an in-memory test double. Run the distributed verifier for real service checks.
