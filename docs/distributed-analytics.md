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

## P1 direct Kafka stream

Apply the files in order. The default deployment and P0 keep the original bridge. For P1 the bridge is disabled and Spark subscribes directly to `pems04.d04_live_ticks`. The predictor remains an independent Kafka consumer. When updating an existing deployment, stop the old bridge and speed job first to release resources. Omit the crawl profile when using a host crawler.

```powershell
docker compose -f docker-compose.yml -f docker-compose.p0.yml -f docker-compose.p1.yml --profile crawl config --quiet
docker compose -f docker-compose.yml -f docker-compose.p0.yml -f docker-compose.p1.yml --profile crawl up --build -d
python scripts/verify_p0.py --p1 --wait-seconds 900
```

The two workers each provide one core. The feature job releases those cores before the seasonal batch runs. The long-running speed job starts last. Stop `spark-speed` before rerunning the batch jobs on this two-core cluster. The first speed launch resolves `spark-sql-kafka-0-10_2.12:3.5.9` into the persistent Ivy volume. The other jobs use the Spark distribution's built-in libraries.

### Training analysis

Spark broadcasts the static neighborhood slots, then joins the readings and neighbor aggregates on sensor and step with a sort-merge join. The lag features retain the original 26-column contract. A separate pass over the saved table uses lead windows to score persistence at +15, +30 and +60 minutes. Each horizon uses only targets present at exactly the required step. The unpivoted errors are averaged and pivoted into three MAE columns in vehicles per mile. A Python UDF picks the highest-error horizon per sensor, choosing the shorter horizon on a tie. These fields appear in MongoDB and the dashboard. They are training-period diagnostics and must stay outside the model input table.

### Event time and restart behavior

Each Kafka value contains one complete network tick. Before updating state, Spark checks the event version, source, offset-aware timestamp, five-minute step, all 269 identity triples and measurement ranges. Spark uses a 15-minute event-time watermark and deduplicates by step and event time. An out-of-order reading newer than the watermark can still contribute. A reading at or behind an already advanced watermark is discarded. The watermark advances with observed event time, so wall-clock downtime alone does not expire the history.

The first launch reads the earliest retained offsets. Restarts use the offsets and deduplication state under `hdfs://namenode:8020/traffic/d04/checkpoints/kafka-speed-v1`. Missing retained offsets cause a visible failure. Keep the checkpoint, shared output and MongoDB volumes together. The bridge uses a separate checkpoint and batch sequence.

Each micro-batch publishes an atomic JSON file under `/shared/kafka_speed_v1`. Retries replace the same batch file. A late batch cannot move the latest snapshot backwards. MongoDB upserts summaries by step and uses a separate Kafka import checkpoint. The API reports query progress under `/api/status` in `spark_stream`.

The P1 verifier requires a recent heartbeat, a Kafka source, a watermark, an HDFS commit directory, two active executor hosts with completed tasks, and matching latest steps in PostgreSQL, Spark and MongoDB. It needs actual D04 events. For a restart check, record the query ID, run ID and latest step, then run the following commands.

```powershell
docker compose -f docker-compose.yml -f docker-compose.p0.yml -f docker-compose.p1.yml restart spark-speed
python scripts/verify_p0.py --p1 --wait-seconds 900
```

The query ID should persist, the run ID should change, and the latest step should remain stable or advance. The automated test in `tests/test_p1_stream.py` uses files carrying Kafka value payloads and a temporary checkpoint. It checks watermark behavior, replay, duplicates and repeated starts with the same Spark state. The test needs a working Hadoop local filesystem. On Windows it skips the checkpoint test when Hadoop support is absent.

## Local tests

With Java and PySpark 3.5.9 available, run `python scripts/run_tests.py`. Spark parity checks run against the real 307-sensor tensor and the projected D04 data. Without PySpark, the parity test is skipped. The MongoDB unit test uses an in-memory test double. Run the distributed verifier for real service checks.
