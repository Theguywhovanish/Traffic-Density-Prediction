"""Serve real D04 files locally without Docker. No replay or invented readings."""

import argparse
import logging
import os
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_density import pems_crawler
from traffic_density.deploy import local_db
from traffic_density.deploy.contracts import tick_to_array, validate_event_mapping
from traffic_density.deploy.forecasting import StatefulForecaster
from traffic_density.deploy.ingest import send_available, write_json_atomic
from traffic_density.deploy.storage import commit_tick, db_connection, previous_complete_ticks
from traffic_density.pems_ingest import load_sensor_mapping


def serve_files(stop, shared, directory, sensors, model):
    with db_connection() as conn:
        last = conn.execute("SELECT step, source_file FROM observations ORDER BY step DESC LIMIT 1").fetchone()
        state = {}
        if last:
            step, filename = last
            state.update(last_step=step, last_source_file=filename)
            for count in range(13, 0, -1):
                history = previous_complete_ticks(conn, step + 1, len(sensors), count)
                if history:
                    model.seed(history)
                    state["contiguous_ticks"] = count
                    break

        def publish(event):
            validate_event_mapping(event, model.sensor_mapping)
            readings = tick_to_array(event, len(sensors))
            saved = model.history.copy()
            try:
                prediction = model.accept(event["step"], readings, event["timestamp"])
                commit_tick(conn, event, readings, prediction, "STID Hybrid")
            except Exception:
                model.history = saved
                raise

        while not stop.is_set():
            try:
                send_available(directory, sensors, publish, state)
                state["last_error"] = None
            except Exception as exc:
                logging.exception("D04 file ingestion failed")
                state["last_error"] = str(exc)
            write_json_atomic(shared / "pems_ingest_status.json", state)
            stop.wait(15)


def crawl(stop, shared):
    args = pems_crawler.parser().parse_args(["--status-file", str(shared / "pems_crawler_status.json")])
    db = pems_crawler.initialize_database(args.database)
    try:
        while not stop.is_set():
            ok = pems_crawler.poll(args, db)
            stop.wait(args.interval_seconds if ok else 60)
    finally:
        db.close()


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--external-crawler", action="store_true", help="Only watch the D04 archive")
    args = parser.parse_args()
    shared = ROOT / "data/processed/d04_local"
    shared.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        D04_SQLITE_PATH=str(shared / "serving.sqlite3"), SHARED_DIR=str(shared),
        MODEL_PATH=str(ROOT / "artifacts/d04_269/stid/stid_hybrid.npz"),
        DISTANCE_PATH=str(ROOT / "data/processed/d04_sensor_subset_269/distance_d04_subset.csv"),
        SENSOR_MAPPING_PATH=str(ROOT / "data/geo/d04_269_sensor_mapping.csv"),
        COORDINATES_PATH=str(ROOT / "data/geo/sensor_coordinates.csv"),
        DASHBOARD_PATH=str(ROOT / "stack/dashboard.html"), EXPECTED_SENSORS="269")
    from traffic_density.deploy import api
    sensors = load_sensor_mapping(api.SENSOR_MAPPING_PATH)
    model = StatefulForecaster(os.environ["MODEL_PATH"], api.DISTANCE, len(sensors))
    if model.sensor_mapping != api.sensor_mapping():
        raise ValueError("STID bundle does not match the D04 station mapping")
    local_db.initialize(Path(os.environ["D04_SQLITE_PATH"]), ROOT / "stack/sql/001_schema.sql")
    stop = threading.Event()
    directory = ROOT / "data/raw/pems_realtime/D04"
    config = uvicorn.Config(api.app, host="127.0.0.1", port=args.port)
    sock = config.bind_socket()
    if args.external_crawler:
        write_json_atomic(api.CRAWLER_STATUS, {"external": True})
    else:
        threading.Thread(target=crawl, args=(stop, shared), daemon=True).start()
    reader = threading.Thread(target=serve_files, args=(stop, shared, directory, sensors, model),
                              daemon=True)
    reader.start()
    try:
        uvicorn.Server(config).run(sockets=[sock])
    finally:
        stop.set()
        reader.join(timeout=5)
        sock.close()


if __name__ == "__main__":
    main()
