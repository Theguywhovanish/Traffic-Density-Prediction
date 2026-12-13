"""Non-mutating host-side health and data-path checks for the running Docker stack."""

import argparse
import json
import time
from urllib.error import URLError, HTTPError
from urllib.request import urlopen


def get(base: str, endpoint: str):
    with urlopen(base.rstrip("/") + endpoint, timeout=6) as response:
        return json.load(response)


def main():
    p = argparse.ArgumentParser(description="Verify the 269-sensor D04 live Kafka/Spark/DB/API stack")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--wait-seconds", type=int, default=120)
    p.add_argument("--require-events", action="store_true")
    args = p.parse_args()
    deadline = time.monotonic() + args.wait_seconds
    while True:
        try:
            health = get(args.url, "/health")
            status = get(args.url, "/api/status")
            metrics = get(args.url, "/api/metrics")
            if health["status"] != "ok":
                raise RuntimeError("API health failure")
            live_sensors = int(status.get("expected_sensors", 0))
            speed_snapshot = status.get("spark_speed_latest") or {}
            complete = (
                live_sensors == 269
                and len(status.get("sensor_ids", [])) == live_sensors
                and status.get("latest_tick_sensor_count") == live_sensors
                and status.get("sensor_observations", 0) >= live_sensors
                and status.get("forecasts", 0) > 0
                and status.get("batch_ready")
                and speed_snapshot.get("sensor_count") == live_sensors
                and status.get("ingest_status", {}).get("last_step") is not None
            )
            if complete or not args.require_events:
                print("API HEALTH: OK")
                ingest = status.get("ingest_status", {})
                summary = {
                    "dataset": status.get("dataset"),
                    "model": status.get("model"),
                    "expected_sensors": live_sensors,
                    "active_sensor_ids": len(status.get("sensor_ids", [])),
                    "latest_tick_sensor_count": status.get("latest_tick_sensor_count"),
                    "last_event_time": status.get("last_event_time"),
                    "last_source_file": status.get("last_source_file"),
                    "forecasts": status.get("forecasts"),
                    "verified_forecasts": status.get("verified_forecasts"),
                    "batch_ready": status.get("batch_ready"),
                    "spark_sensor_count": speed_snapshot.get("sensor_count"),
                    "ingest": {key: ingest.get(key) for key in
                               ("last_step", "events_sent", "last_error")},
                    "online_metrics": metrics.get("online_metrics", []),
                }
                print(json.dumps(summary, indent=2))
                if args.require_events:
                    print("END-TO-END DATA CHECK: PASS")
                else:
                    print("Use --require-events to also require a complete 269-sensor live tick, Spark output and forecasts")
                return
            print("Waiting for a complete live 269-sensor tick, Spark output and forecasts...", flush=True)
        except (HTTPError, URLError, TimeoutError, ConnectionError) as error:
            print(f"Waiting for API: {error}", flush=True)
        if time.monotonic() >= deadline:
            raise SystemExit("Timed out waiting for stack; inspect `docker compose logs` for the failing service")
        time.sleep(3)


if __name__ == "__main__":
    main()
