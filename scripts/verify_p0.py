"""Check the current distributed feature job, HDFS and the Mongo-backed API."""

import argparse
from datetime import datetime, timezone
import json
import subprocess
import time
from urllib.error import URLError

from verify_stack import get


def compose(*args, p1=False):
    files = ["-f", "docker-compose.yml", "-f", "docker-compose.p0.yml"]
    if p1:
        files.extend(["-f", "docker-compose.p1.yml"])
    return subprocess.run(["docker", "compose", *files, *args], check=True, text=True,
                          capture_output=True, timeout=45).stdout.strip()


def check_stream(status, result):
    progress = status.get("spark_stream") or {}
    latest = status.get("spark_speed_latest") or {}
    reported = progress.get("reported_at")
    if not reported or (datetime.now(timezone.utc) - datetime.fromisoformat(reported)).total_seconds() > 60:
        raise RuntimeError("No recent Spark query progress")
    if (progress.get("master") != "spark://spark-master:7077"
            or not any("kafka" in str(source).lower() for source in progress.get("sources", []))
            or progress.get("topic") != "pems04.d04_live_ticks"
            or not progress.get("event_time", {}).get("watermark")
            or latest.get("sensor_count") != 269 or latest.get("step") != status.get("last_step")
            or (result.get("latest_network") or {}).get("step") != latest.get("step")):
        raise RuntimeError("Waiting for Kafka, Spark, MongoDB and PostgreSQL to agree on a D04 tick")
    if (result.get("sensor") or {}).get("worst_horizon_min") not in (15, 30, 60):
        raise RuntimeError("Missing P1 persistence profile")
    checkpoint = "hdfs://namenode:8020/traffic/d04/checkpoints/kafka-speed-v1"
    if progress.get("checkpoint") != checkpoint:
        raise RuntimeError("Unexpected streaming checkpoint")
    compose("exec", "-T", "namenode", "hdfs", "dfs", "-test", "-e", checkpoint + "/commits", p1=True)
    # Ask this driver's Spark UI for active executors, not just registered workers.
    code = ("import sys, urllib.request as u; "
            "print(u.urlopen('http://spark-speed:4040/api/v1/applications/'+sys.argv[1]+'/executors',"
            "timeout=5).read().decode())")
    workers = json.loads(compose("exec", "-T", "spark-speed", "python3", "-c", code,
                                 progress["application_id"], p1=True))
    hosts = {w["hostPort"].rsplit(":", 1)[0] for w in workers
             if w["id"] != "driver" and w["isActive"] and w["completedTasks"] > 0}
    if len(hosts) < 2:
        raise RuntimeError("Waiting for tasks completed on both worker hosts")
    return {"worker_hosts": sorted(hosts), "query": progress["query_id"],
            "watermark": progress["event_time"]["watermark"], "step": latest["step"]}


def check(base, p1=False):
    job = compose("ps", "--all", "--format", "{{.State}} {{.ExitCode}}", "spark-features", p1=p1)
    if job != "exited 0":
        raise RuntimeError(f"Spark feature job status: {job or 'not started'}")
    status = get(base, "/api/status")
    if not status.get("analytics_enabled") or len(status["sensor_ids"]) != 269:
        raise RuntimeError("The API must have MongoDB enabled and 269 active sensor IDs")
    result = get(base, f"/api/analytics/{status['sensor_ids'][0]}")
    manifest = result.get("manifest") or {}
    profile = result.get("sensor") or {}
    if (manifest.get("master") != "spark://spark-master:7077"
            or manifest.get("feature_rows") != 3196258
            or len(manifest.get("feature_columns", [])) != 26
            or profile.get("rows") != 11882 or profile.get("run_id") != manifest.get("run_id")):
        raise RuntimeError("No complete distributed D04 training run in MongoDB yet")
    report = json.loads(compose("exec", "-T", "api", "cat", "/shared/features/report.json", p1=p1))
    if report["manifest"] != manifest:
        raise RuntimeError("The API has not switched to the current Spark run yet")
    root = manifest["storage"]
    if not root.startswith("hdfs://namenode:8020/traffic/d04/train/"):
        raise RuntimeError("Unexpected storage location")
    prefix = ("exec", "-T", "namenode", "hdfs")
    if "Live datanodes (2)" not in compose(*prefix, "dfsadmin", "-report", p1=p1):
        raise RuntimeError("Expected two live HDFS DataNodes")
    for name in ("graph", "readings", "features"):
        compose(*prefix, "dfs", "-test", "-e", f"{root}/{name}/_SUCCESS", p1=p1)
    count = int(compose("exec", "-T", "mongo", "mongosh", "--quiet", "traffic", "--eval",
                        "db.sensor_profiles.countDocuments({run_id:db.manifests.findOne({_id:'active'}).run_id})", p1=p1))
    if count != 269:
        raise RuntimeError(f"Expected 269 MongoDB sensor profiles, found {count}")
    if p1:
        return {**manifest, "stream": check_stream(status, result)}
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait-seconds", type=int, default=600)
    parser.add_argument("--p1", action="store_true", help="Also require the distributed direct Kafka stream")
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_seconds
    while True:
        try:
            print(json.dumps(check(args.url, args.p1), indent=2))
            print("Spark, HDFS and MongoDB profile checks passed.")
            return
        except (RuntimeError, URLError, OSError, subprocess.SubprocessError) as exc:
            detail = getattr(exc, "stderr", None) or str(exc)
            if time.monotonic() >= deadline or "permission denied" in detail.lower():
                raise SystemExit(detail)
            print(detail, flush=True)
            time.sleep(10)


if __name__ == "__main__":
    main()
