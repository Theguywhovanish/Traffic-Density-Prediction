"""Check the current distributed feature job, HDFS and the Mongo-backed API."""

import argparse
import json
import subprocess
import time
from urllib.error import URLError

from verify_stack import get


def compose(*args):
    return subprocess.run(["docker", "compose", "-f", "docker-compose.yml", "-f",
                           "docker-compose.p0.yml", *args], check=True, text=True,
                          capture_output=True, timeout=45).stdout.strip()


def check(base):
    job = compose("ps", "--all", "--format", "{{.State}} {{.ExitCode}}", "spark-features")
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
    report = json.loads(compose("exec", "-T", "api", "cat", "/shared/features/report.json"))
    if report["manifest"] != manifest:
        raise RuntimeError("The API has not switched to the current Spark run yet")
    root = manifest["storage"]
    if not root.startswith("hdfs://namenode:8020/traffic/d04/train/"):
        raise RuntimeError("Unexpected storage location")
    prefix = ("exec", "-T", "namenode", "hdfs")
    if "Live datanodes (2)" not in compose(*prefix, "dfsadmin", "-report"):
        raise RuntimeError("Expected two live HDFS DataNodes")
    for name in ("graph", "readings", "features"):
        compose(*prefix, "dfs", "-test", "-e", f"{root}/{name}/_SUCCESS")
    count = int(compose("exec", "-T", "mongo", "mongosh", "--quiet", "traffic", "--eval",
                        "db.sensor_profiles.countDocuments({run_id:db.manifests.findOne({_id:'active'}).run_id})"))
    if count != 269:
        raise RuntimeError(f"Expected 269 MongoDB sensor profiles, found {count}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait-seconds", type=int, default=600)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_seconds
    while True:
        try:
            print(json.dumps(check(args.url), indent=2))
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
