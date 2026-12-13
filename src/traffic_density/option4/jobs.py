"""Queue a bounded Gold publication on the existing Spark application."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from . import store
from .contracts import identity, namespace, utc_now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("baseline", "backfill"))
    parser.add_argument("--from", dest="start")
    parser.add_argument("--to", dest="end")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if bool(args.start) != bool(args.end) or (args.kind == "backfill" and not args.start):
        parser.error("Provide both from and to UTC dates for backfill")
    scope = namespace()
    run_id = args.run_id or datetime.now(timezone.utc).date().isoformat()
    key = identity(scope, args.kind, run_id, args.start, args.end)
    request = {"_id": key, "namespace": scope, "kind": args.kind, "status": "queued", "created_at": utc_now()}
    if args.start:
        request.update({"from": args.start, "to": args.end})
    db = store.connect()
    db.jobs.update_one({"_id": key}, {"$setOnInsert": request}, upsert=True)
    db.jobs.update_one({"_id": key, "status": "failed"},
                       {"$set": {"status": "queued", "attempts": 0}, "$unset": {"error": ""}})
    print(key)


if __name__ == "__main__":
    main()
