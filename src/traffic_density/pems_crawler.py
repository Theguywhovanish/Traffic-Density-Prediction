"""Poll the public Caltrans PeMS 5-minute aggregate feeds and archive raw TXT files."""

from __future__ import annotations

import argparse
import hashlib
import json
from html.parser import HTMLParser
import logging
from pathlib import Path
import re
import socket
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
HOME_URL = "https://pems.dot.ca.gov/"
AVAILABLE_DISTRICTS = (3, 4, 5, 6, 7, 8, 10, 11, 12)
AGGREGATE_NAME = re.compile(r"^5minagg_(\d{14})\.txt$", re.IGNORECASE)
TIMESTAMP_LINE = re.compile(rb"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}$")
LOG = logging.getLogger("traffic_density.pems_crawler")


@dataclass(frozen=True)
class RecentFile:
    district: int
    filename: str
    url: str
    published_at: str

    @property
    def source_key(self) -> str:
        return self.url


class _HomepageParser(HTMLParser):
    """Read district rows and their explicitly labeled Recent files links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[list[str], list[tuple[str, str]]]] = []
        self.all_links: list[tuple[str, str]] = []
        self._in_row = False
        self._in_cell = False
        self._in_anchor = False
        self._cells: list[str] = []
        self._links: list[tuple[str, str]] = []
        self._cell_text = ""
        self._anchor_href = ""
        self._anchor_text = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        if tag == "tr":
            self._in_row = True
            self._cells = []
            self._links = []
        elif self._in_row and tag in ("td", "th"):
            self._in_cell = True
            self._cell_text = ""
        elif self._in_row and tag == "a":
            self._in_anchor = True
            self._anchor_href = attrs_dict.get("href") or ""
            self._anchor_text = ""

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_text += data
        if self._in_anchor:
            self._anchor_text += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_anchor:
            link = (self._anchor_text.strip(), self._anchor_href)
            self._links.append(link)
            self.all_links.append(link)
            self._in_anchor = False
        elif tag in ("td", "th") and self._in_cell:
            self._cells.append(" ".join(self._cell_text.split()))
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            self.rows.append((self._cells, self._links))
            self._in_row = False


class _DirectoryParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = ""

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.links.append((self._text.strip(), self._href))
            self._href = None


def _get(url: str, timeout: int = 30):
    request = Request(url, headers={"User-Agent": "Traffic-Density-Prediction/1.0 (public PeMS feed reader)"})
    return urlopen(request, timeout=timeout)


def discover_directories(districts: tuple[int, ...], timeout: int = 30) -> dict[int, str]:
    """Get only links labeled Recent files in rows labeled 5-minute aggregate."""
    with _get(HOME_URL, timeout) as response:
        content_type = response.headers.get_content_type()
        if content_type not in ("text/html", "application/xhtml+xml"):
            raise RuntimeError(f"PeMS landing page returned unexpected content type: {content_type}")
        html = response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")

    parser = _HomepageParser()
    parser.feed(html)
    found: dict[int, str] = {}
    for cells, links in parser.rows:
        row_text = " ".join(cells).casefold()
        if "5-minute aggregate" not in row_text:
            continue
        district_match = re.search(r"\bdistrict\s+(\d+)\b", " ".join(cells), re.IGNORECASE)
        if not district_match:
            continue
        district = int(district_match.group(1))
        if district not in districts:
            continue
        for label, href in links:
            if label.casefold() == "recent files" and href:
                directory_url = urljoin(HOME_URL, href)
                parsed = urlparse(directory_url)
                if parsed.scheme == "https" and parsed.netloc == "pems.dot.ca.gov":
                    found[district] = directory_url
                break

    # Some page variants use cards/divs instead of table rows. In that case,
    # still accept only the explicitly labeled Recent files links whose path
    # is the verified PeMS 5-minute feed directory (/feeds/Dn/Data/5min/).
    for label, href in parser.all_links:
        if not href or not label.casefold().startswith("recent files"):
            continue
        directory_url = urljoin(HOME_URL, href)
        parsed = urlparse(directory_url)
        match = re.fullmatch(r"/feeds/D(\d+)/Data/5min/?", parsed.path, re.IGNORECASE)
        if (parsed.scheme == "https" and parsed.netloc == "pems.dot.ca.gov" and match):
            district = int(match.group(1))
            if district in districts:
                found[district] = directory_url

    missing = sorted(set(districts) - set(found))
    if missing:
        raise RuntimeError(
            "Could not confirm a public 'Recent files' 5-minute aggregate link for district(s) "
            f"{missing}; PeMS page structure may have changed."
        )
    return found


def discover_files(directories: dict[int, str], timeout: int = 30) -> list[RecentFile]:
    files: list[RecentFile] = []
    for district, directory_url in directories.items():
        with _get(directory_url, timeout) as response:
            content_type = response.headers.get_content_type()
            if content_type not in ("text/html", "application/xhtml+xml"):
                raise RuntimeError(f"PeMS recent-files listing for D{district:02} returned {content_type}")
            html = response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")
        parser = _DirectoryParser()
        parser.feed(html)
        listing_url = urlparse(directory_url)
        if not parser.links:
            raise RuntimeError(f"Empty or changed PeMS directory listing for D{district:02}")
        matched = 0
        for label, href in parser.links:
            # Directory indexes may render the name as a clipped label or
            # place it in an adjacent icon/link. The href is the canonical
            # filename; derive it from the URL path and use link text only as
            # a fallback.
            filename = Path(unquote(urlparse(href).path)).name or label.strip()
            match = AGGREGATE_NAME.fullmatch(filename)
            if not match:
                continue
            file_url = urljoin(directory_url, href)
            parsed_file = urlparse(file_url)
            expected_prefix = f"/feeds/D{district}/Data/5min/"
            if (parsed_file.scheme != "https" or parsed_file.netloc != listing_url.netloc
                    or not parsed_file.path.startswith(expected_prefix)
                    or Path(parsed_file.path).name != filename):
                LOG.warning("Skipping unexpected PeMS file link for D%02d: %s", district, file_url)
                continue
            stamp = datetime.strptime(match.group(1), "%Y%m%d%H%M%S").isoformat(sep=" ")
            files.append(RecentFile(district, filename, file_url, stamp))
            matched += 1
        if matched == 0:
            LOG.warning("D%02d listing had links but none matched 5minagg_<timestamp>.txt; sample links=%r",
                        district, parser.links[:8])
            raise RuntimeError(f"No timestamped 5minagg files found in D{district:02} listing; refusing to assume empty feed")
    return files


def initialize_database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""
        CREATE TABLE IF NOT EXISTS files (
            source_key TEXT PRIMARY KEY,
            district INTEGER NOT NULL,
            filename TEXT NOT NULL,
            source_url TEXT NOT NULL,
            published_at TEXT,
            discovered_at TEXT NOT NULL,
            downloaded_at TEXT,
            local_path TEXT,
            file_size INTEGER,
            sha256 TEXT,
            status TEXT NOT NULL,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            last_error TEXT
        )
    """)
    db.commit()
    return db


def record_attempt(db: sqlite3.Connection, item: RecentFile, status: str,
                   error: str | None = None) -> None:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    db.execute("""
        INSERT INTO files(source_key, district, filename, source_url, published_at,
                          discovered_at, status, attempt_count, last_error)
        VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
        ON CONFLICT(source_key) DO UPDATE SET
            filename=excluded.filename, published_at=excluded.published_at,
            status=excluded.status,
            attempt_count=files.attempt_count + CASE WHEN excluded.status='downloading' THEN 1 ELSE 0 END,
            last_error=excluded.last_error
    """, (item.source_key, item.district, item.filename, item.url, item.published_at, now, status, error))
    db.commit()


def record_success(db: sqlite3.Connection, item: RecentFile, path: Path, size: int, digest: str) -> None:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    db.execute("""
        UPDATE files SET status='success', downloaded_at=?, local_path=?, file_size=?, sha256=?, last_error=NULL
        WHERE source_key=?
    """, (now, str(path), size, digest, item.source_key))
    db.commit()


def is_successful(db: sqlite3.Connection, item: RecentFile) -> bool:
    row = db.execute("SELECT status, local_path FROM files WHERE source_key=?", (item.source_key,)).fetchone()
    return bool(row and (row[0] == "archived" or
                         (row[0] == "success" and row[1] and Path(row[1]).is_file())))


def _validate_text_file(path: Path) -> None:
    with path.open("rb") as stream:
        first_line = stream.readline().strip()
        if not TIMESTAMP_LINE.fullmatch(first_line):
            raise ValueError("response is not a PeMS 5-minute TXT data file (missing interval timestamp)")
        found_record = False
        for _ in range(20):
            line = stream.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            fields = stripped.split(b",")
            if len(fields) >= 2 and fields[0].strip().isdigit():
                found_record = True
                break
        if not found_record:
            raise ValueError("response has no recognizable comma-separated station records")


def download(item: RecentFile, output_dir: Path, db: sqlite3.Connection,
             timeout: int = 60, retries: int = 3, backoff: float = 2.0) -> bool:
    district_dir = output_dir / f"D{item.district:02}"
    district_dir.mkdir(parents=True, exist_ok=True)
    target = district_dir / item.filename
    part = target.with_name(target.name + ".part")
    record_attempt(db, item, "downloading")
    for attempt in range(1, retries + 1):
        try:
            digest = hashlib.sha256()
            size = 0
            with _get(item.url, timeout) as response:
                content_type = response.headers.get_content_type()
                if content_type in ("text/html", "application/xhtml+xml"):
                    raise ValueError(f"refusing HTML response ({content_type})")
                with part.open("wb") as stream:
                    while chunk := response.read(1024 * 128):
                        stream.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
            if size == 0:
                raise ValueError("downloaded file is empty")
            _validate_text_file(part)
            final_path = target
            checksum = digest.hexdigest()
            if target.exists():
                existing_hash = hashlib.sha256(target.read_bytes()).hexdigest()
                if existing_hash == checksum:
                    part.unlink()
                else:
                    final_path = target.with_name(f"{target.stem}_{checksum[:10]}{target.suffix}")
                    if final_path.exists():
                        if hashlib.sha256(final_path.read_bytes()).hexdigest() != checksum:
                            raise FileExistsError(f"download filename conflict: {final_path}")
                        part.unlink()
                    else:
                        part.replace(final_path)
            elif part.exists():
                part.replace(target)
            record_success(db, item, final_path, size, checksum)
            LOG.info("downloaded D%02d %s (%s bytes, sha256=%s)", item.district, item.filename, size, checksum)
            return True
        except HTTPError as exc:
            reason = f"HTTP {exc.code} {exc.reason}"
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt == retries:
                record_attempt(db, item, "failed", reason)
                LOG.error("failed D%02d %s: %s", item.district, item.filename, reason)
                break
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = backoff * (2 ** (attempt - 1))
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    try:
                        delay = max(delay, (parsedate_to_datetime(retry_after) - datetime.now().astimezone()).total_seconds())
                    except (TypeError, ValueError):
                        pass
            LOG.warning("retrying D%02d %s after %s (attempt %d/%d)", item.district, item.filename, reason, attempt, retries)
            time.sleep(max(0, delay))
        except (URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
            reason = str(exc)
            part.unlink(missing_ok=True)
            if attempt == retries:
                record_attempt(db, item, "failed", reason)
                LOG.error("failed D%02d %s: %s", item.district, item.filename, reason)
                break
            LOG.warning("retrying D%02d %s after %s (attempt %d/%d)", item.district, item.filename, reason, attempt, retries)
            time.sleep(backoff * (2 ** (attempt - 1)))
        finally:
            if part.exists() and not is_successful(db, item):
                part.unlink(missing_ok=True)
    return False


def _districts(value: str) -> tuple[int, ...]:
    try:
        result = tuple(dict.fromkeys(int(part.strip()) for part in value.split(",") if part.strip()))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("districts must be comma-separated numbers, for example 4 or 3,4,5") from exc
    if not result or any(district not in AVAILABLE_DISTRICTS for district in result):
        raise argparse.ArgumentTypeError(f"choose one or more districts from {AVAILABLE_DISTRICTS}")
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Poll public PeMS 5-minute aggregate files and archive original TXT data")
    p.add_argument("--districts", type=_districts, default=(4,),
                   help="comma-separated Caltrans districts (default: 4, matching this PEMS04 project)")
    p.add_argument("--once", action="store_true", help="check/download one cycle, then exit")
    p.add_argument("--dry-run", action="store_true", help="list eligible files without downloading or changing SQLite")
    p.add_argument("--interval-seconds", type=int, default=300, help="poll interval (default: 300 seconds)")
    p.add_argument("--timeout-seconds", type=int, default=60)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/raw/pems_realtime")
    p.add_argument("--database", type=Path, default=ROOT / "data/pems_crawler.sqlite3")
    p.add_argument("--log-file", type=Path, default=ROOT / "logs/pems_crawler.log")
    p.add_argument("--status-file", type=Path, help="Publish the latest poll result for the dashboard")
    return p


def _configure_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")])


def run_cycle(args: argparse.Namespace, db: sqlite3.Connection | None, *,
              refresh_existing: bool = False) -> None:
    LOG.info("checking PeMS recent files for district(s) %s", ",".join(f"D{d:02}" for d in args.districts))
    directories = discover_directories(args.districts, args.timeout_seconds)
    files = discover_files(directories, args.timeout_seconds)
    LOG.info("discovered %d timestamped 5-minute aggregate file(s)", len(files))
    pending = failed = 0
    for item in sorted(files, key=lambda file: (file.district, file.published_at)):
        if db is not None and not refresh_existing and is_successful(db, item):
            continue
        pending += 1
        if args.dry_run:
            print(f"D{item.district:02} {item.filename} | {item.url}")
            continue
        if db is None:
            raise RuntimeError("database must be initialized outside dry-run mode")
        try:
            if not download(item, args.output_dir, db, args.timeout_seconds, args.retries):
                failed += 1
        except Exception:
            failed += 1
            LOG.exception("unexpected error processing D%02d %s", item.district, item.filename)
    if failed:
        raise RuntimeError(f"{failed} of {pending} pending PeMS downloads failed. See crawler log.")
    if args.dry_run:
        LOG.info("dry-run complete: %d file(s) eligible; no downloads or state changes", pending)
    else:
        LOG.info("cycle complete: %d file(s) pending", pending)


def poll(args: argparse.Namespace, db: sqlite3.Connection | None) -> bool:
    error = None
    try:
        run_cycle(args, db)
    except (URLError, OSError, RuntimeError, ValueError) as exc:
        if isinstance(getattr(exc, "reason", exc), socket.gaierror):
            error = "DNS lookup failed for pems.dot.ca.gov. Check network access for the crawler."
        else:
            error = str(exc)
        LOG.error("PeMS poll failed: %s", error)
    if args.status_file:
        args.status_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"last_poll": datetime.now().astimezone().isoformat(),
                                   "last_error": error}), encoding="utf-8")
        tmp.replace(args.status_file)
    return error is None


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.interval_seconds < 1 or args.timeout_seconds < 1 or args.retries < 1:
        parser().error("interval, timeout, and retries must be positive")
    _configure_logging(args.log_file)
    db = None if args.dry_run else initialize_database(args.database)
    try:
        while True:
            started = time.monotonic()
            ok = poll(args, db)
            if args.once:
                return 0 if ok else 1
            interval = args.interval_seconds if ok else min(args.interval_seconds, 60)
            remaining = max(1.0, interval - (time.monotonic() - started))
            LOG.info("next check in %.0f seconds; press Ctrl+C to stop", remaining)
            time.sleep(remaining)
    except KeyboardInterrupt:
        LOG.info("stopped by user")
    finally:
        if db is not None:
            db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
