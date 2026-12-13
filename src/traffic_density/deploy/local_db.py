"""Use the serving schema and parameterized queries with a local SQLite file."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3


class _Cursor(sqlite3.Cursor):
    def execute(self, sql, parameters=()):
        return super().execute(sql.replace("%s", "?"), parameters)

    def executemany(self, sql, rows):
        return super().executemany(sql.replace("%s", "?"), rows)


class _Connection(sqlite3.Connection):
    @contextmanager
    def cursor(self):
        cur = super().cursor(factory=_Cursor)
        try:
            yield cur
        finally:
            cur.close()

    @contextmanager
    def transaction(self):
        self.execute("BEGIN")
        try:
            yield
            self.commit()
        except BaseException:
            self.rollback()
            raise

    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


def connect(path):
    return sqlite3.connect(path, timeout=10, isolation_level=None, factory=_Connection)


def initialize(path: Path, schema: Path):
    # Only Compose needs the ALTER/UPDATE migrations for pre-D04 volumes.
    if sqlite3.sqlite_version_info < (3, 33, 0):
        raise RuntimeError("Local serving requires SQLite 3.33 or newer for UPDATE FROM")
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        for sql in schema.read_text(encoding="utf-8").split(";"):
            if sql.strip().startswith(("CREATE TABLE", "CREATE INDEX")):
                conn.execute(sql)
