import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class CacheEntry:
    payload: dict[str, Any]
    fetched_at: datetime
    ttl_seconds: int

    def is_fresh(self, now: datetime | None = None) -> bool:
        current = now or datetime.now(timezone.utc)
        return (current - self.fetched_at).total_seconds() < self.ttl_seconds


class SQLiteCache:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS cache_entries ("
                "cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, "
                "fetched_at TEXT NOT NULL, ttl_seconds INTEGER NOT NULL)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get(self, key: str) -> CacheEntry | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload, fetched_at, ttl_seconds "
                "FROM cache_entries WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return CacheEntry(
            payload=json.loads(row[0]),
            fetched_at=datetime.fromisoformat(row[1]),
            ttl_seconds=row[2],
        )

    def put(
        self,
        key: str,
        payload: dict[str, Any],
        fetched_at: datetime,
        ttl_seconds: int,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO cache_entries "
                "(cache_key, payload, fetched_at, ttl_seconds) VALUES (?, ?, ?, ?)",
                (
                    key,
                    json.dumps(payload, ensure_ascii=False),
                    fetched_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
                    ttl_seconds,
                ),
            )

    def info(self) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*), MAX(fetched_at) FROM cache_entries"
            ).fetchone()
        return {"entries": row[0], "last_updated": row[1]}


_lock_guard = threading.Lock()
_key_locks: dict[str, threading.Lock] = {}


@contextmanager
def single_flight(key: str) -> Iterator[None]:
    with _lock_guard:
        lock = _key_locks.setdefault(key, threading.Lock())
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
