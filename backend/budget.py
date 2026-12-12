import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


class Budget:
    def __init__(
        self,
        path: Path,
        limit_month: int = 1000,
        hard_stop_month: int = 950,
        limit_today: int = 30,
    ) -> None:
        self.path = Path(path)
        self.limit_month = limit_month
        self.hard_stop_month = hard_stop_month
        self.limit_today = limit_today
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS api_calls (called_at TEXT NOT NULL)"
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

    def snapshot(self, now: datetime | None = None) -> dict[str, int]:
        current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        day = current.date().isoformat()
        month = current.strftime("%Y-%m")
        with self._connect() as connection:
            month_count = connection.execute(
                "SELECT COUNT(*) FROM api_calls WHERE substr(called_at, 1, 7) = ?",
                (month,),
            ).fetchone()[0]
            day_count = connection.execute(
                "SELECT COUNT(*) FROM api_calls WHERE substr(called_at, 1, 10) = ?",
                (day,),
            ).fetchone()[0]
        return {
            "used_month": month_count,
            "limit_month": self.limit_month,
            "used_today": day_count,
        }

    def reserve_call(self, now: datetime | None = None) -> bool:
        current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        timestamp = current.isoformat(timespec="seconds")
        snapshot = self.snapshot(current)
        if (
            snapshot["used_month"] >= self.hard_stop_month
            or snapshot["used_today"] >= self.limit_today
        ):
            return False

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            month_count = connection.execute(
                "SELECT COUNT(*) FROM api_calls WHERE substr(called_at, 1, 7) = ?",
                (current.strftime("%Y-%m"),),
            ).fetchone()[0]
            day_count = connection.execute(
                "SELECT COUNT(*) FROM api_calls WHERE substr(called_at, 1, 10) = ?",
                (current.date().isoformat(),),
            ).fetchone()[0]
            if (
                month_count >= self.hard_stop_month
                or day_count >= self.limit_today
            ):
                connection.rollback()
                return False
            connection.execute(
                "INSERT INTO api_calls (called_at) VALUES (?)",
                (timestamp,),
            )
            connection.commit()
        return True
