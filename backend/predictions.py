import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


class PredictionStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS predictions ("
                "match_id TEXT PRIMARY KEY, team1 TEXT NOT NULL, "
                "team2 TEXT NOT NULL, start_time TEXT NOT NULL, "
                "p_team1 REAL NOT NULL, predicted_winner TEXT NOT NULL, "
                "created_at TEXT NOT NULL, actual_winner TEXT NULL, "
                "correct INTEGER NULL)"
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

    def save(
        self,
        match_id: str,
        team1: str,
        team2: str,
        start_time: str,
        p_team1: float,
        predicted_winner: str,
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO predictions "
                "(match_id, team1, team2, start_time, p_team1, "
                "predicted_winner, created_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(match_id) DO UPDATE SET "
                "team1=excluded.team1, team2=excluded.team2, "
                "start_time=excluded.start_time, p_team1=excluded.p_team1, "
                "predicted_winner=excluded.predicted_winner, "
                "created_at=excluded.created_at",
                (
                    match_id,
                    team1,
                    team2,
                    start_time,
                    p_team1,
                    predicted_winner,
                    created_at,
                ),
            )
