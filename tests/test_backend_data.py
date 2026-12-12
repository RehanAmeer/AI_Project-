import json
import shutil
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pytest

from backend.build_data import BuildSummary, build_database, elo_before
from backend.teams import FULL_MEMBERS


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_MATCH = ROOT / "data" / "raw" / "1001349.json"


@pytest.fixture
def sample_database(tmp_path: Path) -> tuple[Path, BuildSummary]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    copied_sample = raw_dir / SAMPLE_MATCH.name
    shutil.copyfile(SAMPLE_MATCH, copied_sample)
    database_path = tmp_path / "analytics.sqlite"
    summary = build_database(raw_dir, database_path)
    return database_path, summary


def test_elo_before_excludes_results_on_the_match_date(
    sample_database: tuple[Path, BuildSummary],
) -> None:
    database_path, summary = sample_database
    with SAMPLE_MATCH.open(encoding="utf-8") as source:
        raw_match = json.load(source)
    info = raw_match["info"]
    winner = info["outcome"]["winner"]
    loser = next(team for team in info["teams"] if team != winner)
    match_date = info["dates"][0]

    assert elo_before(winner, match_date, database_path) == 1500.0
    assert (
        elo_before(
            winner,
            f"{match_date}T23:59:59",
            database_path,
        )
        == 1500.0
    )
    assert elo_before(loser, match_date, database_path) == 1500.0
    assert elo_before(
        winner,
        (date.fromisoformat(match_date) + timedelta(days=1)),
        database_path,
    ) > 1500.0
    assert summary.match_count == 1


def test_delivery_rows_match_the_raw_sample_delivery_count(
    sample_database: tuple[Path, BuildSummary],
) -> None:
    database_path, summary = sample_database
    with SAMPLE_MATCH.open(encoding="utf-8") as source:
        raw_match = json.load(source)
    raw_count = sum(
        len(over.get("deliveries", []))
        for innings in raw_match["innings"]
        for over in innings.get("overs", [])
    )
    with closing(sqlite3.connect(database_path)) as connection:
        stored_count = connection.execute(
            "SELECT COUNT(*) FROM deliveries WHERE match_id = ?",
            (SAMPLE_MATCH.stem,),
        ).fetchone()[0]
    assert stored_count == raw_count
    assert summary.delivery_count == raw_count


def test_builder_excludes_womens_and_non_full_member_matches(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    shutil.copyfile(SAMPLE_MATCH, raw_dir / SAMPLE_MATCH.name)
    with SAMPLE_MATCH.open(encoding="utf-8") as source:
        womens_match = json.load(source)
    womens_match["info"]["gender"] = "female"
    (raw_dir / "womens.json").write_text(
        json.dumps(womens_match),
        encoding="utf-8",
    )
    non_member_match = json.loads(json.dumps(womens_match))
    non_member_match["info"]["gender"] = "male"
    non_member_match["info"]["teams"][0] = "Mali"
    (raw_dir / "non_member.json").write_text(
        json.dumps(non_member_match),
        encoding="utf-8",
    )

    summary = build_database(raw_dir, tmp_path / "analytics.sqlite")

    assert summary.match_count == 1
    assert summary.skipped["not_mens_t20i"] == 1
    assert summary.skipped["not_both_full_members"] == 1


def test_meta_endpoint_reads_built_dataset_only(
    sample_database: tuple[Path, BuildSummary],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend import main

    database_path, summary = sample_database
    monkeypatch.setattr(main, "ANALYTICS_DB_PATH", database_path)

    response = main.analytics_meta()

    assert response["teams"] == list(FULL_MEMBERS)
    assert response["match_count"] == summary.match_count
    assert response["date_range"] == {
        "start": summary.date_start,
        "end": summary.date_end,
    }
    assert response["source"] == "cache"
