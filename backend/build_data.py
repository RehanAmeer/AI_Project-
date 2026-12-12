import json
import logging
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from backend.teams import FULL_MEMBERS, canonical_team
from src.match_eligibility import is_t20_international


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT / "data" / "raw"
ANALYTICS_DB_PATH = ROOT / "data" / "analytics.sqlite"
LOGGER = logging.getLogger("backend.build_data")


@dataclass(frozen=True)
class BuildSummary:
    match_count: int
    delivery_count: int
    player_count: int
    date_start: str
    date_end: str
    skipped: dict[str, int]


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE matches (
            match_id TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            match_type TEXT NOT NULL,
            match_classification TEXT NOT NULL,
            gender TEXT NOT NULL,
            competition TEXT,
            team1 TEXT NOT NULL,
            team2 TEXT NOT NULL,
            first_innings_team TEXT,
            team1_score INTEGER,
            team2_score INTEGER,
            venue TEXT,
            toss_winner TEXT,
            toss_decision TEXT,
            winner TEXT,
            outcome_result TEXT,
            outcome_method TEXT,
            margin_type TEXT,
            margin_value REAL
        );
        CREATE TABLE deliveries (
            match_id TEXT NOT NULL,
            date TEXT NOT NULL,
            innings_no INTEGER NOT NULL,
            batting_team TEXT NOT NULL,
            bowling_team TEXT NOT NULL,
            over INTEGER NOT NULL,
            ball INTEGER NOT NULL,
            batter TEXT,
            batter_id TEXT,
            bowler TEXT,
            bowler_id TEXT,
            non_striker TEXT,
            runs_batter INTEGER NOT NULL,
            runs_extras INTEGER NOT NULL,
            runs_total INTEGER NOT NULL,
            extras_type TEXT,
            wicket_kind TEXT,
            player_out TEXT
        );
        CREATE TABLE players (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            team TEXT NOT NULL
        );
        CREATE TABLE elo_history (
            team TEXT NOT NULL,
            date TEXT NOT NULL,
            match_id TEXT NOT NULL,
            rating_after REAL NOT NULL,
            PRIMARY KEY (team, match_id)
        );
        CREATE INDEX matches_date_idx ON matches(date);
        CREATE INDEX matches_team1_date_idx ON matches(team1, date);
        CREATE INDEX matches_team2_date_idx ON matches(team2, date);
        CREATE INDEX matches_venue_date_idx ON matches(venue, date);
        CREATE INDEX deliveries_match_idx ON deliveries(match_id);
        CREATE INDEX deliveries_match_innings_over_ball_idx
            ON deliveries(match_id, innings_no, over, ball);
        CREATE INDEX deliveries_batter_date_idx ON deliveries(batter_id, date);
        CREATE INDEX deliveries_bowler_date_idx ON deliveries(bowler_id, date);
        CREATE INDEX players_team_name_idx ON players(team, name);
        CREATE INDEX elo_history_team_date_idx
            ON elo_history(team, date, match_id);
        """
    )


def _match_date(info: dict[str, Any]) -> str | None:
    dates = info.get("dates")
    if not isinstance(dates, list) or not dates or not isinstance(dates[0], str):
        return None
    try:
        return date.fromisoformat(dates[0][:10]).isoformat()
    except ValueError:
        return None


def _match_teams(info: dict[str, Any]) -> tuple[str, str] | None:
    names = info.get("teams")
    if not isinstance(names, list) or len(names) != 2:
        return None
    teams = [canonical_team(name) for name in names]
    if any(team is None for team in teams) or teams[0] == teams[1]:
        return None
    return teams[0], teams[1]


def _player_registry(info: dict[str, Any]) -> dict[str, str]:
    registry = info.get("registry")
    people = registry.get("people") if isinstance(registry, dict) else None
    if not isinstance(people, dict):
        return {}
    return {
        name: str(player_id)
        for name, player_id in people.items()
        if isinstance(name, str) and player_id is not None
    }


def _number(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _ball_number(delivery: dict[str, Any], fallback: int) -> int:
    actual_delivery = delivery.get("actual_delivery")
    if isinstance(actual_delivery, (str, int, float)):
        text = str(actual_delivery)
        if "." in text:
            try:
                ball = int(text.rsplit(".", 1)[1])
            except ValueError:
                return fallback
            if ball > 0:
                return ball
    return fallback


def _wicket_values(delivery: dict[str, Any]) -> tuple[str | None, str | None]:
    wickets = delivery.get("wickets")
    if not isinstance(wickets, list):
        return None, None
    kinds = []
    players_out = []
    for wicket in wickets:
        if not isinstance(wicket, dict):
            continue
        kind = wicket.get("kind")
        player_out = wicket.get("player_out")
        if isinstance(kind, str) and kind:
            kinds.append(kind)
        if isinstance(player_out, str) and player_out:
            players_out.append(player_out)
    return (
        "; ".join(kinds) or None,
        "; ".join(players_out) or None,
    )


def _delivery_rows(
    match_id: str,
    match_date: str,
    teams: tuple[str, str],
    innings: Any,
    registry: dict[str, str],
) -> tuple[list[tuple[Any, ...]], dict[str, int | None], str | None]:
    if not isinstance(innings, list):
        return [], {teams[0]: None, teams[1]: None}, None
    rows = []
    scores = {teams[0]: 0, teams[1]: 0}
    first_innings_team = None
    score_seen: set[str] = set()
    for innings_no, innings_record in enumerate(innings, start=1):
        if not isinstance(innings_record, dict):
            continue
        batting_team = canonical_team(innings_record.get("team"))
        if batting_team not in teams:
            continue
        bowling_team = teams[1] if batting_team == teams[0] else teams[0]
        if innings_no == 1:
            first_innings_team = batting_team
        overs = innings_record.get("overs")
        if not isinstance(overs, list):
            continue
        for over_record in overs:
            if not isinstance(over_record, dict):
                continue
            raw_over = _number(over_record.get("over"))
            deliveries = over_record.get("deliveries")
            if not isinstance(deliveries, list):
                continue
            for delivery_index, delivery in enumerate(deliveries, start=1):
                if not isinstance(delivery, dict):
                    continue
                runs = delivery.get("runs")
                runs = runs if isinstance(runs, dict) else {}
                extras = delivery.get("extras")
                extras = extras if isinstance(extras, dict) else {}
                runs_batter = _number(runs.get("batter"))
                runs_extras = _number(runs.get("extras"))
                runs_total = _number(runs.get("total"))
                if innings_no <= 2:
                    scores[batting_team] = (scores[batting_team] or 0) + runs_total
                    score_seen.add(batting_team)
                wicket_kind, player_out = _wicket_values(delivery)
                batter = delivery.get("batter")
                bowler = delivery.get("bowler")
                non_striker = delivery.get("non_striker")
                extras_type = ", ".join(
                    key for key in extras if isinstance(key, str)
                ) or None
                rows.append(
                    (
                        match_id,
                        match_date,
                        innings_no,
                        batting_team,
                        bowling_team,
                        raw_over + 1,
                        _ball_number(delivery, delivery_index),
                        batter if isinstance(batter, str) else None,
                        registry.get(batter) if isinstance(batter, str) else None,
                        bowler if isinstance(bowler, str) else None,
                        registry.get(bowler) if isinstance(bowler, str) else None,
                        non_striker if isinstance(non_striker, str) else None,
                        runs_batter,
                        runs_extras,
                        runs_total,
                        extras_type,
                        wicket_kind,
                        player_out,
                    )
                )
    return (
        rows,
        {
            team: scores[team] if team in score_seen else None
            for team in teams
        },
        first_innings_team,
    )


def _margin(outcome: dict[str, Any]) -> tuple[str | None, float | None]:
    by = outcome.get("by")
    if not isinstance(by, dict):
        return None, None
    for kind, value in by.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(kind), float(value)
    return None, None


def _insert_players(
    connection: sqlite3.Connection,
    info: dict[str, Any],
    teams: tuple[str, str],
    registry: dict[str, str],
) -> None:
    rosters = info.get("players")
    if not isinstance(rosters, dict):
        return
    rows = []
    for source_team, names in rosters.items():
        team = canonical_team(source_team)
        if team not in teams or not isinstance(names, list):
            continue
        for name in names:
            if not isinstance(name, str):
                continue
            player_id = registry.get(name)
            if player_id:
                rows.append((player_id, name, team))
    connection.executemany(
        "INSERT OR IGNORE INTO players(id, name, team) VALUES (?, ?, ?)",
        rows,
    )


def _insert_match(
    connection: sqlite3.Connection,
    match_id: str,
    info: dict[str, Any],
    innings: Any,
    match_date: str,
    teams: tuple[str, str],
) -> int:
    registry = _player_registry(info)
    delivery_rows, scores, first_innings_team = _delivery_rows(
        match_id,
        match_date,
        teams,
        innings,
        registry,
    )
    event = info.get("event")
    competition = event.get("name") if isinstance(event, dict) else None
    venue = info.get("venue")
    venue = venue.strip() if isinstance(venue, str) and venue.strip() else None
    toss = info.get("toss")
    toss = toss if isinstance(toss, dict) else {}
    toss_winner = canonical_team(toss.get("winner"))
    toss_decision = toss.get("decision")
    toss_decision = (
        toss_decision.strip().casefold()
        if isinstance(toss_decision, str)
        else None
    )
    outcome = info.get("outcome")
    outcome = outcome if isinstance(outcome, dict) else {}
    winner = canonical_team(outcome.get("winner"))
    if winner not in teams:
        winner = None
    margin_type, margin_value = _margin(outcome)
    connection.execute(
        "INSERT INTO matches("
        "match_id, date, match_type, match_classification, gender, "
        "competition, team1, team2, first_innings_team, team1_score, "
        "team2_score, venue, toss_winner, toss_decision, winner, "
        "outcome_result, outcome_method, margin_type, margin_value"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            match_id,
            match_date,
            str(info.get("match_type", "")).upper(),
            str(info.get("team_type", "")).casefold(),
            str(info.get("gender", "")).casefold(),
            competition if isinstance(competition, str) else None,
            teams[0],
            teams[1],
            first_innings_team,
            scores[teams[0]],
            scores[teams[1]],
            venue,
            toss_winner if toss_winner in teams else None,
            toss_decision,
            winner,
            outcome.get("result")
            if isinstance(outcome.get("result"), str)
            else None,
            outcome.get("method")
            if isinstance(outcome.get("method"), str)
            else None,
            margin_type,
            margin_value,
        ),
    )
    connection.executemany(
        "INSERT INTO deliveries("
        "match_id, date, innings_no, batting_team, bowling_team, over, ball, "
        "batter, batter_id, bowler, bowler_id, non_striker, runs_batter, "
        "runs_extras, runs_total, extras_type, wicket_kind, player_out"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        delivery_rows,
    )
    _insert_players(connection, info, teams, registry)
    return len(delivery_rows)


def _ordered_matches(connection: sqlite3.Connection) -> list[tuple[Any, ...]]:
    return connection.execute(
        "SELECT match_id, date, team1, team2, winner, outcome_result "
        "FROM matches "
        "ORDER BY date, CAST(match_id AS INTEGER), match_id"
    ).fetchall()


def _store_elo_history(connection: sqlite3.Connection) -> None:
    ratings = {team: 1500.0 for team in FULL_MEMBERS}
    rows = []
    for match_id, match_date, team1, team2, winner, result in _ordered_matches(
        connection
    ):
        rating1 = ratings[team1]
        rating2 = ratings[team2]
        expected1 = 1.0 / (1.0 + 10 ** ((rating2 - rating1) / 400.0))
        if winner == team1:
            score1 = 1.0
        elif winner == team2:
            score1 = 0.0
        elif isinstance(result, str) and result.casefold() in {"tie", "draw"}:
            score1 = 0.5
        else:
            score1 = None
        if score1 is not None:
            change = 20.0 * (score1 - expected1)
            ratings[team1] += change
            ratings[team2] -= change
        rows.extend(
            (
                (team1, match_date, match_id, ratings[team1]),
                (team2, match_date, match_id, ratings[team2]),
            )
        )
    connection.executemany(
        "INSERT INTO elo_history(team, date, match_id, rating_after) "
        "VALUES (?, ?, ?, ?)",
        rows,
    )


def build_database(
    raw_dir: Path = RAW_DATA_DIR,
    database_path: Path = ANALYTICS_DB_PATH,
) -> BuildSummary:
    raw_dir = Path(raw_dir)
    database_path = Path(database_path)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Cricsheet raw-data directory not found: {raw_dir}")
    database_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{database_path.stem}.",
        suffix=".sqlite",
        dir=database_path.parent,
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    skipped: Counter[str] = Counter()
    delivery_count = 0
    try:
        connection = sqlite3.connect(temporary_path)
        try:
            _create_schema(connection)
            with connection:
                for path in sorted(raw_dir.glob("*.json")):
                    try:
                        with path.open(encoding="utf-8") as source:
                            payload = json.load(source)
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                        LOGGER.warning("Skipping unreadable Cricsheet file %s: %s", path.name, error)
                        skipped["unreadable_file"] += 1
                        continue
                    if not isinstance(payload, dict):
                        skipped["invalid_json_root"] += 1
                        continue
                    info = payload.get("info")
                    if not isinstance(info, dict):
                        skipped["missing_info"] += 1
                        continue
                    if not is_t20_international(info) or str(
                        info.get("gender", "")
                    ).casefold() != "male":
                        skipped["not_mens_t20i"] += 1
                        continue
                    teams = _match_teams(info)
                    if teams is None:
                        skipped["not_both_full_members"] += 1
                        continue
                    match_date = _match_date(info)
                    if match_date is None:
                        skipped["missing_or_invalid_date"] += 1
                        continue
                    delivery_count += _insert_match(
                        connection,
                        path.stem,
                        info,
                        payload.get("innings"),
                        match_date,
                        teams,
                    )
                _store_elo_history(connection)
            counts = connection.execute(
                "SELECT COUNT(*), MIN(date), MAX(date) FROM matches"
            ).fetchone()
            player_count = connection.execute(
                "SELECT COUNT(*) FROM players"
            ).fetchone()[0]
            if not counts or counts[0] == 0:
                raise ValueError(
                    "No men's Full Member T20I matches were found in the raw data."
                )
        finally:
            connection.close()
        os.replace(temporary_path, database_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    LOGGER.info(
        "Built analytics database: matches=%d deliveries=%d players=%d skipped=%s",
        counts[0],
        delivery_count,
        player_count,
        dict(skipped),
    )
    return BuildSummary(
        match_count=counts[0],
        delivery_count=delivery_count,
        player_count=player_count,
        date_start=counts[1],
        date_end=counts[2],
        skipped=dict(skipped),
    )


def elo_before(
    team: str,
    match_date: str | date,
    database_path: Path = ANALYTICS_DB_PATH,
) -> float:
    canonical = canonical_team(team)
    if canonical is None:
        raise ValueError(f"Unknown ICC Full Member team: {team}")
    if isinstance(match_date, datetime):
        cutoff = match_date.date().isoformat()
    elif isinstance(match_date, date):
        cutoff = match_date.isoformat()
    elif isinstance(match_date, str):
        try:
            cutoff = date.fromisoformat(match_date[:10]).isoformat()
        except ValueError as error:
            raise ValueError(
                "match_date must be an ISO date or date instance."
            ) from error
    else:
        raise ValueError("match_date must be an ISO date or date instance.")
    if not Path(database_path).is_file():
        return 1500.0
    with closing(sqlite3.connect(database_path)) as connection:
        row = connection.execute(
            "SELECT rating_after FROM elo_history "
            "WHERE team = ? AND date < ? "
            "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC "
            "LIMIT 1",
            (canonical, cutoff),
        ).fetchone()
    return float(row[0]) if row else 1500.0


def dataset_metadata(
    database_path: Path = ANALYTICS_DB_PATH,
) -> dict[str, Any]:
    database_path = Path(database_path)
    if not database_path.is_file():
        raise FileNotFoundError(
            "Analytics database is missing; run python -m backend.build_data."
        )
    with closing(sqlite3.connect(database_path)) as connection:
        count, start_date, end_date = connection.execute(
            "SELECT COUNT(*), MIN(date), MAX(date) FROM matches"
        ).fetchone()
        venues = [
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT venue FROM matches "
                "WHERE venue IS NOT NULL AND trim(venue) <> '' "
                "ORDER BY venue COLLATE NOCASE"
            )
        ]
    return {
        "teams": list(FULL_MEMBERS),
        "venues": venues,
        "date_range": {"start": start_date, "end": end_date},
        "match_count": count,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    summary = build_database()
    print(
        f"Built {ANALYTICS_DB_PATH}: {summary.match_count} matches, "
        f"{summary.delivery_count} deliveries, {summary.player_count} players "
        f"({summary.date_start} to {summary.date_end})."
    )


if __name__ == "__main__":
    main()
