import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from backend.teams import canonical_team, team_names


_KARACHI = ZoneInfo("Asia/Karachi")
_OVERS_INFO_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)(?:/\d+(?:\.\d+)?)?\s*ov\b",
    re.IGNORECASE,
)
_PLACEHOLDER_PATTERN = re.compile(r"\{\{.*?\}\}")


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or _PLACEHOLDER_PATTERN.search(text):
        return None
    return text


def _status(match: dict[str, Any]) -> str:
    values = [
        str(match.get(key) or "").strip().upper()
        for key in ("state", "stage", "status")
    ]
    for value in values:
        if value in {"LIVE", "IN_PROGRESS", "INPLAY"}:
            return "live"
        if value in {
            "POST",
            "FINISHED",
            "COMPLETED",
            "RESULT",
            "ABANDONED",
        }:
            return "completed"
        if value in {"PRE", "SCHEDULED", "NOT_STARTED"}:
            return "upcoming"
    reported = next((value for value in values if value), "missing")
    raise ValueError(f"Unsupported match state: {reported}")


def _start_time(match: dict[str, Any]) -> tuple[str | None, str | None]:
    value = _clean_text(match.get("start_time"))
    if value is None:
        return None, None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None, None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    local = parsed.astimezone(_KARACHI)
    display_time = local.strftime("%I:%M %p").lstrip("0")
    display = f"{local:%a} {local.day} {local:%b}, {display_time} PKT"
    return local.isoformat(timespec="seconds"), display


def _score(entry: dict[str, Any]) -> str | None:
    value = entry.get("score")
    if value is None:
        return None
    return _clean_text(str(value))


def _overs(match: dict[str, Any], teams: list[dict[str, Any]]) -> str | None:
    for entry in reversed(teams):
        info = _clean_text(entry.get("score_info"))
        if info:
            found = _OVERS_INFO_PATTERN.search(info)
            if found:
                return found.group(1)

    value = match.get("live_overs")
    if value is None:
        return None
    text = str(value).strip()
    if "." not in text:
        return text
    whole, fraction = text.split(".", 1)
    if len(fraction) > 1:
        balls = int(fraction[:2])
    else:
        balls = int(fraction)
    if 0 <= balls < 6:
        return f"{whole}.{balls}"
    return None


def _run_rate(teams: list[dict[str, Any]], overs: str | None) -> float | None:
    if not overs:
        return None
    try:
        whole, _, ball_part = overs.partition(".")
        completed_overs = int(whole)
        balls = int(ball_part or "0")
        if balls >= 6:
            return None
        balls_bowled = completed_overs * 6 + balls
        if balls_bowled == 0:
            return None
        current = next(
            (
                entry
                for entry in teams
                if entry.get("is_live") and entry.get("score") is not None
            ),
            None,
        )
        if current is None:
            current = next(
                (
                    entry
                    for entry in reversed(teams)
                    if entry.get("score") is not None
                    and _OVERS_INFO_PATTERN.search(
                        _clean_text(entry.get("score_info")) or ""
                    )
                ),
                None,
            )
        if current is None:
            current = next(
                (entry for entry in reversed(teams) if entry.get("score") is not None),
                None,
            )
        if current is None:
            return None
        runs = int(re.match(r"\d+", str(current["score"])).group())
        return round(runs * 6 / balls_bowled, 2)
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return None


def _venue(match: dict[str, Any]) -> str | None:
    ground = match.get("ground")
    if isinstance(ground, dict):
        return _clean_text(ground.get("name"))
    return _clean_text(ground)


def _toss_text(match: dict[str, Any], teams: list[dict[str, Any]]) -> str | None:
    toss = match.get("toss")
    if not isinstance(toss, dict):
        return None
    team_id = toss.get("team_id")
    team_name = next(
        (
            (entry.get("team") or {}).get("name")
            for entry in teams
            if isinstance(entry.get("team"), dict)
            and str((entry.get("team") or {}).get("id")) == str(team_id)
        ),
        None,
    )
    team = canonical_team(team_name) if isinstance(team_name, str) else None
    choice = _clean_text(toss.get("choice"))
    if team and choice:
        action = "field" if choice.casefold() == "bowl" else choice
        return f"{team} elected to {action}"
    if team:
        return f"{team} won the toss"
    return None


def normalize_match(match: dict[str, Any]) -> dict[str, Any]:
    names = team_names(match)
    if len(names) != 2:
        raise ValueError("Match does not contain two identifiable teams.")
    team1 = canonical_team(names[0])
    team2 = canonical_team(names[1])
    if team1 is None or team2 is None:
        raise ValueError("Match contains a non-Full-Member team.")
    canonical = [team1, team2]

    raw_teams = match.get("teams")
    teams = raw_teams if isinstance(raw_teams, list) else []
    team_entries = [
        entry if isinstance(entry, dict) else {}
        for entry in teams
    ]
    status = _status(match)
    start_time_iso, start_time_display = _start_time(match)
    overs = _overs(match, team_entries)
    result_text = None
    if status == "completed":
        result_text = _clean_text(match.get("status_text")) or _clean_text(
            match.get("result_text")
        )
    scores = [_score(entry) for entry in team_entries[:2]]
    while len(scores) < 2:
        scores.append(None)

    if status == "upcoming":
        summary_text = (
            f"Starts {start_time_display}" if start_time_display else "Scheduled"
        )
    elif status == "completed":
        summary_text = result_text or "Completed"
    else:
        score_summary = " | ".join(
            f"{team}: {score}"
            for team, score in zip(canonical, scores)
            if score is not None
        )
        summary_text = (
            score_summary
            or _clean_text(match.get("status_text"))
            or "In progress"
        )

    series = match.get("series")
    series_title = (
        _clean_text(series.get("name")) if isinstance(series, dict) else None
    )
    return {
        "id": str(match.get("id") or match.get("slug") or ""),
        "status": status,
        "team1": canonical[0],
        "team2": canonical[1],
        "team1_score": scores[0],
        "team2_score": scores[1],
        "overs": overs,
        "run_rate": _run_rate(team_entries, overs),
        "summary_text": summary_text,
        "venue": _venue(match),
        "series_title": series_title,
        "start_time_iso": start_time_iso,
        "start_time_display": start_time_display,
        "result_text": result_text,
        "toss_text": _toss_text(match, team_entries),
    }
