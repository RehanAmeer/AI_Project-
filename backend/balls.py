import math
from typing import Any


_EXTRA_LABELS = {
    "wides": "wd",
    "noballs": "nb",
    "byes": "b",
    "legbyes": "lb",
    "penalties": "penalty",
}


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return int(value)


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _text_items(value: Any) -> list[str]:
    if isinstance(value, str):
        text = _text(value)
        return [text] if text else []
    if isinstance(value, list):
        return [text for item in value if (text := _text(item))]
    return []


def _player_names(records: list[dict[str, Any]]) -> dict[str, str]:
    names = {}
    for record in records:
        over = record.get("over")
        if not isinstance(over, dict):
            continue
        for key in ("overEndBatsmen", "overEndBowlers"):
            players = over.get(key)
            if not isinstance(players, list):
                continue
            for entry in players:
                player = entry.get("player") if isinstance(entry, dict) else None
                if not isinstance(player, dict):
                    continue
                player_id = player.get("id")
                name = _text(player.get("longName")) or _text(player.get("name"))
                if player_id is not None and name:
                    names[str(player_id)] = name
    return names


def _extras(record: dict[str, Any]) -> tuple[int | None, str | None]:
    values = {
        key: _integer(record.get(key))
        for key in _EXTRA_LABELS
    }
    known = [value for value in values.values() if value is not None]
    extras = sum(known) if known else None
    kinds = [
        _EXTRA_LABELS[key]
        for key, value in values.items()
        if value is not None and value > 0
    ]
    return extras, ", ".join(kinds) or None


def _wicket_text(record: dict[str, Any]) -> str | None:
    dismissal = record.get("dismissalText")
    if isinstance(dismissal, dict):
        return (
            _text(dismissal.get("long"))
            or _text(dismissal.get("commentary"))
            or _text(dismissal.get("short"))
        )
    return _text(dismissal)


def _commentary(record: dict[str, Any]) -> str | None:
    parts = []
    for key in (
        "commentPreTextItems",
        "commentTextItems",
        "commentPostTextItems",
    ):
        parts.extend(_text_items(record.get(key)))
    if not parts:
        dismissal = record.get("dismissalText")
        if isinstance(dismissal, dict):
            text = _text(dismissal.get("commentary"))
            if text:
                parts.append(text)
    return " ".join(parts) or None


def normalize_balls(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        return []
    valid_records = [
        record for record in records if isinstance(record, dict)
    ]
    names = _player_names(valid_records)
    normalized = []
    for record in valid_records:
        innings = _integer(record.get("inningNumber"))
        over = _integer(record.get("overNumber"))
        ball = _integer(record.get("ballNumber"))
        if innings is None or over is None or ball is None:
            continue
        extras, extras_type = _extras(record)
        normalized.append(
            {
                "innings": innings,
                "over": over,
                "ball": ball,
                "batter": names.get(str(record.get("batsmanPlayerId"))),
                "bowler": names.get(str(record.get("bowlerPlayerId"))),
                "runs": _integer(record.get("totalRuns")),
                "extras": extras,
                "extras_type": extras_type,
                "wicket_text": _wicket_text(record),
                "commentary": _commentary(record),
            }
        )
    return sorted(
        normalized,
        key=lambda item: (item["innings"], item["over"], item["ball"]),
        reverse=True,
    )


def _overs_display(value: Any) -> tuple[str | None, float | None]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, None
    if not math.isfinite(value):
        return None, None
    text = f"{value:g}"
    whole_text, separator, ball_text = text.partition(".")
    try:
        whole = int(whole_text)
        balls = int(ball_text or "0") if separator else 0
    except ValueError:
        return None, None
    if balls < 0 or balls > 6:
        return None, None
    if balls == 6:
        whole += 1
        balls = 0
    overs = whole + balls / 6
    label = f"{whole}.{balls}" if balls else str(whole)
    return label, overs


def innings_summaries(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        return []
    latest = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        innings = _integer(record.get("inningNumber"))
        over = _integer(record.get("overNumber"))
        ball = _integer(record.get("ballNumber"))
        if innings is None or over is None or ball is None:
            continue
        previous = latest.get(innings)
        if previous is None or (over, ball) > previous[0]:
            latest[innings] = ((over, ball), record)

    summaries = []
    for innings, (_, record) in sorted(latest.items()):
        total_runs = _integer(record.get("totalInningRuns"))
        overs_label, overs_value = _overs_display(record.get("oversActual"))
        run_rate = (
            round(total_runs / overs_value, 2)
            if total_runs is not None and overs_value
            else None
        )
        summaries.append(
            {
                "innings": innings,
                "total_runs": total_runs,
                "overs": overs_label,
                "running_run_rate": run_rate,
            }
        )
    return summaries
