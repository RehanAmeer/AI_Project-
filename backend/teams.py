import re
from collections import Counter
from typing import Any

from src.match_eligibility import is_api_sh_t20i


FULL_MEMBERS = (
    "India",
    "Australia",
    "England",
    "Pakistan",
    "South Africa",
    "New Zealand",
    "Sri Lanka",
    "West Indies",
    "Bangladesh",
    "Zimbabwe",
    "Afghanistan",
    "Ireland",
)


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


TEAM_ALIASES = {
    _key(alias): canonical
    for canonical, aliases in {
        "India": ("India", "IND", "Ind", "India Men"),
        "Australia": ("Australia", "AUS", "Australia Men"),
        "England": ("England", "ENG", "England Men"),
        "Pakistan": ("Pakistan", "PAK", "Pakistan Men"),
        "South Africa": ("South Africa", "SA", "RSA", "South Africa Men"),
        "New Zealand": ("New Zealand", "NZ", "New Zealand Men"),
        "Sri Lanka": ("Sri Lanka", "SL", "Sri Lanka Men"),
        "West Indies": ("West Indies", "WI", "Windies", "West Indies Men"),
        "Bangladesh": ("Bangladesh", "BAN", "Bangladesh Men"),
        "Zimbabwe": ("Zimbabwe", "ZIM", "Zimbabwe Men"),
        "Afghanistan": ("Afghanistan", "AFG", "Afghanistan Men"),
        "Ireland": ("Ireland", "IRE", "Ireland Men"),
    }.items()
    for alias in aliases
}

_VARIANT_PATTERN = re.compile(
    r"\b(?:women(?:['’]?s)?|ladies|u[\s-]?19|under[\s-]?19|"
    r"emerging|academy|xi)\b",
    re.IGNORECASE,
)
_A_TEAM_PATTERN = re.compile(
    r"\b(?:india|australia|england|pakistan|south africa|new zealand|"
    r"sri lanka|west indies|bangladesh|zimbabwe|afghanistan|ireland)\s+a\b"
    r"|\ba\s+(?:team|side|xi)\b",
    re.IGNORECASE,
)
_DOMESTIC_PATTERN = re.compile(
    r"\b(?:ipl|psl|bbl|cpl|bpl|sa20|the hundred|hundred|t20 blast|"
    r"vitality blast|big bash|super smash|premier league|franchise|"
    r"domestic|exhibition|invitational)\b",
    re.IGNORECASE,
)
_SLUG_SUFFIX_PATTERN = re.compile(
    r"-(?:(?:\d+)(?:st|nd|rd|th)-)?(?:t20i|t20|odi|test)$",
    re.IGNORECASE,
)


def canonical_team(name: str | None) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    return TEAM_ALIASES.get(_key(name))


def team_names(match: dict[str, Any]) -> list[str]:
    teams = match.get("teams")
    if isinstance(teams, list) and len(teams) == 2:
        names = []
        for entry in teams:
            if isinstance(entry, dict):
                team = entry.get("team")
                if isinstance(team, dict):
                    names.append(team.get("name") or "")
                elif isinstance(team, str):
                    names.append(team)
                else:
                    names.append(entry.get("name") or "")
            elif isinstance(entry, str):
                names.append(entry)
            else:
                names.append("")
        if all(isinstance(name, str) and name.strip() for name in names):
            return names

    slug = match.get("slug")
    if not isinstance(slug, str) or "-vs-" not in slug:
        return []
    left, right = slug.split("-vs-", 1)
    right = _SLUG_SUFFIX_PATTERN.sub("", right)
    return [left.replace("-", " "), right.replace("-", " ")]


def _marker_reason(match: dict[str, Any], names: list[str]) -> str | None:
    series = match.get("series")
    series_name = series.get("name", "") if isinstance(series, dict) else ""
    text = " ".join(
        str(value or "")
        for value in (
            match.get("title"),
            match.get("slug"),
            series_name,
            *names,
        )
    )
    if _VARIANT_PATTERN.search(text) or _A_TEAM_PATTERN.search(text):
        return "women_u19_a_emerging_or_xi"
    if _DOMESTIC_PATTERN.search(text):
        return "domestic_franchise_or_exhibition"
    return None


def filter_mens_full_member_t20is(
    matches: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept = []
    dropped: Counter[str] = Counter()

    for match in matches:
        if not isinstance(match, dict) or not is_api_sh_t20i(match, "men"):
            dropped["unverified_or_not_mens_t20i"] += 1
            continue

        names = team_names(match)
        marker_reason = _marker_reason(match, names)
        if marker_reason:
            dropped[marker_reason] += 1
            continue
        if len(names) != 2 or any(not name.strip() for name in names):
            dropped["teams_unidentified"] += 1
            continue

        canonical = [canonical_team(name) for name in names]
        if any(team is None for team in canonical):
            dropped["not_both_full_members"] += 1
            continue

        kept.append(dict(match))

    report = dict(dropped)
    report["kept"] = len(kept)
    report["dropped"] = sum(dropped.values())
    return kept, report
