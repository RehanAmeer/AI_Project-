import pandas as pd


SUPPORTED_GENDERS = {"male", "female"}
API_GENDER_NAMES = {
    "men": "male",
    "male": "male",
    "women": "female",
    "female": "female",
}
API_T20I_CLASS_IDS = {"male": "3", "female": "10"}


def is_t20_international(metadata):
    match_type = str(
        metadata.get("match_type", metadata.get("format", ""))
    ).strip().upper()
    classification = str(
        metadata.get(
            "team_type",
            metadata.get("match_classification", metadata.get("classification", "")),
        )
    ).strip().lower()
    gender = str(metadata.get("gender", "")).strip().lower()

    return (
        match_type == "T20"
        and classification == "international"
        and gender in SUPPORTED_GENDERS
    )


def filter_t20_internationals(matches):
    required_columns = {
        "match_type",
        "match_classification",
        "gender",
    }
    missing_columns = required_columns.difference(matches.columns)
    if missing_columns:
        raise ValueError(
            "T20I verification metadata is missing: "
            + ", ".join(sorted(missing_columns))
        )

    match_types = matches["match_type"].astype("string").str.strip().str.upper()
    classifications = (
        matches["match_classification"]
        .astype("string")
        .str.strip()
        .str.lower()
    )
    genders = matches["gender"].astype("string").str.strip().str.lower()
    eligible = (
        match_types.eq("T20")
        & classifications.eq("international")
        & genders.isin(SUPPORTED_GENDERS)
    )
    filtered = matches.loc[eligible].copy()
    if filtered.empty:
        raise ValueError("No verified Men's or Women's T20I matches are available.")
    return filtered


def is_api_sh_t20i(metadata, requested_gender=None):
    match_format = str(metadata.get("format", "")).strip().lower()
    response_gender = metadata.get("gender")
    if response_gender is not None:
        response_gender = API_GENDER_NAMES.get(
            str(response_gender).strip().lower()
        )
        if response_gender is None:
            return False

    expected_gender = None
    if requested_gender is not None:
        expected_gender = API_GENDER_NAMES.get(
            str(requested_gender).strip().lower()
        )
        if expected_gender is None:
            return False

    gender = response_gender or expected_gender

    if gender not in SUPPORTED_GENDERS:
        return False
    if (
        expected_gender is not None
        and response_gender is not None
        and response_gender != expected_gender
    ):
        return False

    if match_format not in {"t20", "t20i"}:
        return False

    match_type = metadata.get("match_type")
    if match_type is not None and str(match_type).strip().lower() not in {
        "t20",
        "t20i",
    }:
        return False

    classification = metadata.get(
        "match_classification", metadata.get("classification")
    )
    if (
        classification is not None
        and str(classification).strip().lower() != "international"
    ):
        return False

    international_class_id = metadata.get("international_class_id")
    if international_class_id not in (None, ""):
        expected_class_id = API_T20I_CLASS_IDS[gender]
        if str(international_class_id).strip() != expected_class_id:
            return False
    elif match_format == "t20":
        return False

    return True
