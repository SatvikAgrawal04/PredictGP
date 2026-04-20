from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .ingestion import DEFAULT_PROCESSED_DIR, _write_parquet


DEFAULT_FEATURE_DIR = Path("data/processed/features")
DEFAULT_FEATURE_YEARS = (2023, 2024, 2025)

TEAM_NAME_NORMALIZATION = {
    "Alfa Romeo": "Sauber",
    "Kick Sauber": "Sauber",
    "AlphaTauri": "Racing Bulls",
    "RB": "Racing Bulls",
}

TEAM_ID_NORMALIZATION = {
    "alfa": "sauber",
    "sauber": "sauber",
    "alphatauri": "racing_bulls",
    "rb": "racing_bulls",
}

IDENTIFIER_COLUMNS = [
    "season",
    "round_number",
    "event_date",
    "event_name",
    "driver_number",
    "driver_code",
    "driver_id",
    "driver_name",
    "team",
    "team_normalized",
    "team_id",
    "team_id_normalized",
    "country",
    "location",
    "event_format",
    "is_sprint_weekend",
]

FEATURE_COLUMNS = [
    "grid_position",
    "qualifying_position",
    "qualifying_best_time_seconds",
    "q1_seconds",
    "q2_seconds",
    "q3_seconds",
    "has_q1_time",
    "has_q2_time",
    "has_q3_time",
    "qualifying_segment_reached",
    "grid_penalty_delta",
    "driver_career_starts_before_event",
    "driver_prev_finish_mean_3",
    "driver_prev_finish_mean_5",
    "driver_prev_grid_mean_3",
    "driver_prev_grid_mean_5",
    "driver_prev_quali_mean_3",
    "driver_prev_quali_mean_5",
    "driver_prev_points_mean_3",
    "driver_prev_points_mean_5",
    "driver_prev_points_total",
    "driver_prev_dnf_rate_5",
    "driver_prev_classified_rate_5",
    "driver_prev_finish_at_event_mean",
    "driver_prev_starts_at_event",
    "team_prev_finish_mean_3",
    "team_prev_finish_mean_5",
    "team_prev_grid_mean_3",
    "team_prev_quali_mean_3",
    "team_prev_points_mean_3",
    "team_prev_points_total",
    "team_prev_dnf_rate_5",
]

TARGET_COLUMNS = [
    "finish_position_model_target",
    "is_classified",
    "is_dnf",
    "is_dsq",
    "is_dns",
]

FEATURE_DATASET_COLUMNS = IDENTIFIER_COLUMNS + FEATURE_COLUMNS + TARGET_COLUMNS


def _build_feature_output_path(years: list[int], feature_dir: Path = DEFAULT_FEATURE_DIR) -> Path:
    year_label = f"{min(years)}_{max(years)}" if years else "empty"
    return feature_dir / f"rank_model_features_{year_label}.parquet"


def _replace_blank_with_unknown(series: pd.Series) -> pd.Series:
    return series.fillna("UNKNOWN").replace("", "UNKNOWN")


def _parse_years(values: list[int] | None) -> list[int]:
    if not values:
        return list(DEFAULT_FEATURE_YEARS)
    return sorted(dict.fromkeys(values))


def _read_season_parquet(kind: str, year: int, processed_dir: Path) -> pd.DataFrame:
    path = processed_dir / f"{kind}_{year}_{year}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing processed dataset: {path}")
    return pd.read_parquet(path)


def load_modeling_source(years: list[int], processed_dir: Path = DEFAULT_PROCESSED_DIR) -> pd.DataFrame:
    processed_dir = Path(processed_dir)
    results_frames = [_read_season_parquet("results", year, processed_dir) for year in years]
    events_frames = [_read_season_parquet("events", year, processed_dir) for year in years]

    results_df = pd.concat(results_frames, ignore_index=True)
    events_df = pd.concat(events_frames, ignore_index=True)

    event_columns = [
        "season",
        "round_number",
        "event_name",
        "country",
        "location",
        "event_format",
        "event_date",
    ]
    merged = results_df.merge(
        events_df[event_columns],
        on=["season", "round_number", "event_name"],
        how="left",
    )
    merged["event_date"] = pd.to_datetime(merged["event_date"])
    return merged.sort_values(["event_date", "season", "round_number", "driver_number"]).reset_index(drop=True)


def _normalize_entities(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    string_columns = [
        "driver_code",
        "driver_id",
        "driver_name",
        "team",
        "team_id",
        "country",
        "location",
        "event_format",
    ]
    for column in string_columns:
        if column in working.columns:
            working[column] = _replace_blank_with_unknown(working[column].astype("string"))

    working["team_normalized"] = working["team"].replace(TEAM_NAME_NORMALIZATION)
    working["team_id_normalized"] = working["team_id"].replace(TEAM_ID_NORMALIZATION)
    working["driver_key"] = working["driver_id"].where(working["driver_id"] != "UNKNOWN", working["driver_code"])
    working["team_key"] = working["team_id_normalized"].where(
        working["team_id_normalized"] != "UNKNOWN",
        working["team_normalized"],
    )
    return working


def _add_static_features(df: pd.DataFrame) -> pd.DataFrame:
    working = _normalize_entities(df)

    working["is_sprint_weekend"] = working["event_format"].isin(["sprint_qualifying", "sprint_shootout"]).astype(int)
    working["has_q1_time"] = working["q1_seconds"].notna().astype(int)
    working["has_q2_time"] = working["q2_seconds"].notna().astype(int)
    working["has_q3_time"] = working["q3_seconds"].notna().astype(int)
    working["qualifying_segment_reached"] = (
        working["has_q1_time"] + working["has_q2_time"] + working["has_q3_time"]
    )
    working["grid_penalty_delta"] = working["grid_position"] - working["qualifying_position"]
    return working


def _lagged_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=1).mean()


def _lagged_rolling_rate(series: pd.Series, window: int) -> pd.Series:
    return series.astype(float).shift(1).rolling(window=window, min_periods=1).mean()


def _lagged_cumulative_sum(series: pd.Series) -> pd.Series:
    return series.fillna(0).cumsum().shift(1, fill_value=0)


def _add_driver_history_features(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    grouped = working.groupby("driver_key", sort=False)

    working["driver_career_starts_before_event"] = grouped.cumcount()
    working["driver_prev_finish_mean_3"] = grouped["finish_position_model_target"].transform(lambda s: _lagged_rolling_mean(s, 3))
    working["driver_prev_finish_mean_5"] = grouped["finish_position_model_target"].transform(lambda s: _lagged_rolling_mean(s, 5))
    working["driver_prev_grid_mean_3"] = grouped["grid_position"].transform(lambda s: _lagged_rolling_mean(s, 3))
    working["driver_prev_grid_mean_5"] = grouped["grid_position"].transform(lambda s: _lagged_rolling_mean(s, 5))
    working["driver_prev_quali_mean_3"] = grouped["qualifying_position"].transform(lambda s: _lagged_rolling_mean(s, 3))
    working["driver_prev_quali_mean_5"] = grouped["qualifying_position"].transform(lambda s: _lagged_rolling_mean(s, 5))
    working["driver_prev_points_mean_3"] = grouped["points"].transform(lambda s: _lagged_rolling_mean(s, 3))
    working["driver_prev_points_mean_5"] = grouped["points"].transform(lambda s: _lagged_rolling_mean(s, 5))
    working["driver_prev_points_total"] = grouped["points"].transform(_lagged_cumulative_sum)
    working["driver_prev_dnf_rate_5"] = grouped["is_dnf"].transform(lambda s: _lagged_rolling_rate(s, 5))
    working["driver_prev_classified_rate_5"] = grouped["is_classified"].transform(lambda s: _lagged_rolling_rate(s, 5))

    driver_event_grouped = working.groupby(["driver_key", "event_name"], sort=False)
    working["driver_prev_finish_at_event_mean"] = driver_event_grouped["finish_position_model_target"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    working["driver_prev_starts_at_event"] = driver_event_grouped.cumcount()

    return working


def _add_team_history_features(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    team_event = (
        working.groupby(["season", "round_number", "event_date", "team_key"], as_index=False)
        .agg(
            team_prev_finish_source=("finish_position_model_target", "mean"),
            team_prev_grid_source=("grid_position", "mean"),
            team_prev_quali_source=("qualifying_position", "mean"),
            team_prev_points_source=("points", "sum"),
            team_prev_dnf_source=("is_dnf", "mean"),
        )
        .sort_values(["event_date", "season", "round_number", "team_key"])
        .reset_index(drop=True)
    )

    grouped = team_event.groupby("team_key", sort=False)
    team_event["team_prev_finish_mean_3"] = grouped["team_prev_finish_source"].transform(lambda s: _lagged_rolling_mean(s, 3))
    team_event["team_prev_finish_mean_5"] = grouped["team_prev_finish_source"].transform(lambda s: _lagged_rolling_mean(s, 5))
    team_event["team_prev_grid_mean_3"] = grouped["team_prev_grid_source"].transform(lambda s: _lagged_rolling_mean(s, 3))
    team_event["team_prev_quali_mean_3"] = grouped["team_prev_quali_source"].transform(lambda s: _lagged_rolling_mean(s, 3))
    team_event["team_prev_points_mean_3"] = grouped["team_prev_points_source"].transform(lambda s: _lagged_rolling_mean(s, 3))
    team_event["team_prev_points_total"] = grouped["team_prev_points_source"].transform(_lagged_cumulative_sum)
    team_event["team_prev_dnf_rate_5"] = grouped["team_prev_dnf_source"].transform(lambda s: _lagged_rolling_mean(s, 5))

    merge_columns = [
        "season",
        "round_number",
        "team_key",
        "team_prev_finish_mean_3",
        "team_prev_finish_mean_5",
        "team_prev_grid_mean_3",
        "team_prev_quali_mean_3",
        "team_prev_points_mean_3",
        "team_prev_points_total",
        "team_prev_dnf_rate_5",
    ]
    return working.merge(team_event[merge_columns], on=["season", "round_number", "team_key"], how="left")


def build_feature_frame(source_df: pd.DataFrame, classified_only: bool = True) -> pd.DataFrame:
    working = _add_static_features(source_df)
    working = _add_driver_history_features(working)
    working = _add_team_history_features(working)

    if classified_only:
        working = working[working["finish_position_model_target"].notna()].copy()

    return working[FEATURE_DATASET_COLUMNS].sort_values(
        ["event_date", "season", "round_number", "driver_number"],
        na_position="last",
    ).reset_index(drop=True)


def build_feature_dataset_frame(years: list[int], processed_dir: Path = DEFAULT_PROCESSED_DIR, classified_only: bool = True) -> pd.DataFrame:
    source_df = load_modeling_source(years, processed_dir=Path(processed_dir))
    return build_feature_frame(source_df, classified_only=classified_only)


def build_train_test_split(feature_df: pd.DataFrame, train_years: list[int], test_years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = feature_df[feature_df["season"].isin(train_years)].copy()
    test_df = feature_df[feature_df["season"].isin(test_years)].copy()
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def materialize_feature_dataset(
    years: list[int],
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    feature_dir: Path = DEFAULT_FEATURE_DIR,
    refresh: bool = False,
    classified_only: bool = True,
) -> Path:
    years = _parse_years(years)
    output_path = _build_feature_output_path(years, feature_dir=Path(feature_dir))
    if output_path.exists() and not refresh:
        return output_path

    feature_df = build_feature_dataset_frame(years, processed_dir=Path(processed_dir), classified_only=classified_only)
    _write_parquet(feature_df, output_path)
    return output_path


def available_feature_columns() -> list[str]:
    return FEATURE_COLUMNS.copy()


def cli(args) -> int:
    years = _parse_years(args.years)
    output_path = materialize_feature_dataset(
        years,
        processed_dir=Path(args.processed_dir),
        feature_dir=Path(args.feature_dir),
        refresh=args.refresh,
        classified_only=not args.include_unclassified,
    )
    print(f"Built feature dataset for {years}.")
    print(output_path)
    return 0
