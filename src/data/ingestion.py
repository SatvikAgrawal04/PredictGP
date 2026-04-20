from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fastf1
import pandas as pd
from fastf1 import exceptions as fastf1_exceptions


DEFAULT_CACHE_DIR = Path("cache")
DEFAULT_RAW_DIR = Path("data/raw/fastf1")
DEFAULT_PROCESSED_DIR = Path("data/processed/training")
DEFAULT_YEARS = (2022, 2023, 2024, 2025)

EVENT_COLUMNS = [
    "season",
    "round_number",
    "event_name",
    "official_event_name",
    "country",
    "location",
    "event_format",
    "event_date",
    "session_name",
]

RACE_CONTEXT_COLUMNS = [
    "season",
    "round_number",
    "event_name",
    "laps_scheduled",
    "weather_samples",
    "air_temp_mean",
    "air_temp_min",
    "air_temp_max",
    "track_temp_mean",
    "track_temp_min",
    "track_temp_max",
    "humidity_mean",
    "wind_speed_mean",
    "rainfall_samples",
    "has_rain",
    "track_status_changes",
    "yellow_flag_count",
    "safety_car_count",
    "virtual_safety_car_count",
    "red_flag_count",
    "has_red_flag",
]

RESULT_COLUMNS = [
    "season",
    "round_number",
    "event_name",
    "driver_number",
    "driver_code",
    "driver_id",
    "driver_name",
    "team",
    "team_id",
    "country_code",
    "grid_position",
    "qualifying_position",
    "qualifying_best_time_seconds",
    "q1_seconds",
    "q2_seconds",
    "q3_seconds",
    "race_time_seconds",
    "fastest_lap_seconds",
    "fastest_lap_rank",
    "pit_stop_count",
    "stint_count",
    "laps_completed",
    "laps_on_record",
    "race_distance_laps",
    "finish_position_raw",
    "finish_position_model_target",
    "classified_position",
    "position",
    "points",
    "status",
    "is_classified",
    "is_dnf",
    "is_dsq",
    "is_dns",
    "is_unclassified",
]


@dataclass
class DatasetBundle:
    events: pd.DataFrame
    results: pd.DataFrame
    race_context: pd.DataFrame


def _enable_cache(cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))


def _safe_event_value(event: Any, key: str, default: Any = None) -> Any:
    if event is None:
        return default
    if hasattr(event, "get"):
        try:
            value = event.get(key, default)
            return default if pd.isna(value) else value
        except Exception:
            pass
    try:
        value = event[key]
        return default if pd.isna(value) else value
    except Exception:
        return default


def _safe_session_property(session: Any, property_name: str, default: Any = None) -> Any:
    try:
        return getattr(session, property_name)
    except (AttributeError, fastf1_exceptions.DataNotLoadedError):
        return default


def _event_year(event: Any) -> int | None:
    explicit_year = _numeric_or_none(_safe_event_value(event, "Year"))
    if explicit_year is not None:
        return int(explicit_year)

    event_date = _safe_event_value(event, "EventDate")
    if event_date is None:
        return None
    timestamp = pd.to_datetime(event_date)
    if pd.isna(timestamp):
        return None
    return int(timestamp.year)


def _timedelta_to_seconds(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    return float(value)


def _numeric_or_none(value: Any) -> float | int | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric):
        return None
    if numeric.is_integer():
        return int(numeric)
    return numeric


def _classified_to_model_target(classified_position: Any) -> int | None:
    if classified_position is None or pd.isna(classified_position):
        return None
    text = str(classified_position).strip()
    return int(text) if text.isdigit() else None


def _status_flags(classified_position: Any, status: Any) -> dict[str, bool]:
    classified_text = "" if classified_position is None else str(classified_position).strip().upper()
    status_text = "" if status is None else str(status).strip().upper()
    model_target = _classified_to_model_target(classified_position)

    is_dsq = classified_text == "D"
    is_dns = classified_text in {"W", "F"} or "DID NOT START" in status_text or "WITHDREW" in status_text
    is_classified = model_target is not None
    is_dnf = not is_classified and not is_dsq and not is_dns
    is_unclassified = not is_classified

    return {
        "is_classified": is_classified,
        "is_dnf": is_dnf,
        "is_dsq": is_dsq,
        "is_dns": is_dns,
        "is_unclassified": is_unclassified,
    }


def _first_non_null(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    return min(valid) if valid else None


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "event"


def _ensure_parquet_support() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        try:
            import fastparquet  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Parquet support is required. Install `pyarrow` or `fastparquet` in the active environment."
            ) from exc


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    _ensure_parquet_support()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def _build_schedule_output_path(year: int, raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    return raw_dir / "schedules" / f"schedule_{year}.parquet"


def _build_event_output_dir(year: int, round_number: int, event_name: str, raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    slug = _slugify(event_name)
    return raw_dir / "events" / f"{year}_{round_number:02d}_{slug}"


def _build_training_output_paths(years: list[int], processed_dir: Path = DEFAULT_PROCESSED_DIR) -> dict[str, Path]:
    year_label = f"{min(years)}_{max(years)}" if years else "empty"
    return {
        "events": processed_dir / f"events_{year_label}.parquet",
        "results": processed_dir / f"results_{year_label}.parquet",
        "race_context": processed_dir / f"race_context_{year_label}.parquet",
    }


def load_event_schedule(year: int, cache_dir: Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    _enable_cache(cache_dir)
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    return pd.DataFrame(schedule).copy()


def load_race_session(year: int, round_number: int, cache_dir: Path = DEFAULT_CACHE_DIR):
    _enable_cache(cache_dir)
    session = fastf1.get_session(year, round_number, "R")
    session.load(telemetry=False, weather=True, messages=False)
    return session


def _load_qualifying_session(year: int, round_number: int, cache_dir: Path = DEFAULT_CACHE_DIR):
    _enable_cache(cache_dir)
    try:
        session = fastf1.get_session(year, round_number, "Q")
        session.load(telemetry=False, weather=False, messages=False)
        return session
    except Exception:
        return None


def _schedule_row_to_event_record(schedule_row: pd.Series) -> dict[str, Any]:
    event_date = schedule_row.get("EventDate")
    parsed_event_date = pd.to_datetime(event_date) if pd.notna(event_date) else None
    return {
        "season": _numeric_or_none(schedule_row.get("Year")) or (int(parsed_event_date.year) if parsed_event_date is not None else None),
        "round_number": _numeric_or_none(schedule_row.get("RoundNumber")),
        "event_name": schedule_row.get("EventName"),
        "official_event_name": schedule_row.get("OfficialEventName"),
        "country": schedule_row.get("Country"),
        "location": schedule_row.get("Location"),
        "event_format": schedule_row.get("EventFormat"),
        "event_date": str(parsed_event_date.date()) if parsed_event_date is not None else None,
        "session_name": "Race",
    }


def _weather_summary(weather_df: pd.DataFrame | None) -> dict[str, Any]:
    if weather_df is None or weather_df.empty:
        return {
            "weather_samples": 0,
            "air_temp_mean": None,
            "air_temp_min": None,
            "air_temp_max": None,
            "track_temp_mean": None,
            "track_temp_min": None,
            "track_temp_max": None,
            "humidity_mean": None,
            "wind_speed_mean": None,
            "rainfall_samples": 0,
            "has_rain": False,
        }

    rainfall_series = weather_df["Rainfall"] if "Rainfall" in weather_df.columns else pd.Series(dtype=float)
    rainfall_numeric = rainfall_series.fillna(False).astype(float) if not rainfall_series.empty else pd.Series(dtype=float)

    def _mean(column: str) -> float | None:
        return float(weather_df[column].dropna().mean()) if column in weather_df and weather_df[column].notna().any() else None

    def _min(column: str) -> float | None:
        return float(weather_df[column].dropna().min()) if column in weather_df and weather_df[column].notna().any() else None

    def _max(column: str) -> float | None:
        return float(weather_df[column].dropna().max()) if column in weather_df and weather_df[column].notna().any() else None

    return {
        "weather_samples": int(len(weather_df)),
        "air_temp_mean": _mean("AirTemp"),
        "air_temp_min": _min("AirTemp"),
        "air_temp_max": _max("AirTemp"),
        "track_temp_mean": _mean("TrackTemp"),
        "track_temp_min": _min("TrackTemp"),
        "track_temp_max": _max("TrackTemp"),
        "humidity_mean": _mean("Humidity"),
        "wind_speed_mean": _mean("WindSpeed"),
        "rainfall_samples": int(rainfall_numeric.sum()) if not rainfall_numeric.empty else 0,
        "has_rain": bool(rainfall_numeric.gt(0).any()) if not rainfall_numeric.empty else False,
    }


def _track_status_summary(track_status_df: pd.DataFrame | None) -> dict[str, Any]:
    if track_status_df is None or track_status_df.empty:
        return {
            "track_status_changes": 0,
            "yellow_flag_count": 0,
            "safety_car_count": 0,
            "virtual_safety_car_count": 0,
            "red_flag_count": 0,
            "has_red_flag": False,
        }

    messages = track_status_df["Message"].fillna("").astype(str).str.upper() if "Message" in track_status_df.columns else pd.Series(dtype=str)
    statuses = track_status_df["Status"].fillna("").astype(str) if "Status" in track_status_df.columns else pd.Series(dtype=str)

    return {
        "track_status_changes": int(len(track_status_df)),
        "yellow_flag_count": int(statuses.eq("2").sum() if not statuses.empty else messages.str.contains("YELLOW").sum()),
        "safety_car_count": int(statuses.eq("4").sum() if not statuses.empty else messages.str.contains("SAFETY CAR").sum()),
        "virtual_safety_car_count": int(statuses.eq("6").sum() if not statuses.empty else messages.str.contains("VIRTUAL SAFETY CAR").sum()),
        "red_flag_count": int(statuses.eq("5").sum() if not statuses.empty else messages.str.contains("RED").sum()),
        "has_red_flag": bool(statuses.eq("5").any() if not statuses.empty else messages.str.contains("RED").any()),
    }


def _pit_stop_summary(laps_df: pd.DataFrame | None) -> pd.DataFrame:
    columns = ["driver_number", "pit_stop_count", "stint_count", "laps_on_record", "fastest_lap_seconds", "fastest_lap_rank"]
    if laps_df is None or laps_df.empty:
        return pd.DataFrame(columns=columns)

    working = laps_df.copy()
    working["driver_number"] = working["DriverNumber"].astype(str)
    working["lap_time_seconds"] = working["LapTime"].apply(_timedelta_to_seconds) if "LapTime" in working.columns else None

    summaries: list[dict[str, Any]] = []
    for driver_number, driver_laps in working.groupby("driver_number", dropna=False):
        stint_count = int(driver_laps["Stint"].dropna().nunique()) if "Stint" in driver_laps.columns else 0
        pit_out_count = int(driver_laps["PitOutTime"].notna().sum()) if "PitOutTime" in driver_laps.columns else 0
        pit_stop_count = max(stint_count - 1, pit_out_count)
        fastest_lap_seconds = None
        if "lap_time_seconds" in driver_laps.columns:
            valid_times = driver_laps["lap_time_seconds"].dropna()
            if not valid_times.empty:
                fastest_lap_seconds = float(valid_times.min())
        summaries.append(
            {
                "driver_number": str(driver_number),
                "pit_stop_count": pit_stop_count,
                "stint_count": stint_count,
                "laps_on_record": int(driver_laps["LapNumber"].dropna().nunique()) if "LapNumber" in driver_laps.columns else 0,
                "fastest_lap_seconds": fastest_lap_seconds,
            }
        )

    summary_df = pd.DataFrame(summaries)
    valid_fastest = summary_df["fastest_lap_seconds"].dropna()
    if valid_fastest.empty:
        summary_df["fastest_lap_rank"] = None
    else:
        summary_df["fastest_lap_rank"] = summary_df["fastest_lap_seconds"].rank(method="dense").where(
            summary_df["fastest_lap_seconds"].notna(),
            other=None,
        )
        summary_df["fastest_lap_rank"] = summary_df["fastest_lap_rank"].apply(_numeric_or_none)
    return summary_df[columns]


def _qualifying_lookup(qualifying_session: Any) -> pd.DataFrame:
    columns = ["driver_number", "qualifying_position", "q1_seconds", "q2_seconds", "q3_seconds", "qualifying_best_time_seconds"]
    if qualifying_session is None:
        return pd.DataFrame(columns=columns)

    results = _safe_session_property(qualifying_session, "results")
    if results is None or len(results) == 0:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(results).copy()
    if df.empty:
        return pd.DataFrame(columns=columns)

    df["driver_number"] = df["DriverNumber"].astype(str)
    df["qualifying_position"] = df["Position"].apply(_numeric_or_none)
    df["q1_seconds"] = df["Q1"].apply(_timedelta_to_seconds)
    df["q2_seconds"] = df["Q2"].apply(_timedelta_to_seconds)
    df["q3_seconds"] = df["Q3"].apply(_timedelta_to_seconds)
    df["qualifying_best_time_seconds"] = df.apply(
        lambda row: _first_non_null([row["q3_seconds"], row["q2_seconds"], row["q1_seconds"]]),
        axis=1,
    )
    return df[columns]


def _event_record_from_session(session: Any) -> dict[str, Any]:
    event = getattr(session, "event", None)
    event_date = _safe_event_value(event, "EventDate")
    parsed_event_date = pd.to_datetime(event_date) if event_date is not None else None
    return {
        "season": _event_year(event),
        "round_number": _numeric_or_none(_safe_event_value(event, "RoundNumber")),
        "event_name": _safe_event_value(event, "EventName"),
        "official_event_name": _safe_event_value(event, "OfficialEventName"),
        "country": _safe_event_value(event, "Country"),
        "location": _safe_event_value(event, "Location"),
        "event_format": _safe_event_value(event, "EventFormat"),
        "event_date": str(parsed_event_date.date()) if parsed_event_date is not None else None,
        "session_name": getattr(session, "name", "Race"),
    }


def extract_event_tables(session: Any) -> dict[str, pd.DataFrame]:
    event_record = _event_record_from_session(session)
    qualifying_session = _load_qualifying_session(event_record["season"], event_record["round_number"])

    events_df = pd.DataFrame([event_record], columns=EVENT_COLUMNS)

    weather_summary = _weather_summary(_safe_session_property(session, "weather_data"))
    track_status_summary = _track_status_summary(_safe_session_property(session, "track_status"))
    laps = _safe_session_property(session, "laps")
    race_context_record = {
        **{key: event_record[key] for key in ("season", "round_number", "event_name")},
        "laps_scheduled": int(laps["LapNumber"].dropna().max()) if laps is not None and not laps.empty else None,
        **weather_summary,
        **track_status_summary,
    }
    race_context_df = pd.DataFrame([race_context_record], columns=RACE_CONTEXT_COLUMNS)

    raw_results = _safe_session_property(session, "results", pd.DataFrame())
    results = pd.DataFrame(raw_results).copy()
    if results.empty:
        results_df = pd.DataFrame(columns=RESULT_COLUMNS)
        return {"events": events_df, "results": results_df, "race_context": race_context_df}

    results["driver_number"] = results["DriverNumber"].astype(str)
    results["driver_code"] = results["Abbreviation"].astype(str)
    results["driver_id"] = results["DriverId"]
    results["driver_name"] = results["FullName"]
    results["team"] = results["TeamName"]
    results["team_id"] = results["TeamId"]
    results["country_code"] = results["CountryCode"]
    results["grid_position"] = results["GridPosition"].apply(_numeric_or_none)
    results["position"] = results["Position"].apply(_numeric_or_none)
    results["finish_position_raw"] = results["position"]
    results["finish_position_model_target"] = results["ClassifiedPosition"].apply(_classified_to_model_target)
    results["classified_position"] = results["ClassifiedPosition"]
    results["race_time_seconds"] = results["Time"].apply(_timedelta_to_seconds)
    results["points"] = results["Points"].apply(_numeric_or_none)
    results["status"] = results["Status"]
    results["laps_completed"] = results["Laps"].apply(_numeric_or_none)
    results["race_distance_laps"] = race_context_record["laps_scheduled"]

    flags = results.apply(lambda row: pd.Series(_status_flags(row["ClassifiedPosition"], row["Status"])), axis=1)
    results = pd.concat([results, flags], axis=1)

    pit_summary = _pit_stop_summary(laps)
    if not pit_summary.empty:
        results = results.merge(pit_summary, on="driver_number", how="left")
    else:
        results["pit_stop_count"] = None
        results["stint_count"] = None
        results["laps_on_record"] = None
        results["fastest_lap_seconds"] = None
        results["fastest_lap_rank"] = None

    qualifying_lookup = _qualifying_lookup(qualifying_session)
    if not qualifying_lookup.empty:
        results = results.merge(qualifying_lookup, on="driver_number", how="left")
    else:
        results["qualifying_position"] = None
        results["q1_seconds"] = None
        results["q2_seconds"] = None
        results["q3_seconds"] = None
        results["qualifying_best_time_seconds"] = None

    results.insert(0, "season", event_record["season"])
    results.insert(1, "round_number", event_record["round_number"])
    results.insert(2, "event_name", event_record["event_name"])

    results_df = results[RESULT_COLUMNS].copy()
    results_df = results_df.sort_values(["season", "round_number", "finish_position_raw", "driver_number"], na_position="last")
    return {"events": events_df, "results": results_df, "race_context": race_context_df}


def _combine_event_tables(event_tables: list[dict[str, pd.DataFrame]]) -> DatasetBundle:
    if not event_tables:
        return DatasetBundle(
            events=pd.DataFrame(columns=EVENT_COLUMNS),
            results=pd.DataFrame(columns=RESULT_COLUMNS),
            race_context=pd.DataFrame(columns=RACE_CONTEXT_COLUMNS),
        )

    return DatasetBundle(
        events=pd.concat([tables["events"] for tables in event_tables], ignore_index=True),
        results=pd.concat([tables["results"] for tables in event_tables], ignore_index=True),
        race_context=pd.concat([tables["race_context"] for tables in event_tables], ignore_index=True),
    )


def build_training_rows(years: list[int], cache_dir: Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    bundle = build_training_bundle(years, cache_dir=cache_dir)
    merged = bundle.results.merge(bundle.events, on=["season", "round_number", "event_name"], how="left")
    merged = merged.merge(bundle.race_context, on=["season", "round_number", "event_name"], how="left")
    return merged


def build_training_bundle(years: list[int], cache_dir: Path = DEFAULT_CACHE_DIR) -> DatasetBundle:
    tables: list[dict[str, pd.DataFrame]] = []
    for year in years:
        schedule = load_event_schedule(year, cache_dir=cache_dir)
        for _, schedule_row in schedule.iterrows():
            round_number = _numeric_or_none(schedule_row.get("RoundNumber"))
            if round_number is None:
                continue
            event_name = schedule_row.get("EventName", f"Round {round_number}")
            try:
                session = load_race_session(year, int(round_number), cache_dir=cache_dir)
                tables.append(extract_event_tables(session))
            except Exception as exc:
                print(
                    f"Warning: skipping {year} round {int(round_number)} ({event_name}) "
                    f"because ingestion failed: {type(exc).__name__}: {exc}"
                )
    return _combine_event_tables(tables)


def download_schedule(years: list[int], raw_dir: Path = DEFAULT_RAW_DIR, cache_dir: Path = DEFAULT_CACHE_DIR, refresh: bool = False) -> list[Path]:
    written_paths: list[Path] = []
    for year in years:
        output_path = _build_schedule_output_path(year, raw_dir=raw_dir)
        if output_path.exists() and not refresh:
            written_paths.append(output_path)
            continue
        schedule = load_event_schedule(year, cache_dir=cache_dir)
        schedule_records = [_schedule_row_to_event_record(row) for _, row in schedule.iterrows()]
        _write_parquet(pd.DataFrame(schedule_records, columns=EVENT_COLUMNS), output_path)
        written_paths.append(output_path)
    return written_paths


def build_event_dataset(
    year: int,
    round_number: int,
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> dict[str, Path]:
    session = load_race_session(year, round_number, cache_dir=cache_dir)
    tables = extract_event_tables(session)
    event_name = str(tables["events"].iloc[0]["event_name"])
    output_dir = _build_event_output_dir(year, round_number, event_name, raw_dir=raw_dir)
    output_paths = {
        "events": output_dir / "events.parquet",
        "results": output_dir / "results.parquet",
        "race_context": output_dir / "race_context.parquet",
    }

    if all(path.exists() for path in output_paths.values()) and not refresh:
        return output_paths

    for key, path in output_paths.items():
        _write_parquet(tables[key], path)
    return output_paths


def build_training_dataset(
    years: list[int],
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> dict[str, Path]:
    output_paths = _build_training_output_paths(years, processed_dir=processed_dir)
    if all(path.exists() for path in output_paths.values()) and not refresh:
        return output_paths

    bundle = build_training_bundle(years, cache_dir=cache_dir)
    _write_parquet(bundle.events, output_paths["events"])
    _write_parquet(bundle.results, output_paths["results"])
    _write_parquet(bundle.race_context, output_paths["race_context"])
    return output_paths


def _parse_years(values: list[int] | None) -> list[int]:
    if not values:
        return list(DEFAULT_YEARS)
    return sorted(dict.fromkeys(values))


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PredictGP FastF1 data ingestion pipeline")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="FastF1 cache directory")

    subparsers = parser.add_subparsers(dest="command", required=True)

    schedule_parser = subparsers.add_parser("download_schedule", help="Fetch and materialize event schedules")
    schedule_parser.add_argument("--years", nargs="+", type=int, default=list(DEFAULT_YEARS))
    schedule_parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    schedule_parser.add_argument("--refresh", action="store_true")

    event_parser = subparsers.add_parser("build_event_dataset", help="Build datasets for one race event")
    event_parser.add_argument("--year", type=int, required=True)
    event_parser.add_argument("--round", dest="round_number", type=int, required=True)
    event_parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    event_parser.add_argument("--refresh", action="store_true")

    training_parser = subparsers.add_parser("build_training_dataset", help="Build the processed training datasets")
    training_parser.add_argument("--years", nargs="+", type=int, default=list(DEFAULT_YEARS))
    training_parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    training_parser.add_argument("--refresh", action="store_true")

    feature_parser = subparsers.add_parser("build_feature_dataset", help="Build a modeling-ready feature dataset")
    feature_parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025])
    feature_parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    feature_parser.add_argument("--feature-dir", default="data/processed/features")
    feature_parser.add_argument("--include-unclassified", action="store_true")
    feature_parser.add_argument("--refresh", action="store_true")

    model_parser = subparsers.add_parser("train_rank_model", help="Train the first XGBoost finishing-position baseline")
    model_parser.add_argument("--feature-path", default="data/processed/features/rank_model_features_2023_2025.parquet")
    model_parser.add_argument("--train-years", nargs="+", type=int, default=[2023, 2024])
    model_parser.add_argument("--test-years", nargs="+", type=int, default=[2025])
    model_parser.add_argument("--model-dir", default="artifacts/models")
    model_parser.add_argument("--evaluation-dir", default="artifacts/evaluation")
    model_parser.add_argument("--no-save", action="store_true")

    return parser


def run_cli(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)

    if args.command == "download_schedule":
        years = _parse_years(args.years)
        written_paths = download_schedule(
            years,
            raw_dir=Path(args.raw_dir),
            cache_dir=cache_dir,
            refresh=args.refresh,
        )
        print(f"Materialized {len(written_paths)} schedule file(s).")
        for path in written_paths:
            print(path)
        return 0

    if args.command == "build_event_dataset":
        output_paths = build_event_dataset(
            args.year,
            args.round_number,
            raw_dir=Path(args.raw_dir),
            cache_dir=cache_dir,
            refresh=args.refresh,
        )
        print(f"Built event dataset for {args.year} round {args.round_number}.")
        for key, path in output_paths.items():
            print(f"{key}: {path}")
        return 0

    if args.command == "build_training_dataset":
        years = _parse_years(args.years)
        output_paths = build_training_dataset(
            years,
            processed_dir=Path(args.processed_dir),
            cache_dir=cache_dir,
            refresh=args.refresh,
        )
        print(f"Built training dataset for {years}.")
        for key, path in output_paths.items():
            print(f"{key}: {path}")
        return 0

    if args.command == "build_feature_dataset":
        from .features import cli as feature_cli

        return feature_cli(args)

    if args.command == "train_rank_model":
        from src.modeling.train_rank_model import cli as train_rank_model_cli

        return train_rank_model_cli(args)

    raise ValueError(f"Unsupported command: {args.command}")
