from __future__ import annotations

from types import SimpleNamespace
import unittest

import pandas as pd

import src.data.ingestion as ingestion
from src.data.ingestion import (
    EVENT_COLUMNS,
    RACE_CONTEXT_COLUMNS,
    RESULT_COLUMNS,
    _classified_to_model_target,
    _safe_session_property,
    _status_flags,
)


def _fake_race_session() -> SimpleNamespace:
    event = pd.Series(
        {
            "Year": 2026,
            "RoundNumber": 1,
            "EventName": "Australian Grand Prix",
            "OfficialEventName": "FORMULA 1 AUSTRALIAN GRAND PRIX 2026",
            "Country": "Australia",
            "Location": "Melbourne",
            "EventFormat": "conventional",
            "EventDate": pd.Timestamp("2026-03-08"),
        }
    )

    results = pd.DataFrame(
        [
            {
                "DriverNumber": "1",
                "Abbreviation": "VER",
                "DriverId": "max_verstappen",
                "FullName": "Max Verstappen",
                "TeamName": "Red Bull",
                "TeamId": "red_bull",
                "CountryCode": "NLD",
                "GridPosition": 2.0,
                "Position": 1.0,
                "ClassifiedPosition": "1",
                "Time": pd.to_timedelta("1:30:00"),
                "Status": "Finished",
                "Points": 25.0,
                "Laps": 58.0,
            },
            {
                "DriverNumber": "63",
                "Abbreviation": "RUS",
                "DriverId": "george_russell",
                "FullName": "George Russell",
                "TeamName": "Mercedes",
                "TeamId": "mercedes",
                "CountryCode": "GBR",
                "GridPosition": 1.0,
                "Position": 2.0,
                "ClassifiedPosition": "R",
                "Time": pd.NaT,
                "Status": "Crash",
                "Points": 0.0,
                "Laps": 42.0,
            },
        ]
    )

    laps = pd.DataFrame(
        [
            {
                "DriverNumber": "1",
                "LapNumber": 1.0,
                "Stint": 1.0,
                "PitOutTime": pd.NaT,
                "LapTime": pd.to_timedelta("0:01:31"),
            },
            {
                "DriverNumber": "1",
                "LapNumber": 2.0,
                "Stint": 2.0,
                "PitOutTime": pd.to_timedelta("0:31:00"),
                "LapTime": pd.to_timedelta("0:01:30"),
            },
            {
                "DriverNumber": "63",
                "LapNumber": 1.0,
                "Stint": 1.0,
                "PitOutTime": pd.NaT,
                "LapTime": pd.to_timedelta("0:01:32"),
            },
        ]
    )

    weather_data = pd.DataFrame(
        [
            {
                "AirTemp": 22.0,
                "TrackTemp": 35.0,
                "Humidity": 40.0,
                "WindSpeed": 5.0,
                "Rainfall": False,
            },
            {
                "AirTemp": 24.0,
                "TrackTemp": 37.0,
                "Humidity": 44.0,
                "WindSpeed": 7.0,
                "Rainfall": True,
            },
        ]
    )

    track_status = pd.DataFrame(
        [
            {"Status": "1", "Message": "AllClear"},
            {"Status": "4", "Message": "Safety Car"},
            {"Status": "5", "Message": "Red Flag"},
        ]
    )

    return SimpleNamespace(
        event=event,
        name="Race",
        results=results,
        laps=laps,
        weather_data=weather_data,
        track_status=track_status,
    )


class IngestionTests(unittest.TestCase):
    def test_classified_position_model_target(self):
        self.assertEqual(_classified_to_model_target("1"), 1)
        self.assertEqual(_classified_to_model_target(" 20 "), 20)
        self.assertIsNone(_classified_to_model_target("R"))
        self.assertIsNone(_classified_to_model_target(None))

    def test_status_flags_for_retirement(self):
        flags = _status_flags("R", "Crash")
        self.assertFalse(flags["is_classified"])
        self.assertTrue(flags["is_dnf"])
        self.assertFalse(flags["is_dsq"])
        self.assertFalse(flags["is_dns"])

    def test_extract_event_tables_handles_missing_qualifying(self):
        original_loader = ingestion._load_qualifying_session
        ingestion._load_qualifying_session = lambda year, round_number: None
        try:
            tables = ingestion.extract_event_tables(_fake_race_session())
        finally:
            ingestion._load_qualifying_session = original_loader

        self.assertEqual(list(tables["events"].columns), EVENT_COLUMNS)
        self.assertEqual(list(tables["results"].columns), RESULT_COLUMNS)
        self.assertEqual(list(tables["race_context"].columns), RACE_CONTEXT_COLUMNS)
        self.assertEqual(len(tables["events"]), 1)
        self.assertEqual(len(tables["results"]), 2)
        self.assertEqual(len(tables["race_context"]), 1)

        winner = tables["results"].loc[tables["results"]["driver_code"] == "VER"].iloc[0]
        retired = tables["results"].loc[tables["results"]["driver_code"] == "RUS"].iloc[0]
        context = tables["race_context"].iloc[0]

        self.assertEqual(winner["finish_position_model_target"], 1)
        self.assertEqual(winner["pit_stop_count"], 1)
        self.assertEqual(winner["fastest_lap_rank"], 1)
        self.assertTrue(retired["is_dnf"])
        self.assertTrue(pd.isna(retired["finish_position_model_target"]))
        self.assertTrue(context["has_rain"])
        self.assertEqual(context["safety_car_count"], 1)
        self.assertEqual(context["red_flag_count"], 1)

    def test_safe_session_property_returns_default_for_unloaded_property(self):
        class UnloadedSession:
            @property
            def laps(self):
                raise ingestion.fastf1_exceptions.DataNotLoadedError("not loaded")

        self.assertIsNone(_safe_session_property(UnloadedSession(), "laps"))
        self.assertEqual(_safe_session_property(UnloadedSession(), "laps", default=[]), [])

    def test_build_training_bundle_skips_broken_event(self):
        original_schedule = ingestion.load_event_schedule
        original_load_race_session = ingestion.load_race_session
        original_extract_event_tables = ingestion.extract_event_tables

        schedule = pd.DataFrame(
            [
                {"RoundNumber": 1, "EventName": "Good Prix"},
                {"RoundNumber": 2, "EventName": "Broken Prix"},
            ]
        )

        def fake_load_race_session(year, round_number, cache_dir=None):
            return SimpleNamespace(round_number=round_number)

        def fake_extract_event_tables(session):
            if session.round_number == 2:
                raise ValueError("bad event")
            return original_extract_event_tables(_fake_race_session())

        ingestion.load_event_schedule = lambda year, cache_dir=None: schedule
        ingestion.load_race_session = fake_load_race_session
        ingestion.extract_event_tables = fake_extract_event_tables

        try:
            bundle = ingestion.build_training_bundle([2026])
        finally:
            ingestion.load_event_schedule = original_schedule
            ingestion.load_race_session = original_load_race_session
            ingestion.extract_event_tables = original_extract_event_tables

        self.assertEqual(len(bundle.events), 1)
        self.assertEqual(len(bundle.results), 2)
        self.assertEqual(len(bundle.race_context), 1)


if __name__ == "__main__":
    unittest.main()
