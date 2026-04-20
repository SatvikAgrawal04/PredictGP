from __future__ import annotations

import unittest

import pandas as pd

from src.data.features import build_feature_frame, build_train_test_split


def _fake_feature_source() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "season": 2023,
                "round_number": 1,
                "event_date": "2023-03-05",
                "event_name": "Bahrain Grand Prix",
                "driver_number": "22",
                "driver_code": "TSU",
                "driver_id": "tsunoda",
                "driver_name": "Yuki Tsunoda",
                "team": "AlphaTauri",
                "team_id": "alphatauri",
                "country": "Bahrain",
                "location": "Sakhir",
                "event_format": "conventional",
                "grid_position": 9,
                "qualifying_position": 9,
                "qualifying_best_time_seconds": 91.2,
                "q1_seconds": 91.8,
                "q2_seconds": 91.2,
                "q3_seconds": None,
                "finish_position_model_target": 8,
                "points": 4,
                "is_classified": True,
                "is_dnf": False,
                "is_dsq": False,
                "is_dns": False,
                "pit_stop_count": 2,
                "race_time_seconds": 5000,
            },
            {
                "season": 2023,
                "round_number": 1,
                "event_date": "2023-03-05",
                "event_name": "Bahrain Grand Prix",
                "driver_number": "1",
                "driver_code": "VER",
                "driver_id": "max_verstappen",
                "driver_name": "Max Verstappen",
                "team": "Red Bull Racing",
                "team_id": "red_bull",
                "country": "Bahrain",
                "location": "Sakhir",
                "event_format": "conventional",
                "grid_position": 1,
                "qualifying_position": 1,
                "qualifying_best_time_seconds": 89.2,
                "q1_seconds": 89.9,
                "q2_seconds": 89.5,
                "q3_seconds": 89.2,
                "finish_position_model_target": 1,
                "points": 25,
                "is_classified": True,
                "is_dnf": False,
                "is_dsq": False,
                "is_dns": False,
                "pit_stop_count": 2,
                "race_time_seconds": 4900,
            },
            {
                "season": 2024,
                "round_number": 1,
                "event_date": "2024-03-02",
                "event_name": "Bahrain Grand Prix",
                "driver_number": "22",
                "driver_code": "TSU",
                "driver_id": "tsunoda",
                "driver_name": "Yuki Tsunoda",
                "team": "RB",
                "team_id": "rb",
                "country": "Bahrain",
                "location": "Sakhir",
                "event_format": "sprint_qualifying",
                "grid_position": 10,
                "qualifying_position": 8,
                "qualifying_best_time_seconds": 90.8,
                "q1_seconds": 91.4,
                "q2_seconds": 90.8,
                "q3_seconds": None,
                "finish_position_model_target": 7,
                "points": 6,
                "is_classified": True,
                "is_dnf": False,
                "is_dsq": False,
                "is_dns": False,
                "pit_stop_count": 3,
                "race_time_seconds": 5050,
            },
            {
                "season": 2025,
                "round_number": 1,
                "event_date": "2025-03-16",
                "event_name": "Australian Grand Prix",
                "driver_number": "30",
                "driver_code": "LAW",
                "driver_id": "lawson",
                "driver_name": "Liam Lawson",
                "team": "Racing Bulls",
                "team_id": "rb",
                "country": "Australia",
                "location": "Melbourne",
                "event_format": "conventional",
                "grid_position": 14,
                "qualifying_position": 14,
                "qualifying_best_time_seconds": 77.1,
                "q1_seconds": 77.1,
                "q2_seconds": None,
                "q3_seconds": None,
                "finish_position_model_target": None,
                "points": 0,
                "is_classified": False,
                "is_dnf": True,
                "is_dsq": False,
                "is_dns": False,
                "pit_stop_count": 4,
                "race_time_seconds": None,
            },
        ]
    )


class FeatureEngineeringTests(unittest.TestCase):
    def test_feature_frame_filters_unclassified_rows_by_default(self):
        feature_df = build_feature_frame(_fake_feature_source())
        self.assertEqual(len(feature_df), 3)
        self.assertTrue(feature_df["finish_position_model_target"].notna().all())

    def test_driver_history_features_use_only_previous_races(self):
        feature_df = build_feature_frame(_fake_feature_source(), classified_only=False)
        tsu_round_two = feature_df.loc[
            (feature_df["driver_code"] == "TSU") & (feature_df["season"] == 2024)
        ].iloc[0]

        self.assertEqual(tsu_round_two["driver_career_starts_before_event"], 1)
        self.assertEqual(tsu_round_two["driver_prev_finish_mean_3"], 8)
        self.assertEqual(tsu_round_two["driver_prev_points_total"], 4)
        self.assertEqual(tsu_round_two["driver_prev_starts_at_event"], 1)
        self.assertEqual(tsu_round_two["driver_prev_finish_at_event_mean"], 8)

    def test_team_normalization_keeps_team_history_continuous(self):
        feature_df = build_feature_frame(_fake_feature_source(), classified_only=False)
        tsu_round_two = feature_df.loc[
            (feature_df["driver_code"] == "TSU") & (feature_df["season"] == 2024)
        ].iloc[0]

        self.assertEqual(tsu_round_two["team_normalized"], "Racing Bulls")
        self.assertEqual(tsu_round_two["team_id_normalized"], "racing_bulls")
        self.assertEqual(tsu_round_two["team_prev_points_total"], 4)
        self.assertEqual(tsu_round_two["team_prev_finish_mean_3"], 8)

    def test_feature_frame_drops_obvious_leak_columns(self):
        feature_df = build_feature_frame(_fake_feature_source(), classified_only=False)
        self.assertNotIn("pit_stop_count", feature_df.columns)
        self.assertNotIn("race_time_seconds", feature_df.columns)

    def test_build_train_test_split_uses_season_lists(self):
        feature_df = build_feature_frame(_fake_feature_source(), classified_only=False)
        train_df, test_df = build_train_test_split(feature_df, train_years=[2023, 2024], test_years=[2025])

        self.assertEqual(sorted(train_df["season"].unique().tolist()), [2023, 2024])
        self.assertEqual(sorted(test_df["season"].unique().tolist()), [2025])


if __name__ == "__main__":
    unittest.main()
