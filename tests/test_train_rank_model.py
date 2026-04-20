from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.modeling.train_rank_model import (
    MODEL_FEATURE_COLUMNS,
    evaluate_rank_predictions,
    prepare_model_matrices,
)


def _fake_feature_dataset() -> pd.DataFrame:
    base_columns = {
        "season": [2023, 2024, 2025],
        "round_number": [1, 1, 1],
        "event_date": pd.to_datetime(["2023-03-05", "2024-03-02", "2025-03-16"]),
        "event_name": ["Bahrain Grand Prix", "Bahrain Grand Prix", "Australian Grand Prix"],
        "driver_number": ["1", "1", "30"],
        "driver_code": ["VER", "VER", "LAW"],
        "driver_id": ["max_verstappen", "max_verstappen", "lawson"],
        "driver_name": ["Max Verstappen", "Max Verstappen", "Liam Lawson"],
        "team": ["Red Bull Racing", "Red Bull Racing", "Racing Bulls"],
        "team_normalized": ["Red Bull Racing", "Red Bull Racing", "Racing Bulls"],
        "team_id": ["red_bull", "red_bull", "racing_bulls"],
        "team_id_normalized": ["red_bull", "red_bull", "racing_bulls"],
        "country": ["Bahrain", "Bahrain", "Australia"],
        "location": ["Sakhir", "Sakhir", "Melbourne"],
        "event_format": ["conventional", "conventional", "conventional"],
        "is_sprint_weekend": [0, 0, 0],
        "finish_position_model_target": [1.0, 1.0, 12.0],
        "is_classified": [True, True, True],
        "is_dnf": [False, False, False],
        "is_dsq": [False, False, False],
        "is_dns": [False, False, False],
    }

    numeric_feature_defaults = {column: [0.0, 1.0, 2.0] for column in MODEL_FEATURE_COLUMNS if column not in {
        "driver_code",
        "team_normalized",
        "event_name",
        "event_format",
        "round_number",
        "is_sprint_weekend",
    }}
    numeric_feature_defaults.update(
        {
            "grid_position": [1.0, 1.0, 14.0],
            "qualifying_position": [1.0, 1.0, 14.0],
            "qualifying_best_time_seconds": [89.2, 89.1, 77.1],
            "q1_seconds": [89.9, 89.7, 77.1],
            "q2_seconds": [89.5, 89.4, np.nan],
            "q3_seconds": [89.2, 89.1, np.nan],
            "has_q1_time": [1.0, 1.0, 1.0],
            "has_q2_time": [1.0, 1.0, 0.0],
            "has_q3_time": [1.0, 1.0, 0.0],
            "qualifying_segment_reached": [3.0, 3.0, 1.0],
        }
    )

    return pd.DataFrame({**base_columns, **numeric_feature_defaults})


class TrainRankModelTests(unittest.TestCase):
    def test_prepare_model_matrices_aligns_unseen_test_categories(self):
        feature_df = _fake_feature_dataset()
        X_train, y_train, X_test, y_test, metadata = prepare_model_matrices(
            feature_df,
            train_years=[2023, 2024],
            test_years=[2025],
        )

        self.assertEqual(len(X_train), 2)
        self.assertEqual(len(X_test), 1)
        self.assertEqual(list(X_train.columns), list(X_test.columns))
        self.assertEqual(y_train.tolist(), [1.0, 1.0])
        self.assertEqual(y_test.tolist(), [12.0])
        self.assertEqual(metadata.iloc[0]["driver_code"], "LAW")

    def test_evaluate_rank_predictions_returns_expected_metrics(self):
        actual = pd.Series([1.0, 5.0, 10.0])
        predicted = np.array([1.2, 7.4, 9.6])
        metrics = evaluate_rank_predictions(actual, predicted)

        self.assertAlmostEqual(metrics["mae"], (0.2 + 2.4 + 0.4) / 3, places=6)
        self.assertAlmostEqual(metrics["rounded_mae"], (0 + 2 + 0) / 3, places=6)
        self.assertAlmostEqual(metrics["exact_match_rate"], 2 / 3, places=6)
        self.assertAlmostEqual(metrics["top_10_agreement"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
