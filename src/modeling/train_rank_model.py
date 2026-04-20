from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.features import (
    DEFAULT_FEATURE_DIR,
    FEATURE_COLUMNS,
    build_feature_dataset_frame,
    build_train_test_split,
)


DEFAULT_FEATURE_PATH = DEFAULT_FEATURE_DIR / "rank_model_features_2023_2025.parquet"
DEFAULT_MODEL_DIR = Path("artifacts/models")
DEFAULT_EVALUATION_DIR = Path("artifacts/evaluation")

CATEGORICAL_MODEL_COLUMNS = [
    "driver_code",
    "team_normalized",
    "event_name",
    "event_format",
]

NUMERIC_MODEL_COLUMNS = [
    "round_number",
    "is_sprint_weekend",
    *FEATURE_COLUMNS,
]

MODEL_FEATURE_COLUMNS = CATEGORICAL_MODEL_COLUMNS + NUMERIC_MODEL_COLUMNS
PREDICTION_METADATA_COLUMNS = [
    "season",
    "round_number",
    "event_date",
    "event_name",
    "driver_code",
    "driver_name",
    "team_normalized",
]


def load_feature_dataset(feature_path: Path = DEFAULT_FEATURE_PATH) -> pd.DataFrame:
    feature_path = Path(feature_path)
    if not feature_path.exists():
        return build_feature_dataset_frame([2023, 2024, 2025])
    return pd.read_parquet(feature_path)


def prepare_model_matrices(
    feature_df: pd.DataFrame,
    train_years: list[int],
    test_years: list[int],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
    train_df, test_df = build_train_test_split(feature_df, train_years=train_years, test_years=test_years)

    X_train = train_df[MODEL_FEATURE_COLUMNS].copy()
    X_test = test_df[MODEL_FEATURE_COLUMNS].copy()
    y_train = train_df["finish_position_model_target"].astype(float).copy()
    y_test = test_df["finish_position_model_target"].astype(float).copy()

    X_train_encoded = pd.get_dummies(X_train, columns=CATEGORICAL_MODEL_COLUMNS, dtype=float)
    X_test_encoded = pd.get_dummies(X_test, columns=CATEGORICAL_MODEL_COLUMNS, dtype=float)
    X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0.0)

    metadata = test_df[PREDICTION_METADATA_COLUMNS].copy()
    metadata["actual_finish_position"] = y_test.values

    return X_train_encoded, y_train, X_test_encoded, y_test, metadata


def evaluate_rank_predictions(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    actual_array = actual.to_numpy(dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    rounded_predictions = np.clip(np.rint(predicted_array), 1, 20)

    mae = float(np.abs(predicted_array - actual_array).mean())
    rounded_mae = float(np.abs(rounded_predictions - actual_array).mean())
    exact_match_rate = float((rounded_predictions == actual_array).mean())
    top_10_agreement = float(((rounded_predictions <= 10) == (actual_array <= 10)).mean())
    podium_agreement = float(((rounded_predictions <= 3) == (actual_array <= 3)).mean())

    return {
        "mae": mae,
        "rounded_mae": rounded_mae,
        "exact_match_rate": exact_match_rate,
        "top_10_agreement": top_10_agreement,
        "podium_agreement": podium_agreement,
    }


def _build_predictions_frame(metadata: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    prediction_df = metadata.copy()
    prediction_df["predicted_finish_position_raw"] = np.asarray(predicted, dtype=float)
    prediction_df["predicted_finish_position_rounded"] = np.clip(
        np.rint(prediction_df["predicted_finish_position_raw"]).astype(int),
        1,
        20,
    )
    prediction_df["absolute_error"] = np.abs(
        prediction_df["predicted_finish_position_raw"] - prediction_df["actual_finish_position"]
    )
    return prediction_df.sort_values(
        ["season", "round_number", "predicted_finish_position_raw", "driver_code"],
        na_position="last",
    ).reset_index(drop=True)


def train_rank_model(
    feature_df: pd.DataFrame,
    train_years: list[int] | None = None,
    test_years: list[int] | None = None,
):
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is not installed. Install the packages in requirements.txt before training the baseline model."
        ) from exc

    train_years = train_years or [2023, 2024]
    test_years = test_years or [2025]

    X_train, y_train, X_test, y_test, metadata = prepare_model_matrices(feature_df, train_years, test_years)

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=42,
        missing=np.nan,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = evaluate_rank_predictions(y_test, predictions)
    metrics.update(
        {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_years": list(train_years),
            "test_years": list(test_years),
            "feature_count": int(X_train.shape[1]),
        }
    )

    prediction_df = _build_predictions_frame(metadata, predictions)
    return model, metrics, prediction_df


def save_training_outputs(
    model,
    metrics: dict[str, float],
    prediction_df: pd.DataFrame,
    train_years: list[int],
    test_years: list[int],
    model_dir: Path = DEFAULT_MODEL_DIR,
    evaluation_dir: Path = DEFAULT_EVALUATION_DIR,
) -> tuple[Path, Path, Path]:
    model_dir = Path(model_dir)
    evaluation_dir = Path(evaluation_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    train_label = "-".join(str(year) for year in train_years)
    test_label = "-".join(str(year) for year in test_years)

    model_path = model_dir / f"xgboost_rank_model_train_{train_label}_test_{test_label}.json"
    metrics_path = evaluation_dir / f"xgboost_rank_metrics_train_{train_label}_test_{test_label}.json"
    predictions_path = evaluation_dir / f"xgboost_rank_predictions_train_{train_label}_test_{test_label}.csv"

    model.save_model(model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    prediction_df.to_csv(predictions_path, index=False)

    return model_path, metrics_path, predictions_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the first F1 finishing-position baseline model")
    parser.add_argument("--feature-path", default=str(DEFAULT_FEATURE_PATH))
    parser.add_argument("--train-years", nargs="+", type=int, default=[2023, 2024])
    parser.add_argument("--test-years", nargs="+", type=int, default=[2025])
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--evaluation-dir", default=str(DEFAULT_EVALUATION_DIR))
    parser.add_argument("--no-save", action="store_true")
    return parser


def cli(args) -> int:
    feature_df = load_feature_dataset(Path(args.feature_path))
    model, metrics, prediction_df = train_rank_model(
        feature_df,
        train_years=args.train_years,
        test_years=args.test_years,
    )

    print("Baseline XGBoost rank model metrics")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSample predictions")
    print(
        prediction_df[
            [
                "season",
                "round_number",
                "event_name",
                "driver_code",
                "actual_finish_position",
                "predicted_finish_position_raw",
                "predicted_finish_position_rounded",
                "absolute_error",
            ]
        ].head(10).to_string(index=False)
    )

    if not args.no_save:
        model_path, metrics_path, predictions_path = save_training_outputs(
            model,
            metrics,
            prediction_df,
            train_years=args.train_years,
            test_years=args.test_years,
            model_dir=Path(args.model_dir),
            evaluation_dir=Path(args.evaluation_dir),
        )
        print("\nSaved outputs")
        print(model_path)
        print(metrics_path)
        print(predictions_path)

    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
