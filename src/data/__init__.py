"""FastF1 data ingestion interfaces for PredictGP."""

from .ingestion import (
    DEFAULT_YEARS,
    build_training_rows,
    extract_event_tables,
    load_event_schedule,
    load_race_session,
)
from .features import (
    DEFAULT_FEATURE_YEARS,
    available_feature_columns,
    build_feature_dataset_frame,
    build_train_test_split,
    materialize_feature_dataset,
)

__all__ = [
    "DEFAULT_YEARS",
    "DEFAULT_FEATURE_YEARS",
    "available_feature_columns",
    "build_feature_dataset_frame",
    "build_train_test_split",
    "build_training_rows",
    "extract_event_tables",
    "load_event_schedule",
    "load_race_session",
    "materialize_feature_dataset",
]
