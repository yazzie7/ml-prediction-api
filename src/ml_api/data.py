"""Load the California Housing dataset and split it for training.

The dataset is downloaded by scikit-learn on first use and cached locally
(by default in ``~/scikit_learn_data``). Everything after loading works on a
plain pandas DataFrame, so tests can pass in a small synthetic frame instead
of downloading the real data.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

#: Input columns, in the order the model expects them.
FEATURE_COLUMNS: list[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

#: Target column: median house value in units of $100,000.
TARGET_COLUMN: str = "MedHouseVal"

#: Fixed seed so every run produces the same train/test split.
DEFAULT_RANDOM_STATE: int = 42


@dataclass(frozen=True)
class DatasetSplit:
    """Features and targets for the training and test sets."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_housing_data(data_home: str | None = None) -> pd.DataFrame:
    """Return the California Housing data as one DataFrame.

    The frame holds the eight feature columns plus the target column.
    ``data_home`` overrides where scikit-learn caches the download.
    """
    bunch = fetch_california_housing(data_home=data_home, as_frame=True)
    frame = bunch.frame
    validate_columns(frame)
    return frame


def validate_columns(frame: pd.DataFrame) -> None:
    """Raise ``ValueError`` if any expected feature or target column is missing."""
    expected = [*FEATURE_COLUMNS, TARGET_COLUMN]
    missing = [col for col in expected if col not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate a frame into the feature matrix ``X`` and target vector ``y``."""
    validate_columns(frame)
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]


def train_test_data(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DatasetSplit:
    """Split a frame into reproducible training and test sets.

    The test set is held out until final evaluation so the reported error
    reflects data the model never saw while being fitted or tuned.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    X, y = split_features_target(frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return DatasetSplit(X_train, X_test, y_train, y_test)
