import pandas as pd
import pytest

from ml_api import data
from ml_api.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_housing_data,
    split_features_target,
    train_test_data,
)


def test_split_features_target_separates_columns(housing_frame):
    X, y = split_features_target(housing_frame)

    assert list(X.columns) == FEATURE_COLUMNS
    assert y.name == TARGET_COLUMN
    assert len(X) == len(y) == len(housing_frame)


def test_missing_column_raises_clear_error(housing_frame):
    broken = housing_frame.drop(columns=["MedInc"])

    with pytest.raises(ValueError, match="MedInc"):
        split_features_target(broken)


def test_train_test_data_sizes(housing_frame):
    split = train_test_data(housing_frame, test_size=0.2)

    assert len(split.X_train) == 80
    assert len(split.X_test) == 20
    assert len(split.y_train) == 80
    assert len(split.y_test) == 20


def test_train_and_test_sets_do_not_overlap(housing_frame):
    split = train_test_data(housing_frame)

    assert set(split.X_train.index).isdisjoint(split.X_test.index)


def test_split_is_reproducible(housing_frame):
    first = train_test_data(housing_frame, random_state=7)
    second = train_test_data(housing_frame, random_state=7)

    pd.testing.assert_frame_equal(first.X_test, second.X_test)


@pytest.mark.parametrize("bad_size", [0.0, 1.0, -0.1, 1.5])
def test_invalid_test_size_rejected(housing_frame, bad_size):
    with pytest.raises(ValueError, match="test_size"):
        train_test_data(housing_frame, test_size=bad_size)


def test_load_housing_data_returns_validated_frame(monkeypatch, housing_frame):
    """The loader is tested without network access by faking the download."""

    class FakeBunch:
        frame = housing_frame

    calls = {}

    def fake_fetch(data_home=None, as_frame=False):
        calls["data_home"] = data_home
        calls["as_frame"] = as_frame
        return FakeBunch()

    monkeypatch.setattr(data, "fetch_california_housing", fake_fetch)

    frame = load_housing_data(data_home="/tmp/cache")

    assert frame is housing_frame
    assert calls == {"data_home": "/tmp/cache", "as_frame": True}
