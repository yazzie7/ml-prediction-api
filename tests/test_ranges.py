"""Unit tests for flagging inputs outside the training ranges."""

from ml_api.data import train_test_data
from ml_api.ranges import columns_outside_ranges
from ml_api.train import feature_ranges

RANGES = {"MedInc": {"min": 1.0, "max": 10.0}, "HouseAge": {"min": 2.0, "max": 52.0}}


def test_values_inside_the_ranges_are_not_flagged():
    assert columns_outside_ranges({"MedInc": 5.0, "HouseAge": 30.0}, RANGES) == []


def test_both_ends_of_a_range_count_as_seen():
    row = {"MedInc": 1.0, "HouseAge": 52.0}

    assert columns_outside_ranges(row, RANGES) == []


def test_values_below_or_above_a_range_are_flagged_in_row_order():
    row = {"HouseAge": 90.0, "MedInc": 0.5}

    assert columns_outside_ranges(row, RANGES) == ["HouseAge", "MedInc"]


def test_a_column_without_a_recorded_range_is_not_flagged():
    row = {"MedInc": 5.0, "Population": 1e9}

    assert columns_outside_ranges(row, RANGES) == []


def test_no_training_row_is_flagged_against_its_own_ranges(housing_frame):
    split = train_test_data(housing_frame)
    ranges = feature_ranges(split.X_train)

    flagged = [
        columns_outside_ranges(row, ranges)
        for row in split.X_train.to_dict(orient="records")
    ]

    assert flagged == [[]] * len(split.X_train)
