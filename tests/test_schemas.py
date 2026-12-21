import math

import pytest
from pydantic import ValidationError

from ml_api.data import FEATURE_COLUMNS
from ml_api.schemas import HouseFeatures

VALID = HouseFeatures.model_json_schema()["examples"][0]


def test_fields_match_training_columns_in_order():
    assert list(HouseFeatures.model_fields) == FEATURE_COLUMNS


def test_documented_example_is_valid():
    assert HouseFeatures(**VALID).MedInc == VALID["MedInc"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("MedInc", 0.0),
        ("HouseAge", -1.0),
        ("AveRooms", 0.0),
        ("Population", -5.0),
        ("AveOccup", 0.0),
        ("Latitude", 51.5),  # London: outside the data the model knows
        ("Longitude", -0.1),
        ("MedInc", math.inf),
        ("MedInc", math.nan),
    ],
)
def test_impossible_or_out_of_scope_values_rejected(field, value):
    with pytest.raises(ValidationError, match=field):
        HouseFeatures(**{**VALID, field: value})


def test_missing_field_rejected():
    incomplete = {k: v for k, v in VALID.items() if k != "AveRooms"}

    with pytest.raises(ValidationError, match="AveRooms"):
        HouseFeatures(**incomplete)


def test_unknown_field_rejected_so_typos_fail_loudly():
    with pytest.raises(ValidationError, match="MedIncome"):
        HouseFeatures(**VALID, MedIncome=3.0)


def test_more_bedrooms_than_rooms_rejected():
    with pytest.raises(ValidationError, match="AveBedrms.*cannot be greater"):
        HouseFeatures(**{**VALID, "AveRooms": 2.0, "AveBedrms": 2.5})


def test_bedrooms_equal_to_rooms_accepted():
    # Every room a bedroom (a studio-like block group) is unusual, not impossible.
    features = HouseFeatures(**{**VALID, "AveRooms": 2.0, "AveBedrms": 2.0})

    assert features.AveBedrms == features.AveRooms


def test_invalid_rooms_reported_without_a_second_bedrooms_error():
    # When AveRooms itself fails, there is nothing to compare AveBedrms to,
    # so the client sees one error about the real problem.
    with pytest.raises(ValidationError) as excinfo:
        HouseFeatures(**{**VALID, "AveRooms": 0.0, "AveBedrms": 1.0})

    assert [error["loc"] for error in excinfo.value.errors()] == [("AveRooms",)]
