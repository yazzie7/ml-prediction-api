import pandas as pd

from ml_api.data import TARGET_COLUMN
from ml_api.data_checks import RejectedRow, format_data_check, rows_rejected_by_api


def test_valid_rows_pass_even_with_the_target_column(housing_frame):
    # The API forbids unknown fields; the check must look at features only.
    assert TARGET_COLUMN in housing_frame.columns
    assert rows_rejected_by_api(housing_frame) == []


def test_rejected_rows_are_named_by_index_label_with_the_reason(housing_frame):
    frame = housing_frame.head(5).copy()
    frame.index = [10, 20, 30, 40, 50]
    frame.loc[20, "AveBedrms"] = frame.loc[20, "AveRooms"] + 1
    frame.loc[40, "Latitude"] = 50.0

    rejected = rows_rejected_by_api(frame)

    assert [row.index for row in rejected] == [20, 40]
    assert rejected[0].reason.startswith("AveBedrms: ")
    assert "cannot be greater than AveRooms" in rejected[0].reason
    assert rejected[1].reason.startswith("Latitude: ")


def test_every_problem_in_a_row_is_reported(housing_frame):
    frame = housing_frame.head(1).assign(MedInc=-1.0, Population=-5.0)

    [row] = rows_rejected_by_api(frame)

    assert "MedInc: " in row.reason
    assert "; Population: " in row.reason


def test_nan_is_rejected_like_the_api_rejects_it(housing_frame):
    frame = housing_frame.head(2).copy()
    frame.loc[frame.index[1], "HouseAge"] = float("nan")

    assert [row.index for row in rows_rejected_by_api(frame)] == [frame.index[1]]


def test_format_reports_a_clean_run_on_one_line():
    assert format_data_check([], 20640) == (
        "data check 0 of 20640 rows would be rejected by the API"
    )


def test_format_shows_a_few_examples_and_counts_the_rest():
    rejected = [RejectedRow(index=i, reason=f"problem {i}") for i in range(5)]

    lines = format_data_check(rejected, 100, max_examples=2).splitlines()

    assert lines == [
        "data check 5 of 100 rows would be rejected by the API",
        "  row 0: problem 0",
        "  row 1: problem 1",
        "  ... and 3 more",
    ]


def test_empty_frame_has_nothing_to_reject(housing_frame):
    assert rows_rejected_by_api(pd.DataFrame(columns=housing_frame.columns)) == []
