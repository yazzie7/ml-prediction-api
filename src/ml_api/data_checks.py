"""Check the training data against the API's own input validation.

The API refuses inputs that cannot describe a real block group (see
``ml_api.schemas``). Those rules were written from what the columns mean, not
checked against the data. If training rows break them, either the data has
rows that need a closer look or a rule is too strict and the API refuses
inputs like the ones the model learned from. Training runs this check on the
real dataset and prints the result, so the rules are tested against the real
data every time a model is built.

The check reuses ``HouseFeatures`` instead of restating its rules, so it can
never drift from what the API actually enforces.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import pandas as pd
from pydantic import ValidationError

from ml_api.data import FEATURE_COLUMNS
from ml_api.schemas import HouseFeatures

#: How many rejected rows the printed report shows as examples.
MAX_EXAMPLES: int = 3


@dataclass(frozen=True)
class RejectedRow:
    """A row the API would answer with 422, and why."""

    index: Hashable
    reason: str


def describe_errors(error: ValidationError) -> str:
    """Return a pydantic error as one line: ``field: message; field: message``."""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in error.errors()
    )


def rows_rejected_by_api(frame: pd.DataFrame) -> list[RejectedRow]:
    """Return the rows of ``frame`` that ``POST /predict`` would reject.

    Only the feature columns are checked, so a frame that still holds the
    target column can be passed as is (the API forbids unknown fields, which
    would otherwise reject every row). Rows are identified by their index
    label, not their position, so they can be found again with ``frame.loc``
    after shuffling or splitting.
    """
    rejected = []
    records = frame[FEATURE_COLUMNS].to_dict("records")
    for index, record in zip(frame.index, records, strict=True):
        try:
            HouseFeatures.model_validate(record)
        except ValidationError as error:
            rejected.append(RejectedRow(index=index, reason=describe_errors(error)))
    return rejected


def format_data_check(
    rejected: Sequence[RejectedRow], n_rows: int, max_examples: int = MAX_EXAMPLES
) -> str:
    """Return the printable result of the check, with a few example rows."""
    summary = (
        f"{'data check':<10} {len(rejected)} of {n_rows} rows "
        "would be rejected by the API"
    )
    examples = [f"  row {row.index}: {row.reason}" for row in rejected[:max_examples]]
    if len(rejected) > max_examples:
        examples.append(f"  ... and {len(rejected) - max_examples} more")
    return "\n".join([summary, *examples])
