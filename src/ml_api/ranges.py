"""Flag request inputs that lie outside the values the model was trained on.

Training records the smallest and largest value of each input column
(``feature_ranges`` in the model metadata). The API's validation accepts
anything that could describe a real block group, so a valid request can
still lie beyond those values. A tree ensemble treats every value past the
largest one it saw like that largest one, so the prediction for such a row
is a flat extrapolation. Rather than rejecting these rows, the API answers
them and names the inputs concerned, so the client can decide how far to
trust the number.
"""

from __future__ import annotations

from collections.abc import Mapping

#: ``{column: {"min": ..., "max": ...}}``, as stored in the model metadata.
FeatureRanges = Mapping[str, Mapping[str, float]]


def columns_outside_ranges(
    row: Mapping[str, float], ranges: FeatureRanges
) -> list[str]:
    """Return the columns of ``row`` whose value lies outside ``ranges``.

    Both ends are inclusive: a value equal to the training minimum or
    maximum was seen in training. Columns come back in the order of ``row``,
    so the answer is stable. A column with no recorded range is skipped
    rather than flagged: "unknown" is not evidence that a value is unusual.
    """
    outside = []
    for column, value in row.items():
        bounds = ranges.get(column)
        if bounds is not None and not bounds["min"] <= value <= bounds["max"]:
            outside.append(column)
    return outside
