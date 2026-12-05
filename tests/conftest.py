"""Shared pytest fixtures."""

import numpy as np
import pandas as pd
import pytest

from ml_api.data import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture
def housing_frame() -> pd.DataFrame:
    """A small synthetic frame shaped like the California Housing data.

    Tests use this instead of the real dataset so they run offline and fast.
    """
    rng = np.random.default_rng(0)
    n_rows = 100
    frame = pd.DataFrame(
        rng.uniform(0.5, 10.0, size=(n_rows, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    frame[TARGET_COLUMN] = 0.4 * frame["MedInc"] + rng.normal(0, 0.1, n_rows)
    return frame
